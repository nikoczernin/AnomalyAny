"""Auditable synthetic IDC dataset production. See docs/synthetic_idc.md."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import html
import json
from pathlib import Path
import random
import subprocess
import traceback

from PIL import Image, ImageChops, ImageOps, ImageStat

VERSION = 1
CHECKS = ("visible_anomaly", "normal_references", "preserves_identity",
          "realistic", "caption_supported", "caption_complete")
CAPTION_INSTRUCTION = (
    "Inspect every supplied image. Compare the query to the normal references and "
    "the normal source before editing. Describe only the visible anomalous difference "
    "in one concise sentence, including appearance and location when unambiguous. "
    "Ignore ordinary viewpoint, lighting and background variation. Do not infer causes, "
    "function, invisible properties or the intended edit. If no clear anomaly is visible, "
    "return an empty caption. Return JSON with caption and annotator (model/revision or human)."
)
VERIFY_INSTRUCTION = (
    "Independently inspect the images and proposed caption. Return JSON with reviewer "
    "(model/revision or human), evidence (a brief visual justification), and a checks object with booleans: "
    "visible_anomaly, normal_references, preserves_identity, realistic, caption_supported, "
    "caption_complete. caption_supported means every caption claim is visible; "
    "caption_complete means it covers the salient anomalous changes. Reject ambiguous "
    "or implausible edits, identity/background drift, and unsupported captions. "
    "These are visual judgments, not a comparison to a generation prompt."
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pipeline.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def image_identity(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return digest([im.size, hashlib.sha256(im.tobytes()).hexdigest()])


def require_text(row, keys):
    for key in keys:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing nonempty string {key}")


def make_plan(catalog, recipes_path, k, variants, seed):
    plan = _plan_records(read_rows(catalog), json.loads(Path(recipes_path).read_text()),
                         Path(catalog).resolve().parent, k, variants, seed)
    plan.update(catalog_sha256=file_hash(catalog), recipes_sha256=file_hash(recipes_path))
    return plan


def plan_from_paths(normal_image_paths, *, category, recipes_path, k=4, variants=1,
                    seed=42, group_ids=None):
    """Plan from one pool of normal training image paths, without loading a model.

    Paths resolve relative to the caller's working directory. Each path is treated
    as a different specimen unless parallel group_ids are supplied. Use make_plan
    with a catalog for multiple categories, masks, or a held-out split audit.
    """
    if isinstance(normal_image_paths, (str, Path)):
        raise ValueError("normal_image_paths must be a sequence of image paths, not a single path")
    paths = [Path(path).expanduser().resolve() for path in normal_image_paths]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Supply a nonempty sequence of distinct normal image paths")
    if not isinstance(category, str) or not category.strip():
        raise ValueError("category must name one pool of comparable normal images")
    if isinstance(group_ids, (str, Path)):
        raise ValueError("group_ids must be a sequence with one specimen ID per image")
    groups = list(group_ids) if group_ids is not None else ["path_" + digest(str(p)) for p in paths]
    if len(groups) != len(paths):
        raise ValueError("group_ids must have one specimen ID per image")
    records = sorted((dict(image_id="normal_" + digest(str(path)), image=str(path),
                           category=category, group_id=group, split="train", is_normal=True)
                      for path, group in zip(paths, groups)), key=lambda r: r["image_id"])
    recipes_path = Path(recipes_path).expanduser().resolve()
    plan = _plan_records(records, json.loads(recipes_path.read_text()), Path.cwd(), k, variants, seed)
    plan.update(catalog_sha256=digest(records), recipes_sha256=file_hash(recipes_path),
                input_mode="paths", grouping="explicit" if group_ids is not None else "one_specimen_per_path")
    return plan


def _plan_records(records, recipes, base_dir, k, variants, seed):
    if type(k) is not int or type(variants) is not int or k < 1 or variants < 1:
        raise ValueError("k and variants must be positive integers")
    records = deepcopy(records)
    if not records or not recipes:
        raise ValueError("Catalog and recipes must be nonempty")
    seen_ids, seen_pixels, group_splits = set(), {}, {}
    pools = defaultdict(list)
    for record in records:
        require_text(record, ("image_id", "image", "category", "group_id", "split"))
        if record["is_normal"] is not True:
            raise ValueError("Catalog must contain confirmed normal images only")
        if record["split"] not in ("train", "validation", "test"):
            raise ValueError("Unknown catalog split")
        if record["image_id"] in seen_ids:
            raise ValueError("Duplicate image_id")
        seen_ids.add(record["image_id"])
        group = record["group_id"]
        if group in group_splits and group_splits[group] != record["split"]:
            raise ValueError("An object/acquisition group crosses splits: " + group)
        group_splits[group] = record["split"]
        path = (base_dir / record["image"]).resolve()
        record["image"] = str(path)
        record["sha256"] = file_hash(path)
        pixels = image_identity(path)
        if pixels in seen_pixels:
            raise ValueError("Duplicate image pixels in catalog: " + str(path))
        seen_pixels[pixels] = record["image_id"]
        if record.get("mask"):
            mask = (base_dir / record["mask"]).resolve()
            with Image.open(mask) as im, Image.open(path) as source:
                if im.size != source.size or im.convert("L").getextrema()[1] == 0:
                    raise ValueError("Edit mask must be nonempty and match the source size")
                if source.getexif().get(274, 1) != 1:
                    raise ValueError("Normalize source EXIF orientation and align its mask before planning")
            record["mask"] = str(mask)
            record["mask_sha256"] = file_hash(mask)
        # Include held-out normals only in the leakage audit, never generation/references.
        if record["split"] == "train":
            pools[record["category"]].append(record)
    recipe_ids = set()
    for recipe in recipes:
        require_text(recipe, ("recipe_id", "category", "prompt", "normal_prompt", "detailed_prompt", "anomaly_phrase"))
        if recipe["recipe_id"] in recipe_ids:
            raise ValueError("Duplicate recipe_id")
        recipe_ids.add(recipe["recipe_id"])
    jobs = []
    for category, pool in sorted(pools.items()):
        choices = sorted((r for r in recipes if r["category"] == category), key=lambda r: r["recipe_id"])
        if not choices:
            raise ValueError("No recipes for category: " + category)
        for source in sorted(pool, key=lambda r: r["image_id"]):
            candidates = sorted((r for r in pool if r["group_id"] != source["group_id"]), key=lambda r: r["image_id"])
            if len(candidates) < k:
                raise ValueError(f"Need {k} distinct references outside source group for {source['image_id']}")
            # Fixed order across variants and k ablations: k=1 is a prefix of k=4.
            rng = random.Random(f"{seed}:{source['image_id']}")
            rng.shuffle(candidates)
            recipe_offset = int(digest([seed, source["image_id"], "recipe"])[:8], 16)
            for variant in range(variants):
                recipe = choices[(recipe_offset + variant) % len(choices)]
                generation_seed = int(digest([seed, source["image_id"], variant])[:8], 16)
                job = dict(source=source, references=candidates[:k], recipe=recipe,
                           seed=generation_seed, variant=variant)
                job["sample_id"] = "synthetic_" + digest(job)[:24]
                jobs.append(job)
    if not jobs:
        raise ValueError("No training normals available")
    return dict(version=VERSION, k=k, variants=variants, seed=seed, jobs=jobs)


def store_plan(root, plan):
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Plan differs; use a fresh output directory")
    save(path, plan)


def build_dataset(normal_image_paths, *, category, recipes_path, output_path, model_path,
                  k=4, variants=1, seed=42, group_ids=None, steps=50, preservation=0.5,
                  caption_command=None, verify_command=None, timeout=300):
    """Generate candidates from paths; optionally caption, verify and export them.

    Omit both annotation commands to defer the model choice. The return value then
    has status='awaiting_captioning' and a review gallery, with no training export.
    When both commands are supplied, return status='exported', manifest and report.
    Existing matching plans and completed stages are resumed, never regenerated.
    """
    if (caption_command is None) != (verify_command is None):
        raise ValueError("Supply both caption_command and verify_command, or omit both")
    if caption_command is not None:
        validate_commands(caption_command, verify_command)
    if steps < 2 or not 0 <= preservation < 1:
        raise ValueError("Require steps >= 2 and 0 <= preservation < 1")
    if not isinstance(model_path, (str, Path)) or not str(model_path).strip():
        raise ValueError("Supply a diffusion model path or model ID")
    plan = plan_from_paths(normal_image_paths, category=category, recipes_path=recipes_path,
                           k=k, variants=variants, seed=seed, group_ids=group_ids)
    root = Path(output_path).expanduser().resolve()
    with locked(root):
        store_plan(root, plan)
        generate(root, dict(model_path=str(model_path), n_inference_steps=steps,
                            init_image_guidance_scale=preservation))
        if caption_command is None:
            review_gallery(root)
            return dict(status="awaiting_captioning", output_path=root, plan_path=root / "plan.json",
                        review_path=root / "review.html", planned=len(plan["jobs"]))
        annotate(root, caption_command, verify_command, timeout)
        report = export(root)
        return dict(status="exported", output_path=root, manifest_path=root / "train.jsonl", report=report)


def load_plan(root):
    plan = json.loads((root / "plan.json").read_text())
    if plan["version"] != VERSION:
        raise ValueError("Unsupported plan version")
    return plan


def copy_normal(root, record):
    if file_hash(record["image"]) != record["sha256"]:
        raise ValueError("Source changed since planning: " + record["image"])
    relative = "images/normal/" + record["sha256"] + ".png"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(record["image"]) as im:
        ImageOps.exif_transpose(im).convert("RGB").save(path)
    return relative


def resolve_tokens(tokenizer, prompt, phrase):
    ids = tokenizer(prompt)["input_ids"]
    target = tokenizer(phrase, add_special_tokens=False)["input_ids"]
    matches = [i for i in range(1, len(ids) - len(target)) if ids[i:i + len(target)] == target]
    if not target or len(matches) != 1:
        raise ValueError("anomaly_phrase must tokenize to exactly one occurrence in prompt")
    positions = list(range(matches[0], matches[0] + len(target)))
    if positions[-1] >= tokenizer.model_max_length - 1 or len(ids) > tokenizer.model_max_length:
        raise ValueError("Prompt would be truncated by the tokenizer")
    return positions


class AnomalyAnyGenerator:
    def __init__(self, root, options):
        import torch
        from config import RunConfig
        from run import load_model
        if not torch.cuda.is_available():
            raise RuntimeError("Dataset generation requires CUDA; run this stage on the GPU host")
        self.options = options
        self.config = RunConfig(prompt="", output_path=root, **options)
        self.model = load_model(self.config)
        self.metadata = dict(model_path=self.config.model_path or "CompVis/stable-diffusion-v1-4",
                             torch_version=torch.__version__)

    def __call__(self, job, source, destination):
        import torch
        from dataclasses import replace
        from run import run_on_prompt_and_masked_image
        from utils.ptp_utils import AttentionStore
        recipe = job["recipe"]
        config = replace(self.config, prompt=recipe["prompt"])
        indices = resolve_tokens(self.model.tokenizer, recipe["prompt"], recipe["anomaly_phrase"])
        mask = job["source"].get("mask")
        if mask and file_hash(mask) != job["source"]["mask_sha256"]:
            raise ValueError("Mask changed since planning")
        with Image.open(source) as im:
            image, _ = run_on_prompt_and_masked_image(
                prompt=[recipe["prompt"]], model=self.model, controller=AttentionStore(),
                token_indices=indices, init_image=im.convert("RGB"),
                init_image_guidance_scale=config.init_image_guidance_scale,
                mask_image=mask, attention_target_mask_path=mask,
                attention_target_mask_weight=config.attention_target_mask_weight,
                seed=torch.Generator("cuda").manual_seed(job["seed"]), config=config,
                normal_prompt=recipe["normal_prompt"], detailed_prompt=recipe["detailed_prompt"])
        image.save(destination)
        return dict(self.metadata, token_indices=indices)


def generate(root, options, factory=AnomalyAnyGenerator):
    plan = load_plan(root)
    # Freeze the effective settings. A fresh directory is required for changed settings.
    identity = dict(plan=digest(plan), options=options, version=VERSION,
                    code={name: file_hash(Path(__file__).parent / name) for name in
                          ("idc_dataset.py", "run.py", "config.py", "clip_pipeline_attend_and_excite.py", "clip_loss.py")})
    receipt = root / "generation.json"
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError("Generation inputs/settings/code changed; use a fresh output directory")
    save(receipt, identity)
    backend = None
    errors = 0
    for job in plan["jobs"]:
        sid = job["sample_id"]
        state = root / "candidates" / (sid + ".json")
        if state.exists():
            candidate = json.loads(state.read_text())
            check_images(root, candidate)
            continue
        try:
            source = copy_normal(root, job["source"])
            references = [copy_normal(root, r) for r in job["references"]]
            query = "images/anomalous/" + sid + ".png"
            destination = root / query
            destination.parent.mkdir(parents=True, exist_ok=True)
            if backend is None:
                backend = factory(root, options)
            metadata = backend(job, root / source, destination)
            with Image.open(root / source) as before, Image.open(destination) as after:
                before = before.convert("RGB").resize(after.size, Image.Resampling.LANCZOS)
                difference = ImageChops.difference(before, after.convert("RGB"))
                # Diagnostic only: this is NOT an anomaly segmentation mask.
                mae = sum(ImageStat.Stat(difference).mean) / (3 * 255)
            if mae == 0:
                raise ValueError("Generation is pixel-identical to the normal source")
            paths = [source, query] + references
            candidate = dict(sample_id=sid, split="train", category=job["source"]["category"],
                             source_image=source, query_image=query, reference_images=references,
                             paired_normal_image=source, split_group=job["source"]["group_id"],
                             source_dataset="AnomalyAny", dataset_name="AnomalyAny",
                             is_anomalous=True, provenance="synthetic", generation=metadata,
                             mean_absolute_change=mae,
                             image_hashes={p: file_hash(root / p) for p in paths})
            if job["source"].get("mask"):
                mask_path = "images/edit_masks/" + sid + ".png"
                (root / mask_path).parent.mkdir(parents=True, exist_ok=True)
                with Image.open(job["source"]["mask"]) as mask:
                    mask.convert("L").save(root / mask_path)
                candidate["edit_mask"] = mask_path
                candidate["image_hashes"][mask_path] = file_hash(root / mask_path)
            save(state, candidate)
        except Exception as exc:
            errors += 1
            save(root / "errors" / (sid + ".json"), dict(
                sample_id=sid, error=str(exc),
                error_type=type(exc).__module__ + "." + type(exc).__qualname__,
                traceback=traceback.format_exc()))
            print(f"{sid}: {exc}", flush=True)
            # Tensor/program/runtime failures (including CUDA OOM) are not a
            # rejected edit. Stop before repeating the same failure for hours.
            # Completed candidates remain available for an unchanged-code retry.
            if backend is None or isinstance(exc, RuntimeError):
                raise
    if errors:
        raise RuntimeError(f"{errors} generations failed; successful samples saved. Inspect errors/ and rerun.")


def candidates(root):
    for job in load_plan(root)["jobs"]:
        path = root / "candidates" / (job["sample_id"] + ".json")
        if path.exists():
            yield json.loads(path.read_text())


def check_images(root, candidate):
    for path, expected in candidate["image_hashes"].items():
        if file_hash(root / path) != expected:
            raise ValueError("Candidate image changed: " + path)


def visual_request(root, candidate):
    # Explicit allowlist: no recipes, intended anomaly types, masks or generation prompts.
    return dict(sample_id=candidate["sample_id"],
                source_image=str((root / candidate["source_image"]).resolve()),
                query_image=str((root / candidate["query_image"]).resolve()),
                reference_images=[str((root / p).resolve()) for p in candidate["reference_images"]])


def invoke(command, request, timeout):
    result = subprocess.run(command, input=json.dumps(request), text=True,
                            capture_output=True, timeout=timeout, check=True)
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("Annotation adapter must return a JSON object")
    return value


def validate_commands(*commands):
    for command in commands:
        if not isinstance(command, list) or not command or any(not isinstance(s, str) or not s for s in command):
            raise ValueError("Commands must be nonempty argv lists of strings")


def annotate(root, caption_command, verify_command, timeout):
    validate_commands(caption_command, verify_command)
    command_files = {str(Path(arg).resolve()): file_hash(arg)
                     for command in (caption_command, verify_command) for arg in command
                     if Path(arg).is_file()}
    identity = dict(caption_command=caption_command, verify_command=verify_command,
                    command_files=command_files,
                    caption_instruction=CAPTION_INSTRUCTION, verify_instruction=VERIFY_INSTRUCTION)
    receipt = root / "annotation.json"
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError("Annotation setup changed; use a fresh output directory")
    save(receipt, identity)
    for candidate in candidates(root):
        check_images(root, candidate)
        sid = candidate["sample_id"]
        path = root / "reviews" / (sid + ".json")
        if path.exists():
            prior = json.loads(path.read_text())
            if prior["candidate_sha256"] != digest(candidate):
                raise ValueError("Review belongs to a different candidate")
            continue
        request = visual_request(root, candidate)
        caption = invoke(caption_command, dict(request, instruction=CAPTION_INSTRUCTION), timeout)
        require_text(caption, ("annotator",))
        if not isinstance(caption.get("caption"), str):
            raise ValueError("Caption adapter must return a caption string")
        review = invoke(verify_command, dict(request, caption=caption["caption"], instruction=VERIFY_INSTRUCTION), timeout)
        review.update(sample_id=sid, caption=caption["caption"], annotator=caption["annotator"],
                      candidate_sha256=digest(candidate), review_method="visual_model",
                      caption_annotation=caption)
        rejection_reasons(review)  # Reject malformed judgments before checkpointing.
        save(path, review)


def rejection_reasons(review):
    require_text(review, ("reviewer", "annotator", "evidence"))
    if not isinstance(review.get("caption"), str):
        raise ValueError("Review caption must be a string")
    if not isinstance(review.get("checks"), dict) or any(type(review["checks"].get(k)) is not bool for k in CHECKS):
        raise ValueError("Review requires explicit booleans for every visual check")
    reasons = [k for k in CHECKS if not review["checks"][k]]
    if not review["caption"].strip():
        reasons.append("empty_caption")
    return reasons


def review_gallery(root):
    cards, rows = [], []
    for c in candidates(root):
        check_images(root, c)
        sid = c["sample_id"]
        figures = []
        for label, path in [("Normal source", c["source_image"]), ("Generated query", c["query_image"])] + [("Normal reference", p) for p in c["reference_images"]]:
            figures.append(f'<figure><img src="{html.escape(path, quote=True)}"><figcaption>{label}</figcaption></figure>')
        cards.append(f'<article><h2>{sid}</h2><div>{"".join(figures)}</div></article>')
        rows.append(dict(sample_id=sid, candidate_sha256=digest(c), caption="", annotator="",
                         reviewer="", evidence="", checks={k: None for k in CHECKS}))
    (root / "review.html").write_text('<!doctype html><meta charset="utf-8"><title>Synthetic IDC review</title>'
        '<style>body{font-family:system-ui;margin:2rem}article{border-top:1px solid #aaa}div{display:flex;flex-wrap:wrap}'
        'figure{margin:8px}img{width:260px;height:260px;object-fit:contain}</style>'
        '<h1>Image-grounded caption review</h1><p>Fill a copy of review_template.jsonl after inspecting each image. '
        'All checks must be explicit true/false. Generation prompts are withheld.</p>' + "".join(cards), encoding="utf-8")
    write_rows(root / "review_template.jsonl", rows)


def export(root, human_reviews=None):
    items = list(candidates(root))
    known = {c["sample_id"] for c in items}
    reviews = {}
    if human_reviews:
        for review in read_rows(human_reviews):
            sid = review["sample_id"]
            if sid not in known or sid in reviews:
                raise ValueError("Unknown or duplicate review ID: " + sid)
            rejection_reasons(review)
            reviews[sid] = dict(review, review_method="human")
    accepted, rejected = [], []
    for c in items:
        check_images(root, c)
        sid = c["sample_id"]
        review_path = root / "reviews" / (sid + ".json")
        review = reviews.get(sid)
        if review is None and review_path.exists():
            review = json.loads(review_path.read_text())
        if review is None:
            rejected.append(dict(sample_id=sid, reasons=["unreviewed"]))
            continue
        if review.get("candidate_sha256") != digest(c):
            raise ValueError("Stale review for " + sid)
        reasons = rejection_reasons(review)
        if reasons:
            rejected.append(dict(sample_id=sid, reasons=reasons, review=review))
        else:
            accepted.append(dict(c, caption=review["caption"].strip(), caption_candidates=[review["caption"].strip()], review=review))
    write_rows(root / "train.jsonl", accepted)
    write_rows(root / "rejected.jsonl", rejected)
    report = dict(planned=len(load_plan(root)["jobs"]), generated=len(items), accepted=len(accepted),
                  rejected_or_pending=len(rejected), accepted_by_category=dict(Counter(c["category"] for c in accepted)),
                  rejection_reasons=dict(Counter(reason for r in rejected for reason in r["reasons"])))
    save(root / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--catalog", type=Path, required=True)
    plan.add_argument("--recipes", type=Path, required=True)
    plan.add_argument("--k", type=int, default=4)
    plan.add_argument("--variants", type=int, default=1)
    plan.add_argument("--seed", type=int, default=42)
    gen = sub.add_parser("generate")
    gen.add_argument("--model-path", required=True)
    gen.add_argument("--steps", type=int, default=50)
    gen.add_argument("--preservation", type=float, default=0.5)
    annotation = sub.add_parser("annotate")
    annotation.add_argument("--caption-command", type=json.loads, required=True, help="JSON argv array; reads JSON stdin, writes JSON stdout")
    annotation.add_argument("--verify-command", type=json.loads, required=True)
    annotation.add_argument("--timeout", type=int, default=300)
    gallery = sub.add_parser("review")
    exp = sub.add_parser("export")
    exp.add_argument("--human-reviews", type=Path)
    for command in (plan, gen, annotation, gallery, exp):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    with locked(root):
        if args.stage == "plan":
            value = make_plan(args.catalog, args.recipes, args.k, args.variants, args.seed)
            store_plan(root, value)
            print(f"Planned {len(value['jobs'])} candidates")
        elif args.stage == "generate":
            if args.steps < 2 or not 0 <= args.preservation < 1:
                raise ValueError("Require steps >= 2 and 0 <= preservation < 1")
            generate(root, dict(model_path=args.model_path, n_inference_steps=args.steps,
                                init_image_guidance_scale=args.preservation))
        elif args.stage == "annotate":
            annotate(root, args.caption_command, args.verify_command, args.timeout)
        elif args.stage == "review":
            review_gallery(root)
        else:
            print(json.dumps(export(root, args.human_reviews), indent=2))


if __name__ == "__main__":
    main()
