# Synthetic anomaly difference-caption dataset

This pipeline creates training tuples `(k normal references, generated anomalous
query, visually grounded difference caption)`. Generation intent and annotation
are deliberately separate. A generated image is only a **candidate** until visual
review accepts both the edit and its caption. An edit that differs from the recipe
can be accepted if its actual visible anomaly is realistic and accurately captioned.

The stages are `plan → generate → annotate/review → export`. They run independently
so AnomalyAny's older diffusion environment and a modern vision-language model
server can use separate Python environments or GPU jobs. No model, data, or
weights are downloaded by the planning/review/export stages. Generation may load
or download diffusion and CLIP weights through the existing AnomalyAny code.

## Python function accepting paths

You do not need an image catalog to use the Python API. Supply a list of normal
image paths from **one category/view and the training split** when the data are
available. Add the repository's `src` directory to `PYTHONPATH`, then import:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

```python
from pathlib import Path
from idc_dataset import build_dataset, plan_from_paths

normal_paths = sorted(Path("/data/bottle/train/good").glob("*.png"))

# Optional: inspect the plan without loading any diffusion or captioning model.
plan = plan_from_paths(
    normal_paths,
    category="bottle",
    recipes_path="configs/idc_recipes.example.json",
    k=4,
)

# Generate candidates. The captioning model can be chosen later.
result = build_dataset(
    normal_paths,
    category="bottle",
    recipes_path="configs/idc_recipes.example.json",
    output_path="/data/synthetic_idc",
    model_path="/models/stable-diffusion-v1-4",
    k=4,
    variants=2,
)
assert result["status"] == "awaiting_captioning"
print(result["review_path"])
```

The function accepts `str` or `Path` entries; relative paths resolve from the
caller's working directory. It records the resolved paths and creates its own
plan. Path ordering does not change the result. By default, each path represents
a separate specimen. If multiple images depict the same physical specimen,
pass `group_ids=[...]` with one specimen ID per path; these images are then excluded
together from that source's reference set. At least k eligible references must
remain per source. For multiple categories, masks, or auditing held-out normal
images, use the catalog workflow below.

Omitting both `caption_command` and `verify_command` leaves candidates pending and
writes a review gallery; it does not create a training manifest or invent captions.
Later, run the annotation/export CLI stages, or call `build_dataset` again with the
same inputs and both command lists. Completed generations are reused. With those
commands configured, the function returns `status="exported"`, `manifest_path`, and
the acceptance report. The existing CUDA requirement applies to generation.

Captioning remains an interchangeable component. Once pilot images exist, compare
candidate vision models on a small manually judged subset, focusing on visible-detail
accuracy, missed changes, and hallucinations. The interface supports that later
decision without coupling the dataset format to a particular model or provider.

## 1. Input contract and deterministic planning

Provide a JSONL catalog of confirmed normal images. Paths are absolute or relative
to the catalog file, never relative to the current shell directory:

```json
{"image_id":"bottle_001","image":"normals/001.png","category":"bottle","group_id":"object_001","split":"train","is_normal":true}
{"image_id":"bottle_002","image":"normals/002.png","category":"bottle","group_id":"object_002","split":"train","is_normal":true}
```

`category` defines the pool of interchangeable normals: use a fine-grained key
such as `dataset/product/view` when different views or product variants should
not be mixed. `group_id` is the physical specimen/acquisition group, **not** a
random per-image identifier when several images depict the same specimen.
Group IDs must be globally unique across datasets. An optional `mask` is a path
to a same-size, nonempty edit-region mask: white means editable. Masks guide
generation; they are not verified anomaly segmentation labels. Supply upright
images and masks in the same orientation.

Include held-out normal rows as `validation` or `test` to audit group overlap and
duplicate pixels. Only `train` rows can become sources or references. This does
not replace auditing against held-out real anomalous images, which are outside
this catalog. Upstream real/synthetic partitions must already share a single
specimen-level split policy. Recompressed/near duplicates require an additional
dataset-specific audit; exact decoded-pixel duplicates are rejected here.

Each source needs at least k distinct normal images in the same category outside
its specimen group. Source images are excluded from the reference set. References
are sampled without replacement; different views of another specimen are allowed.
The order is fixed across variants and k ablations. A k=1 reference set is the
prefix of k=4 when inputs and seed match.

Recipes are category-specific proposals, not captions. Adapt
`configs/idc_recipes.example.json` to plausible anomalies for your images. The
`anomaly_phrase` must occur exactly once as a token subsequence in the short prompt;
actual CLIP token indices are resolved with the loaded diffusion tokenizer.
Variants cycle through category recipes with different reproducible seeds.

```bash
python src/idc_dataset.py plan \
  --catalog /data/normals.jsonl \
  --recipes configs/idc_recipes.example.json \
  --k 4 --variants 2 --seed 42 --output /data/synthetic_idc
```

Planning uses Python >=3.10 and Pillow. It hashes inputs, validates all images,
and writes an immutable `plan.json`. Use a fresh output directory to change the
plan or generation settings. Start with a small representative catalog to tune
recipes and estimate acceptance rates before generating the entire dataset.

## 2. Generate on the CUDA host

Use this repository's generation environment and a local Stable Diffusion 1.x
checkpoint compatible with the existing pipeline. The wrapper does not broaden
the underlying AnomalyAny model compatibility.

```bash
python src/idc_dataset.py generate \
  --output /data/synthetic_idc \
  --model-path /models/stable-diffusion-v1-4 \
  --steps 50 --preservation 0.5
```

Higher `preservation` starts later in this repository's denoising schedule and
preserves more of the normal source. It is **not** the usual img2img strength
convention. Tune on a development subset. The backend retains AnomalyAny's native
resolution/resize behavior; inspect small anomalies and aspect-ratio distortion.
References and the normal source are copied as upright RGB PNGs, while queries
use the generator's output size. SMORER's image preprocessing must resize both.

Generation loads the diffusion pipeline once, checkpoints each completed image,
and resumes after interruption. Images and provenance/settings/code hashes are
checked on resume. Errors are saved under `errors/` with their exception type and
full traceback. Model initialization failures and runtime failures (including
tensor shape errors and CUDA out-of-memory errors) stop immediately after that
record is written. Per-image validation failures may continue to other candidates,
but the stage still exits unsuccessfully if any fail. An unchanged-code retry
retries unfinished images. Error files are historical;
`candidates/` is authoritative for completion. A file lock prevents concurrent
writers to one output directory. Use separate catalogs/output directories for
parallel shards; merge only after a global split/duplicate audit.

The normalized pixel MAE is diagnostic, not a semantic quality score or a mask.
Pixel-identical outputs fail immediately. All other outputs still require review
for missing anomalies, identity drift, extra changes, and implausible appearance.
The original AnomalyAny implementation also reloads its CLIP guidance models
per image; this remains a throughput limitation to profile on the GPU host.

### Prompt-direction correction (2026-11-28)

The prompt update now averages embeddings over the token axis independently for
each batch row, then compares direction vectors over the embedding-feature axis.
Previously it averaged over the batch and left selected token counts (2 or 3)
to be compared with all 77 text positions. One selected token broadcast silently,
but its cosine objective was also incorrect. The correction therefore requires a
**fresh output pool for all candidates**, including single-token cases; preserve
old candidates and receipts as historical evidence rather than mixing them into
the corrected generation. Frozen source data, recipes, seeds, model files and
runtime dependencies can be reused. Source hashes still reject in-place recovery.

The supplied SMORER receipt reports 294 candidate records and 2,386 unresolved
errors in its old pool: 2,175 two-token mismatches, 210 three-token mismatches and
one CUDA OOM. These candidates are not accepted or captioned training examples.
A subsequent CIR receipt confirms all 23 tensor/dataset tests passed in 1.740
seconds inside the sealed diffusion environment, after its 23,703 files and one
symlink were verified. The printed tensor and OOM messages were deliberate test
fixtures. SMORER's recovery cancelled the old chain, then stopped at a read-only
exclusive-lock descriptor error before submitting corrected generation. Its
launcher repair can resume that retained pre-submission record. Actual corrected
GPU generation, image quality and GPU memory behavior remain unverified.

## 3. Caption the images, then verify the caption

The captioner sees the normal references, original normal source, and generated
query. It receives **no recipe, requested anomaly label, generation prompt, or
edit mask**. It writes a concise description of the visible change. A separate
verification call sees those images plus the proposed caption and must explicitly
judge all of:

- A visible anomaly is present and the references are normal.
- The query preserves object identity and looks plausible.
- Every caption claim is supported, and salient anomalous changes are covered.

The source is annotation-only evidence: the caption must also describe a difference
meaningful against the normal references. It is not an extra SMORER reference.

### Vision model server

`src/idc_vlm_adapter.py` sends labeled images as inline PNGs to an explicitly
configured multimodal chat server. It uses the multi-image message format documented
by [vLLM](https://docs.vllm.ai/en/v0.12.0/features/multimodal_inputs/).
Use a model/server configured to accept at least `k + 2` images per request.
Run the server in its own environment, after generation has released GPU memory.
The adapter uses only the standard library and Pillow. It never starts a server
or installs a model.

Copy `configs/idc_vlm.example.json` to caption and verifier config files, then set
the served model name and actual pinned revision. `revision` records your deployment
identity; it does not pin or verify the remote server's weights. Optionally set
`api_key_env` to the name of an environment variable containing the server key.
The server URL is explicit; images are transmitted to that configured server.

```bash
python src/idc_dataset.py annotate --output /data/synthetic_idc \
  --caption-command '["python","src/idc_vlm_adapter.py","--config","/data/caption.json"]' \
  --verify-command '["python","src/idc_vlm_adapter.py","--config","/data/verifier.json"]'
```

Commands are argv arrays, not shell strings. Each reads one JSON request from stdin
and returns one JSON object to stdout. Requests contain absolute image paths,
an instruction, and (verification only) the candidate caption. Log diagnostics to
stderr. The adapter fails on truncated or malformed responses; it never substitutes
the generation prompt as a caption. Failed annotations remain pending and can be
retried. Successful judgments are saved per sample, including rejections.

Prefer a different verifier model or human audit. Two calls to one model are
separate passes but do not provide independent evidence of correctness. Model
judgments are filters, not ground truth: measure their precision on a blinded,
manually reviewed subset, including rejected samples, before large-scale use.
Freeze adapter scripts/configuration and model revisions for a run. Command strings
and file arguments (including adapter/config files) are hashed; external dependency
or server weight changes cannot be automatically detected.

### Human annotation or override

```bash
python src/idc_dataset.py review --output /data/synthetic_idc
```

Open `review.html` and fill a **copy** of `review_template.jsonl`. Each row already
binds its sample ID to a candidate hash. Add a caption, annotator/reviewer identities,
brief visual evidence, and true/false for every check. False rejects the sample.
Leave uncertain samples out of the completed file; do not invent captions. Templates
with empty identities or null checks cannot be exported. A valid review looks like:

```json
{"sample_id":"FROM_TEMPLATE","candidate_sha256":"FROM_TEMPLATE","caption":"A narrow jagged crack runs down the left side of the bottle.","annotator":"reviewer-A","reviewer":"reviewer-B","evidence":"The query shows a dark jagged line absent from the source and references; the bottle and background otherwise remain consistent.","checks":{"visible_anomaly":true,"normal_references":true,"preserves_identity":true,"realistic":true,"caption_supported":true,"caption_complete":true}}
```

This is a format example, not a caption for an actual generated image.

## 4. Export the accepted tuples

```bash
python src/idc_dataset.py export --output /data/synthetic_idc
# Or apply explicit human decisions, overriding model decisions for matching IDs:
python src/idc_dataset.py export --output /data/synthetic_idc \
  --human-reviews /data/completed_reviews.jsonl
```

`train.jsonl` contains accepted rows only. `rejected.jsonl` records rejected and
unreviewed candidates, and `report.json` counts planned/generated/accepted samples,
category coverage, and rejection reasons. Inspect planned versus generated counts:
export intentionally supports an incomplete generation run. Trust new exports only
after the command exits successfully. There is no synthetic validation/test export.

Each accepted row provides the existing SMORER manifest fields:

```text
sample_id, split="train", category, reference_images=[...], query_image,
caption, caption_candidates=[caption], is_anomalous=true,
paired_normal_image, source_dataset, dataset_name, split_group
```

Paths are relative to the **output dataset root**. `paired_normal_image` is the
unedited source, excluded from the reference set. Additional fields carry synthetic
provenance, image hashes, generation diagnostics and full review decisions.
`plan.json` links sample IDs to recipes, seeds, original source paths and group IDs.
The directory is portable after generation; preserve its manifests and image tree.

This matches SMORER's intermediate manifest convention, not its final extracted
feature/vocabulary/training artifacts. Feed accepted records through the appropriate
SMORER preparation/feature extraction workflow. A dataset adapter may still be
needed for synthetic/real mixing and resolving paired normal sample IDs. This
pipeline does not modify the neighboring SMORER repository or run training.

## Research protocol

Keep the real validation/test sets and their normal reference policy fixed for all
runs. Compare synthetic-only, real-only, and mixed supervision with the same model,
training budget, normal negatives, and evaluation captions. Here synthetic-only
means synthetic anomalous supervision; the source/reference images are still real.

For data efficiency, choose nested subsets of real anomalous **specimens** (for
example 100%, 50%, 25%, 10%, 0%) with several seeds, holding the synthetic pool fixed.
Track unique source specimens as well as tuple counts: multiple generated variants
are correlated, not independent new objects. Report caption quality on held-out real
anomalies separately from normal-query performance, and audit hallucinated details.
Report acceptance/yield and manual caption-grounding precision by category/anomaly
appearance; filtering can distort the generated anomaly distribution.

The original source is useful as a paired normal query for SMORER's binary head.
Add an explicit normal-caption cohort in SMORER's preparation stage rather than
silently labeling failed anomaly generations as normal. No experiment results or
claims of real-anomaly transfer follow from running this generator alone.

## Lightweight verification

```bash
python -m unittest discover -s tests -v
```

Tests use small fixture images and a fake generator, with no GPU or downloaded
models. Actual diffusion quality, VRAM requirements, and model-based caption
grounding still require a GPU pilot and human evaluation.
