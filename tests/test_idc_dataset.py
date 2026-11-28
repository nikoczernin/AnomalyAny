"""Contract tests; no diffusion/VLM imports or network requests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import idc_dataset as pipeline
import idc_vlm_adapter as adapter


class FakeGenerator:
    calls = 0

    def __init__(self, root, options):
        pass

    def __call__(self, job, source, destination):
        type(self).calls += 1
        with Image.open(source) as im:
            ImageDraw.Draw(im).line((2, 2, 10, 12), fill="black", width=2)
            im.save(destination)
        return {"backend": "TEST_FIXTURE_ONLY"}


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / "dataset"
        self.rows = []
        for i in range(7):
            image = self.root / f"normal_{i}.png"
            Image.new("RGB", (16, 16), (120 + i * 10, 130, 140)).save(image)
            self.rows.append(dict(image_id=str(i), image=image.name, category="bottle",
                                  group_id=f"object_{i}", split="train" if i < 6 else "test", is_normal=True))
        self.catalog = self.root / "normals.jsonl"
        pipeline.write_rows(self.catalog, self.rows)
        self.recipes = self.root / "recipes.json"
        pipeline.save(self.recipes, [dict(recipe_id="crack", category="bottle", prompt="a bottle with a crack",
                                         normal_prompt="a bottle", detailed_prompt="a bottle with a dark crack",
                                         anomaly_phrase="crack")])
        FakeGenerator.calls = 0

    def plan(self, k=2):
        return pipeline.make_plan(self.catalog, self.recipes, k, 2, 42)

    def generate(self):
        pipeline.save(self.output / "plan.json", self.plan())
        pipeline.generate(self.output, {}, FakeGenerator)
        return list(pipeline.candidates(self.output))

    def review(self, c, **changes):
        review = dict(sample_id=c["sample_id"], candidate_sha256=pipeline.digest(c),
                      caption="A dark jagged line crosses the surface.", annotator="human-A",
                      reviewer="human-B", evidence="The dark line is absent from all normals.",
                      checks={key: True for key in pipeline.CHECKS})
        review.update(changes)
        return review

    def test_determinism_and_k_prefix_without_source_or_holdout_leakage(self):
        one, four = self.plan(1), self.plan(4)
        self.assertEqual(one, self.plan(1))
        self.assertEqual(len(one["jobs"]), 12)
        for small, large in zip(one["jobs"], four["jobs"]):
            self.assertEqual(small["references"], large["references"][:1])
            self.assertEqual(small["seed"], large["seed"])
            self.assertEqual(small["recipe"], large["recipe"])
            self.assertTrue(all(r["split"] == "train" for r in large["references"]))
            self.assertTrue(all(r["group_id"] != large["source"]["group_id"] for r in large["references"]))

    def test_path_api_is_order_independent_and_excludes_specimen_groups(self):
        paths = [self.root / r["image"] for r in self.rows[:6]]
        groups = ["specimen-A", "specimen-A", "specimen-B", "specimen-B", "specimen-C", "specimen-C"]
        first = pipeline.plan_from_paths(paths, category="bottle", recipes_path=self.recipes,
                                         k=4, group_ids=groups)
        second = pipeline.plan_from_paths(reversed(paths), category="bottle", recipes_path=self.recipes,
                                          k=4, group_ids=reversed(groups))
        self.assertEqual(first, second)
        for job in first["jobs"]:
            self.assertTrue(all(r["group_id"] != job["source"]["group_id"] for r in job["references"]))
        with self.assertRaisesRegex(ValueError, "one specimen ID per image"):
            pipeline.plan_from_paths(paths, category="bottle", recipes_path=self.recipes, group_ids=["only-one"])

    def test_path_api_defers_captioning_without_export_and_resumes(self):
        real_generate = pipeline.generate
        paths = [self.root / r["image"] for r in self.rows[:6]]
        kwargs = dict(category="bottle", recipes_path=self.recipes, output_path=self.output,
                      model_path="fixture-model", k=2)
        with patch.object(pipeline, "generate", side_effect=lambda root, options: real_generate(root, options, FakeGenerator)):
            result = pipeline.build_dataset(paths, **kwargs)
            self.assertEqual(result["status"], "awaiting_captioning")
            self.assertTrue(result["review_path"].exists())
            self.assertFalse((self.output / "train.jsonl").exists())
            self.assertEqual(result["planned"], len(paths))
            pipeline.build_dataset(paths, **kwargs)
            self.assertEqual(FakeGenerator.calls, len(paths))

    def test_path_api_requires_verifier_before_starting_generation(self):
        with patch.object(pipeline, "generate") as generate:
            with self.assertRaisesRegex(ValueError, "Supply both"):
                pipeline.build_dataset([], category="bottle", recipes_path=self.recipes,
                                       output_path=self.output, model_path="fixture-model",
                                       caption_command=["fixture-captioner"])
            generate.assert_not_called()

    def test_path_api_can_produce_captioned_tuples_when_configured(self):
        real_generate = pipeline.generate
        paths = [self.root / r["image"] for r in self.rows[:3]]

        def invoke(command, request, timeout):
            if "caption" not in request:
                return dict(caption="A dark line crosses the surface.", annotator="fixture-captioner")
            return dict(reviewer="fixture-verifier", evidence="A visible dark line.",
                        checks={key: True for key in pipeline.CHECKS})

        with patch.object(pipeline, "generate", side_effect=lambda root, options: real_generate(root, options, FakeGenerator)), \
                patch.object(pipeline, "invoke", side_effect=invoke):
            result = pipeline.build_dataset(paths, category="bottle", recipes_path=self.recipes,
                                            output_path=self.output, model_path="fixture-model", k=1,
                                            caption_command=["captioner"], verify_command=["verifier"])
        self.assertEqual(result["status"], "exported")
        self.assertEqual(result["report"]["accepted"], len(paths))
        self.assertTrue(all(len(row["reference_images"]) == 1 and row["caption"]
                            for row in pipeline.read_rows(result["manifest_path"])))

    def test_rejects_group_leakage_and_pixel_duplicates(self):
        self.rows[-1]["group_id"] = self.rows[0]["group_id"]
        pipeline.write_rows(self.catalog, self.rows)
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            self.plan()
        self.rows[-1]["group_id"] = "unique"
        self.rows[-1]["image"] = self.rows[0]["image"]
        pipeline.write_rows(self.catalog, self.rows)
        with self.assertRaisesRegex(ValueError, "Duplicate image pixels"):
            self.plan()

    def test_rejects_insufficient_reference_pool(self):
        with self.assertRaisesRegex(ValueError, "distinct references"):
            self.plan(6)

    def test_generation_resume_and_changed_settings(self):
        items = self.generate()
        self.assertEqual(FakeGenerator.calls, len(items))
        pipeline.generate(self.output, {}, FakeGenerator)
        self.assertEqual(FakeGenerator.calls, len(items))
        with self.assertRaisesRegex(ValueError, "changed"):
            pipeline.generate(self.output, {"n_inference_steps": 10}, FakeGenerator)

    def test_runtime_failures_stop_after_first_error_and_preserve_completed_candidates(self):
        messages = ("The size of tensor a (2) must match the size of tensor b (77)",
                    "CUDA out of memory. Test fixture only.")
        for index, message in enumerate(messages):
            with self.subTest(message=message):
                output = self.root / ("runtime-failure-" + str(index))
                plan = self.plan()
                pipeline.save(output / "plan.json", plan)
                calls = []

                class BrokenGenerator(FakeGenerator):
                    def __call__(self, job, source, destination):
                        calls.append(job["sample_id"])
                        if len(calls) == 2:
                            raise RuntimeError(message)
                        return super().__call__(job, source, destination)

                with self.assertRaisesRegex(RuntimeError, "tensor|CUDA"):
                    pipeline.generate(output, {}, BrokenGenerator)
                self.assertEqual(calls, [job["sample_id"] for job in plan["jobs"][:2]])
                completed = list(pipeline.candidates(output))
                self.assertEqual(len(completed), 1)
                pipeline.check_images(output, completed[0])
                errors = list((output / "errors").glob("*.json"))
                self.assertEqual(len(errors), 1)
                error = json.loads(errors[0].read_text())
                self.assertEqual(error["error"], message)
                self.assertEqual(error["error_type"], "builtins.RuntimeError")
                self.assertIn("raise RuntimeError(message)", error["traceback"])
                self.assertIn(message, error["traceback"])

    def test_per_image_validation_error_still_allows_other_candidates(self):
        plan = self.plan()
        pipeline.save(self.output / "plan.json", plan)
        calls = []

        class OneInvalidImage(FakeGenerator):
            def __call__(self, job, source, destination):
                calls.append(job["sample_id"])
                if len(calls) == 1:
                    raise ValueError("Fixture image is invalid")
                return super().__call__(job, source, destination)

        with self.assertRaisesRegex(RuntimeError, "1 generations failed"):
            pipeline.generate(self.output, {}, OneInvalidImage)
        self.assertEqual(len(calls), len(plan["jobs"]))
        self.assertEqual(len(list(pipeline.candidates(self.output))), len(plan["jobs"]) - 1)
        error = json.loads((self.output / "errors" / (calls[0] + ".json")).read_text())
        self.assertEqual(error["error_type"], "builtins.ValueError")
        self.assertIn("ValueError: Fixture image is invalid", error["traceback"])

    def test_export_is_fail_closed_and_keeps_review_evidence(self):
        items = self.generate()
        self.assertEqual(pipeline.export(self.output)["accepted"], 0)
        reviews = [self.review(items[0]), self.review(items[1])]
        reviews[1]["checks"]["caption_supported"] = False
        path = self.root / "reviews.jsonl"
        pipeline.write_rows(path, reviews)
        report = pipeline.export(self.output, path)
        self.assertEqual(report["accepted"], 1)
        accepted = pipeline.read_rows(self.output / "train.jsonl")[0]
        self.assertEqual(accepted["caption"], reviews[0]["caption"])
        self.assertNotIn(accepted["paired_normal_image"], accepted["reference_images"])
        self.assertEqual(accepted["review"]["evidence"], reviews[0]["evidence"])
        self.assertEqual(report["rejection_reasons"]["caption_supported"], 1)

    def test_template_and_stale_review_cannot_be_accepted(self):
        items = self.generate()
        pipeline.review_gallery(self.output)
        with self.assertRaises(ValueError):
            pipeline.export(self.output, self.output / "review_template.jsonl")
        path = self.root / "reviews.jsonl"
        pipeline.write_rows(path, [self.review(items[0], candidate_sha256="wrong")])
        with self.assertRaisesRegex(ValueError, "Stale review"):
            pipeline.export(self.output, path)
        (self.output / items[0]["query_image"]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Candidate image changed"):
            pipeline.export(self.output)

    def test_prompt_blind_caption_and_verification_requests(self):
        items = self.generate()
        requests = []

        def fake_invoke(command, request, timeout):
            requests.append(request)
            self.assertEqual(set(request) - {"caption"},
                             {"sample_id", "source_image", "query_image", "reference_images", "instruction"})
            self.assertNotIn("crack", json.dumps(request))
            if "caption" not in request:
                return dict(caption="A dark line crosses the surface.", annotator="fixture-captioner")
            return dict(reviewer="fixture-verifier", evidence="A visible dark line.",
                        checks={key: True for key in pipeline.CHECKS})

        with patch.object(pipeline, "invoke", side_effect=fake_invoke):
            pipeline.annotate(self.output, ["fixture-captioner"], ["fixture-verifier"], 10)
            pipeline.annotate(self.output, ["fixture-captioner"], ["fixture-verifier"], 10)
        self.assertEqual(len(requests), 2 * len(items))
        self.assertEqual(pipeline.export(self.output)["accepted"], len(items))

    def test_boolean_strings_are_rejected(self):
        row = self.review({"sample_id": "x"})
        row["checks"]["visible_anomaly"] = "true"
        with self.assertRaisesRegex(ValueError, "explicit booleans"):
            pipeline.rejection_reasons(row)

    def test_adapter_includes_every_image_and_rejects_truncated_response(self):
        items = self.generate()
        request = pipeline.visual_request(self.output, items[0])
        request["instruction"] = pipeline.CAPTION_INSTRUCTION
        payload = adapter.build_payload(request, "fixture-model")
        images = [c for c in payload["messages"][0]["content"] if c["type"] == "image_url"]
        self.assertEqual(len(images), len(items[0]["reference_images"]) + 2)
        self.assertTrue(all(c["image_url"]["url"].startswith("data:image/png;base64,") for c in images))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            adapter.parse_response({"choices": [{"finish_reason": "length"}]}, "fixture-model@revision")

    def test_token_positions_reject_ambiguous_phrase(self):
        class Tokenizer:
            model_max_length = 77

            def __call__(self, text, add_special_tokens=True):
                tokens = [{"a": 1, "crack": 2, "bottle": 3}[t] for t in text.split()]
                return {"input_ids": [98] + tokens + [99] if add_special_tokens else tokens}

        self.assertEqual(pipeline.resolve_tokens(Tokenizer(), "a crack bottle", "crack"), [2])
        with self.assertRaisesRegex(ValueError, "exactly one occurrence"):
            pipeline.resolve_tokens(Tokenizer(), "crack crack bottle", "crack")


if __name__ == "__main__":
    unittest.main()
