"""CPU tensor regressions for prompt updates; no weights, downloads or inference.

Run in the pinned AnomalyAny environment on CIR, with src and tests on PYTHONPATH.
"""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clip_pipeline_attend_and_excite import RelationalAttendAndExcitePipeline


class PromptDirectionTests(unittest.TestCase):
    def setUp(self):
        # The tested methods require no tokenizer, pretrained weights or GPU.
        self.pipeline = object.__new__(RelationalAttendAndExcitePipeline)

    def embeddings(self, batch=2):
        generator = torch.Generator().manual_seed(37)
        normal = torch.zeros(batch, 77, 8, dtype=torch.float64)
        prompt = torch.randn(batch, 77, 8, generator=generator, dtype=torch.float64)
        detailed = torch.randn(batch, 77, 8, generator=generator, dtype=torch.float64)
        return prompt, detailed, normal

    def test_mean_direction_reduces_tokens_and_keeps_batch_rows_separate(self):
        normal = torch.zeros(2, 3, 2, dtype=torch.float64)
        prompt = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]],
                               [[9., 0.], [0., 3.], [0., 6.]]], dtype=torch.float64)
        direction = self.pipeline._compute_dist(normal, prompt)
        self.assertEqual(tuple(direction.shape), (2, 2))
        torch.testing.assert_close(direction, torch.tensor([[3., 4.], [3., 3.]], dtype=torch.float64))
        changed = prompt.clone()
        changed[0] += 100
        torch.testing.assert_close(self.pipeline._compute_dist(normal, changed)[1], direction[1])

    def test_one_two_three_and_full_token_directions_match_full_prompt_shape(self):
        prompt, detailed, normal = self.embeddings()
        target = self.pipeline._compute_dist(normal, detailed)
        for count in (1, 2, 3, 77):
            with self.subTest(tokens=count):
                selected = prompt[:, :count, :].clone().requires_grad_(True)
                direction = self.pipeline._compute_dist(normal[:, :count, :], selected)
                self.assertEqual(tuple(direction.shape), (2, 8))
                self.assertEqual(direction.shape, target.shape)
                loss = 1 - F.cosine_similarity(direction, target, dim=-1).mean()
                gradient, = torch.autograd.grad(loss, selected)
                self.assertEqual(gradient.shape, selected.shape)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0)

    def test_prompt_update_improves_alignment_and_preserves_unselected_tokens(self):
        for count in (1, 2, 3):
            for batch in (1, 2):
                with self.subTest(tokens=count, batch=batch):
                    prompt, detailed, normal = self.embeddings(batch)
                    indices = list(range(2, 2 + count))
                    target = self.pipeline._compute_dist(normal, detailed)
                    before = F.cosine_similarity(
                        self.pipeline._compute_dist(normal[:, indices, :], prompt[:, indices, :]),
                        target, dim=-1).mean()
                    # The real pipeline invokes this method inside @torch.no_grad.
                    with torch.no_grad():
                        updated = self.pipeline._prompt_update(
                            prompt.clone().requires_grad_(True), detailed, normal, indices)
                    after = F.cosine_similarity(
                        self.pipeline._compute_dist(normal[:, indices, :], updated[:, indices, :]),
                        target, dim=-1).mean()
                    self.assertTrue(torch.isfinite(updated).all())
                    self.assertGreater(after.item(), before.item())
                    untouched = [index for index in range(77) if index not in indices]
                    torch.testing.assert_close(updated[:, untouched, :], prompt[:, untouched, :], rtol=0, atol=0)

    def test_identical_unconditional_cfg_row_is_not_mixed_with_conditional_row(self):
        prompt, detailed, normal = self.embeddings()
        prompt[0].zero_()
        detailed[0].zero_()
        with torch.no_grad():
            updated = self.pipeline._prompt_update(prompt.clone(), detailed, normal, [2, 3])
        torch.testing.assert_close(updated[0], prompt[0], rtol=0, atol=0)
        self.assertGreater((updated[1, 2:4] - prompt[1, 2:4]).abs().sum().item(), 0)

    def test_invalid_embedding_shapes_types_and_nonfinite_values_fail(self):
        reference = torch.zeros(2, 77, 8)
        invalid = [torch.zeros(77, 8), torch.zeros(3, 77, 8), torch.zeros(2, 77, 9),
                   torch.zeros(2, 0, 8), torch.zeros(2, 77, 8, dtype=torch.int64),
                   reference.double(), torch.full_like(reference, float('nan')),
                   torch.full_like(reference, float('inf'))]
        for index, value in enumerate(invalid):
            with self.subTest(case=index):
                with self.assertRaises(RuntimeError):
                    self.pipeline._compute_dist(reference, value)

    def test_half_precision_zero_cfg_direction_remains_finite(self):
        prompt, detailed, normal = [value.half() for value in self.embeddings()]
        prompt[0].zero_()
        detailed[0].zero_()
        direction = self.pipeline._compute_dist(normal, prompt)
        self.assertEqual(direction.dtype, torch.float32)
        with torch.no_grad():
            updated = self.pipeline._prompt_update(prompt.clone(), detailed, normal, [2, 3])
        self.assertTrue(torch.isfinite(updated).all())
        torch.testing.assert_close(updated[0], prompt[0], rtol=0, atol=0)

    def test_invalid_token_selection_and_full_prompt_shapes_fail_before_updates(self):
        prompt, detailed, normal = self.embeddings()
        for indices in ([], [-1], [77], [2, 2], [True], [2.0], None):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    self.pipeline._prompt_update(prompt.clone(), detailed, normal, indices)
        with self.assertRaises(RuntimeError):
            self.pipeline._prompt_update(prompt, detailed[:, :76], normal, [2])
        for step in (-1., float('nan'), float('inf')):
            with self.subTest(step=step), self.assertRaises(ValueError):
                self.pipeline._prompt_update(prompt.clone(), detailed, normal, [2], curr_step_size=step)


if __name__ == '__main__':
    unittest.main()
