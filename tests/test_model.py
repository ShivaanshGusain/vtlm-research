"""Offline GX10 checks with a tiny randomly initialized LLaVA. No HF downloads."""
import unittest

import torch
from transformers import LlavaConfig, LlavaForConditionalGeneration

from pilot.model import Pilot, Ridge, assemble, check_logits, layers, split_cache


class TestPilot(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        cfg = LlavaConfig(
            text_config=dict(model_type="llama", num_hidden_layers=4, hidden_size=32,
                             num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                             intermediate_size=64, max_position_embeddings=128, pad_token_id=0),
            vision_config=dict(model_type="clip_vision_model", image_size=8, patch_size=4,
                               hidden_size=16, num_hidden_layers=3,
                               num_attention_heads=2, intermediate_size=32),
            image_token_index=63, image_seq_length=4, vision_feature_layer=-2,
            vision_feature_select_strategy="default", pad_token_id=0,
        )
        cfg._attn_implementation = "eager"
        cfg.text_config._attn_implementation = "eager"
        self.engine = Pilot(LlavaForConditionalGeneration(cfg).to("cuda"))
        self.ids = torch.tensor([[1, 4, 63, 63, 63, 63, 7, 11, 9]], device="cuda")
        self.pixels = torch.randn(1, 3, 8, 8, device="cuda")

    @torch.inference_mode()
    def test_replay_and_invariance(self):
        p, ids, pixels = self.engine, self.ids, self.pixels
        self.assertEqual(len(p.replay(ids, pixels, [8, 12])["steps"]), 3)
        start, end = p.bounds(ids)
        _, cache = p.native(ids, pixels, True)
        leading, visual = split_cache(layers(cache, 4), start, end)
        changed = ids.clone()
        changed[:, end:] = 14
        _, other = p.native(changed, pixels, True)
        for i in range(4):
            for x, y in zip(cache[i], other[i]):
                torch.testing.assert_close(x[:, :, :end], y[:, :, :end])
        partial = assemble(leading, visual, p.selected)
        self.assertEqual([k.size(2) for k, _ in partial], [6, 6, 2, 2])
        self.assertEqual(p.read(ids[:, end:], partial, end).shape, (64,))
        blind = p.static_run(ids, pixels, "blind")
        torch.testing.assert_close(blind, p.static_run(ids, pixels+1, "blind"))
        with self.assertRaises(RuntimeError):
            check_logits(blind, blind + 1, 1e-5)

    @torch.inference_mode()
    def test_sparse_route_matches_dense_mask(self):
        p, ids, pixels = self.engine, self.ids, self.pixels
        start, end = p.bounds(ids)
        prefix = p.prefix(ids[:, :start])
        h, z = p.features(pixels)
        full = assemble(prefix, p.static(h, z, start, p.all), p.all)
        # Independent dense control leaves visual K/V in memory but masks them
        # out of text attention at precisely the layers skipped by static8.
        hooks = []
        def block_visual(module, args, kwargs):
            mask = kwargs["attention_mask"].clone()
            mask[..., start:end] = torch.finfo(mask.dtype).min
            kwargs["attention_mask"] = mask
            return args, kwargs
        try:
            for i in p.all - p.selected:
                hooks.append(p.blocks[i].self_attn.register_forward_pre_hook(
                    block_visual, with_kwargs=True))
            expected = p.read(ids[:, end:], full, end)
        finally:
            for hook in hooks:
                hook.remove()
        actual = p.static_run(ids, pixels, "static8")
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    @torch.inference_mode()
    def test_all_arms_and_fit(self):
        p, ids, pixels = self.engine, self.ids, self.pixels
        stats = Ridge()
        for _ in range(8):
            stats.add(*p.training_rows(ids, torch.randn_like(pixels),
                                       torch.arange(4, device="cuda")))
        p.ridge, penalty = stats.solve(torch.float32)
        self.assertGreater(penalty, 0)
        for arm in ("static", "static8", "ridge", "ridge8"):
            self.assertTrue(p.static_run(ids, pixels, arm).isfinite().all())
        checks = dict(p.diagnostics(ids, pixels))
        self.assertEqual(set(checks), {"native8", "trueK", "trueV"})
        self.assertTrue(all(logits.isfinite().all() for logits in checks.values()))

    @torch.inference_mode()
    def test_streaming_ridge_agrees_with_explicit_fit(self):
        x = torch.randn(40, 5, device="cuda", dtype=torch.float64)
        y = torch.randn(2, 40, 7, device="cuda", dtype=torch.float64)
        r = Ridge()
        r.add(x[:11], y[:, :11])
        r.add(x[11:], y[:, 11:])
        fits, penalty = r.solve(torch.float64)
        xc = x - x.mean(0)
        eye = torch.eye(5, dtype=x.dtype, device=x.device)
        for layer, (w, b) in fits.items():
            target = y[layer-1]
            ref = torch.linalg.solve(xc.T @ xc + penalty*eye,
                                     xc.T @ (target-target.mean(0)))
            torch.testing.assert_close(w, ref)
            torch.testing.assert_close(b, target.mean(0)-x.mean(0) @ ref)

    @torch.inference_mode()
    def test_ridge_float32_with_large_offsets(self):
        # Large, nearly constant dimensions (as in CLIP features) must not corrupt FP32 moments.
        g = torch.Generator(device="cuda").manual_seed(1729)
        x = torch.randn(400, 6, device="cuda", dtype=torch.float64, generator=g)
        x[:, 0] += 3e3
        y = torch.randn(2, 400, 3, device="cuda", dtype=torch.float64, generator=g) + 5e2
        r = Ridge()
        for chunk in range(0, 400, 64):
            r.add(x[chunk:chunk+64].float(), y[:, chunk:chunk+64].float())
        fits, penalty = r.solve(torch.float64)
        xs = x.float().double()
        ys = y.float().double()
        xc = xs - xs.mean(0)
        eye = torch.eye(6, dtype=xs.dtype, device=xs.device)
        for layer, (w, b) in fits.items():
            target = ys[layer-1]
            ref = torch.linalg.solve(xc.T @ xc + penalty*eye, xc.T @ (target-target.mean(0)))
            torch.testing.assert_close(w, ref, atol=1e-4, rtol=1e-3)
            torch.testing.assert_close(b, target.mean(0)-xs.mean(0) @ ref, atol=1e-2, rtol=1e-4)
