"""Run: python -m unittest -v test_calibration (no model downloads)."""
import importlib.util
import unittest

from calibration import anchor_count, bounded_prefix, calibration_samples, capture_mib


class CalibrationTests(unittest.TestCase):
    def test_exact_cap_and_long_line(self):
        corpus = ["one two three four five six", "a b c d", "last"]
        self.assertEqual(bounded_prefix(corpus, 5, 3), ["one two three", "a b"])
        self.assertEqual(anchor_count(bounded_prefix(corpus, 5, 3)), 5)
        self.assertEqual(bounded_prefix(corpus, 0, 3), [])

    def test_large_corpus_stays_bounded(self):
        lines = [" ".join(f"line{i}word{j}" for j in range(25)) for i in range(20000)]
        fit, held, grid, counts = calibration_samples(lines, 20000, 16384, 4096, 512, 96)
        self.assertEqual(counts["available_fit_anchors"], 375000)
        self.assertEqual(counts["available_held_anchors"], 125000)
        self.assertEqual((anchor_count(fit), anchor_count(held), anchor_count(grid)),
                         (16384, 4096, 512))
        self.assertTrue(set(" ".join(fit).split()).isdisjoint(" ".join(held).split()))
        self.assertTrue(set(" ".join(grid).split()).issubset(" ".join(held).split()))
        self.assertEqual(capture_mib(16384 + 4096, 2, 2048), 320)
        self.assertEqual(capture_mib(512, 24, 2048), 96)

    def test_small_corpus_preserves_split_and_sample(self):
        lines = [f"word{i} first second third" for i in range(8)]
        fit, held, grid, counts = calibration_samples(lines, 20000, 16384, 4096, 512, 96)
        self.assertEqual(fit, lines[:6])
        self.assertEqual(held, lines[6:])
        self.assertEqual(grid, held)
        self.assertEqual(counts["anchors"], 24)
        self.assertEqual(counts["held_anchors"], 8)

    def test_disable_grid_and_limit_candidates(self):
        lines = [f"row{i} first second third" for i in range(8)]
        fit, held, grid, counts = calibration_samples(lines, 4, 100, 100, 0, 96)
        self.assertEqual(fit, lines[:3])
        self.assertEqual(held, lines[3:4])
        self.assertEqual(grid, [])
        self.assertEqual(counts["grid_anchors"], 0)

    def test_invalid_budget(self):
        lines = ["one two three", "four five six"]
        for fit, held, grid, words in [(1, 4, 2, 10), (4, 1, 2, 10),
                                        (4, 4, 1, 10), (4, 4, 2, 0)]:
            with self.subTest(fit=fit, held=held, grid=grid, words=words):
                with self.assertRaises(ValueError):
                    calibration_samples(lines, 2, fit, held, grid, words)


HAS_MODELS = (importlib.util.find_spec("torch") is not None
              and importlib.util.find_spec("transformers") is not None)


@unittest.skipUnless(HAS_MODELS, "torch/transformers not installed")
class ModelCaptureTests(unittest.TestCase):
    def test_capture_matches_old_full_lm_path(self):
        import torch
        from crossmodel import Net
        texts = ["first sentence", "another longer sentence", "last word"]
        for name in ("a", "b"):
            with self.subTest(model=name):
                net = Net(name, "cpu", tiny=True)
                blocks = [0, net.n // 2, net.n - 1]
                store, hooks = {}, []
                ids, _, _ = net.ids(texts)
                try:
                    for b in blocks:
                        hooks.append(net.layers[b].register_forward_hook(net._cap_hook(store, b)))
                    with torch.inference_mode():
                        net.net(ids, use_cache=False)
                        expected = {b: torch.cat([store[b][r, net.word_positions(text)].float().cpu()
                                                  for r, text in enumerate(texts)])
                                    for b in blocks}
                finally:
                    for hook in hooks:
                        hook.remove()
                actual = net.word_states(texts, blocks, batch=2)
                for b in blocks:
                    self.assertEqual(actual[b].shape, (anchor_count(texts), net.h))
                    torch.testing.assert_close(actual[b], expected[b], atol=2e-5, rtol=2e-5)
                self.assertTrue(all(not layer._forward_hooks for layer in net.layers))
                net.free()

    def test_small_sample_cka_is_equivalent(self):
        import torch
        from crossmodel import cka
        rng = torch.Generator().manual_seed(7)
        X = torch.randn(11, 64, generator=rng)
        Y = torch.randn(11, 96, generator=rng)
        X, Y = X - X.mean(0), Y - Y.mean(0)
        expected = float((X.T @ Y).pow(2).sum() /
                         ((X.T @ X).norm() * (Y.T @ Y).norm() + 1e-12))
        self.assertAlmostEqual(cka(X, Y), expected, places=5)

    def test_wrong_operation_default(self):
        from crossmodel import parse
        self.assertEqual(parse(["--op", "capital"]).wrong_op, "past")
        self.assertEqual(parse(["--op", "past"]).wrong_op, "capital")
        with self.assertRaises(SystemExit):
            parse(["--op", "past", "--wrong-op", "past"])


if __name__ == "__main__":
    unittest.main()
