"""CPU checks, independent of the checkpoint and the CUDA runtime."""
import unittest

import numpy as np
import torch
from oracle import G, decode
import w4_quality as q
from w4_screen import decide
from w4_all import ensure_bytes


class ExtendedTests(unittest.TestCase):
    def test_unchanged_bytes(self):
        source = np.array([0., 1., -2.], dtype="<f4")
        copy = source.copy()
        ensure_bytes(copy, source, "refiner")
        copy[0] = -0.
        with self.assertRaisesRegex(ValueError, "refiner"):
            ensure_bytes(copy, source, "refiner")
        with self.assertRaisesRegex(ValueError, "header"):
            ensure_bytes(b"header ", b"header", "header")

    def test_grid_and_ties(self):
        raw = np.random.default_rng(702026).normal(size=(96, 3, G))
        raw[0] = 0
        raw[1, :, 0] = [-100., 100., 4.]
        base = np.maximum(raw.max(-1)/7, -raw.min(-1)/8)
        candidates = []
        for ratio in (1., .975, .95, .925, .9, .85, .8, .775, .75, .7):
            s = np.clip(base*ratio, 2.**-24, 65504).astype("<f2")
            rebuilt = np.rint(raw/s[..., None]).clip(-8, 7)*s[..., None]
            candidates.append((np.square(raw-rebuilt).sum(-1), s, rebuilt))
        t = torch.from_numpy(raw)
        self.assertEqual([m[0] for m in q.search(t)], ["A", "B"])
        for method, code, scales, indices, _, _ in q.search(t, extended=True):
            n = {"A": 1, "B": 7, "X": 10}[method]
            scores, s, result = map(np.stack, zip(*candidates[:n]))
            ix = scores.argmin(0)
            np.testing.assert_array_equal(indices, ix)
            np.testing.assert_array_equal(indices[0], 0)
            if n == 10:
                self.assertTrue({7, 8, 9} <= set(ix.ravel()))
            pos = (ix, *np.indices(ix.shape))
            np.testing.assert_array_equal(scales, s[pos])
            np.testing.assert_array_equal(decode(code.numpy(), scales.numpy()), result[pos].reshape(len(raw), -1))

    def test_all_gates(self):
        rows = [dict(index=i, scene=s, method=m, scope=r, nonfinite=0, max_abs=1.,
                     improvement_pct=g, rel_l2=1-g/100)
                for i in q.INDICES for s in q.SCENES for r in ("all", "fixed")
                for m, g in (("B", 10.), ("X", 11.))]
        self.assertEqual(decide(rows)["choice"], "X")
        for key, val in (("max_abs", 1.0001), ("rel_l2", .92)):
            copy = [r.copy() for r in rows]
            copy[1][key] = val  # X on boat, block 38
            self.assertEqual(decide(copy)["choice"], "B")
        for r in rows:
            if r["method"] == "X":
                r["improvement_pct"] = 10.99
        self.assertEqual(decide(rows)["choice"], "B")


if __name__ == "__main__":
    unittest.main(verbosity=2)
