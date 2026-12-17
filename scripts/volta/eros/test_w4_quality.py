"""CPU checks for the eight-projection experiment. No real checkpoints required."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from oracle import C, G, H, decode, fixture, real, rotate
import w4_quality as wq


class ScaleTests(unittest.TestCase):
    def test_calibration_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = {}
            for j, tag in enumerate(("cal_t", "cal_r")):
                (root / tag).mkdir()
                text = (tag + "\n") * 21
                (root / tag / "stats.txt").write_text(text)
                inputs[tag] = dict(request_fields_sha256=hashlib.sha256(text.encode()).hexdigest())
                np.full((64, G), j, dtype="<f4").tofile(root / tag / "036.f32")
            x, hashes = wq.calibration_rows(root, 36, G, inputs)
            self.assertNotEqual(hashes["cal_t"], hashes["cal_r"])
            np.testing.assert_array_equal(x[:, 0], np.repeat([0, 1], 64))
            (root / "cal_r" / "stats.txt").write_text("mug\n")
            with self.assertRaisesRegex(ValueError, "wrong calibration Request"):
                wq.calibration_rows(root, 36, G, inputs)

    def test_historical_grid(self):
        for n, count in ((5376, 70), (21504, 71), (28672, 71)):
            cols = wq.fixed_columns(n)
            self.assertEqual(len(cols), count)
            self.assertEqual(len(set(cols)), count)
            self.assertTrue({0, 255, 256, n-1}.issubset(cols))

    def test_nibbles_and_ties(self):
        values = torch.arange(-8, 8).repeat(16).view(1, 1, G)
        code = wq.pack(values).numpy()
        self.assertEqual(code[0, :8].tolist(), [0x98, 0xba, 0xdc, 0xfe, 0x10, 0x32, 0x54, 0x76])
        np.testing.assert_array_equal(decode(code, np.ones((1, 1))), values.flatten(1))
        raw = torch.zeros((2, 1, G), dtype=torch.float64)
        raw[1, 0, :8] = torch.tensor([7, -8, .5, 1.5, 2.5, -.5, -1.5, -2.5])
        z = torch.zeros((1, 4, G), dtype=raw.dtype)
        for name, code, scale, choice, clipped, _ in wq.search(raw, z):
            self.assertEqual(scale[0, 0].item(), 2.**-24)
            self.assertEqual(int(choice[0, 0]), 0)
            if name == "B":
                self.assertEqual(int(choice[1, 0]), 2)
                self.assertEqual(scale[1, 0].item(), float(np.float16(.95)))
                continue
            self.assertEqual(scale[1, 0].item(), 1.)
            self.assertEqual(int(choice[1, 0]), 0)
            self.assertFalse(clipped.any())
            np.testing.assert_array_equal(decode(code.numpy(), scale.numpy())[1, :8], [7, -8, 0, 2, 2, 0, -2, -2])

    def test_all_candidates_against_direct_output(self):
        rng = np.random.default_rng(70410)
        raw = rng.normal(size=(6, 2, G))
        raw[0, 0, 0], raw[0, 1, 0] = 100., -100.
        raw[1, :, 0] = [1e6, -1e6]
        x = rng.normal(size=(13, G*2))
        sm = rng.uniform(.25, 4, size=G*2)
        z = wq.activation_groups(*map(torch.from_numpy, (x, sm, H)))
        base = np.maximum(raw.max(2)/7, -raw.min(2)/8)
        objectives = dict(B=[], C=[])
        candidates = []
        for r in wq.RATIOS:
            s = np.clip(base*r, 2.**-24, 65504).astype(np.float16)
            u = np.rint(raw / s[..., None])
            decoded = np.clip(u, -8, 7) * s[..., None]
            candidates.append((s, decoded, ((u < -8) | (u > 7)).sum(2)))
            err = decoded - raw
            objectives["B"].append(np.square(err).sum(2))
            # Direct original-coordinate weights, one active input group at a time.
            score = np.empty_like(base)
            for g in range(2):
                delta = np.zeros_like(x[:len(raw)])
                sl = slice(g*G, (g+1)*G)
                delta[:, sl] = (err[:, g] @ H.T) / sm[sl]
                score[:, g] = np.square(x @ delta.T).sum(0)
            objectives["C"].append(score)
        winners = {}
        for name, q, s, choice, clipped, totals in wq.search(torch.from_numpy(raw), z):
            j = np.zeros_like(base, dtype=int) if name == "A" else np.argmin(objectives[name], 0)
            winners[name] = j
            np.testing.assert_array_equal(choice, j)
            idx = (j, *np.indices(base.shape))
            scales, decoded, counts = [np.stack(t)[idx] for t in zip(*candidates)]
            np.testing.assert_array_equal(s, scales)
            np.testing.assert_array_equal(decode(q.numpy(), s.numpy()), decoded.reshape(len(raw), -1))
            np.testing.assert_array_equal(clipped, counts)
            if totals:
                obj = np.array(objectives[name])
                np.testing.assert_allclose(totals, [obj[0].sum(), obj.min(0).sum()], rtol=1e-13)
                self.assertLessEqual(totals[1], totals[0])
        self.assertFalse(np.array_equal(winners["B"], winners["C"]))

    def test_original_coordinates(self):
        (x, q, s, sm, d, u, _), (_, w, scale, *_) = fixture(19, 27, G*2)
        items = dict(lora_up=u, lora_down=d, smooth_scale=sm)
        out, _ = wq.evaluate(x.astype(float), w, scale[:, None], items, {"A": (q, s)}, np.arange(len(q)))
        original = rotate(w * scale[:, None].astype(float), C.T)
        np.testing.assert_allclose(out["W8"], x @ original.T, atol=1e-13)
        restored = (rotate(decode(q, s), H.T) + real(u) @ real(d)) / real(sm)
        np.testing.assert_allclose(out["A"], x @ restored.T, atol=1e-13)

    def test_nonfinite_and_zero_denominator(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                list(wq.search(torch.full((1, 1, G), value)))
            with self.assertRaises(ValueError):
                wq.metrics(np.array([value]), np.ones(1))
        m = wq.metrics(np.ones(4), np.zeros(4))
        self.assertIsNone(m["rel_l2"])
        self.assertEqual(m["abs_l2"], 2)
        self.assertIsNone(wq.improvement(1, 0))
        self.assertIsNone(wq.improvement(None, 1))

    def test_decision(self):
        rows = [dict(index=i, scene=s, method="B", scope="fixed", nonfinite=0, improvement_pct=5.)
                for i in wq.INDICES for s in wq.SCENES]
        good = wq.judge(rows, "B", "fixed")
        self.assertEqual(good["status"], "pass")
        missing = wq.judge(rows[:-1], "B", "fixed")
        self.assertEqual(wq.decision(dict(B=good, C=missing)), "0B (B)")
        for value, answer in ((6, "0B (B)"), (6.01, "0B (C)")):
            self.assertEqual(wq.decision(dict(B=good, C=dict(good, median_pct=value))), answer)
        rows[0]["improvement_pct"] = -5.1
        bad = wq.judge(rows, "B", "fixed")
        self.assertEqual(wq.decision(dict(B=bad, C=missing)), "incomplete")
        self.assertEqual(wq.decision(dict(B=bad, C=bad)), "hold")


if __name__ == "__main__":
    unittest.main(verbosity=2)
