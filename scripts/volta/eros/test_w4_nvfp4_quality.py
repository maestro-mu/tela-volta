"""CPU-only checks for the Phase 0A retest, including scalar exhaustive rounding."""
import math
import unittest

import numpy as np
import torch

from oracle import fixture, real, rotate, C, H
import w4_nvfp4_quality as nv


def scalar_group(group, g):
    # Independent enumeration, neither bucketization nor tensor arithmetic.
    table = [math.ldexp((c % 8) + (8 if c >= 8 else 0), max(c//8, 1)-10) for c in range(127)]
    fp = [0., .5, 1., 1.5, 2., 3., 4., 6.]

    def closest(x, values):
        return min(range(len(values)), key=lambda j: (abs(values[j]-x), j % 2))

    b = np.float32(max(map(abs, group)))
    choices = [closest(float(b/(np.float32(d)*g)), table) for d in (6, 5, 4, 3.5)]
    scores = {}

    def attempt(code):
        if code in scores or not 0 <= code < 127:
            return
        eff = table[code] * float(g)
        digits, errors = [], []
        for val in group:
            idx = closest(abs(val)/eff, fp) if eff else 0
            digits.append(idx | (8 if eff and np.signbit(val) else 0))
            errors.append((abs(val) - fp[idx]*eff)**2)
        scores[code] = math.fsum(errors), [lo+hi*16 for lo, hi in zip(digits[::2], digits[1::2])]

    for c in choices:
        attempt(c)
    center = min(scores, key=lambda c: scores[c][0])
    attempt(center-1)
    attempt(center+1)
    best = min(scores, key=lambda c: scores[c][0])
    return best, scores[best][1], best-center


class EncodingTests(unittest.TestCase):
    def test_all_codes_and_packing(self):
        x = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float64)
        values = torch.cat([x, -x])[None]
        digits = nv.encode_fp4(values, torch.ones(1), x)
        self.assertEqual(digits.tolist(), [list(range(16))])
        code = nv.q.pack(digits).numpy()
        self.assertEqual(code.tolist(), [[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]])
        g = np.array([.25], np.float32)
        for method, scale, expected in [
            ("N16", np.array([[0x48]], np.uint8), values.numpy()),
            ("I16", np.array([[1]], np.float16), [list(range(8)) + list(range(-8, 0))]),
        ]:
            for decode in (nv.decode, nv.independent):
                np.testing.assert_array_equal(decode(method, code, scale, g), expected)

    def test_e4m3_and_boundaries(self):
        codes = np.arange(127, dtype=np.uint8)
        decoded = nv.local_values(codes)
        self.assertEqual(decoded[[0, 1, 8, 56, 126]].tolist(), [0., 2**-9, 2**-6, 1., 448.])
        expected = [math.ldexp(c%8 + 8*(c >= 8), max(c//8, 1)-10) for c in range(127)]
        np.testing.assert_array_equal(decoded, expected)
        for bad in (127, 128, 255):
            with self.assertRaises(ValueError):
                nv.local_values(np.array([bad], np.uint8))
        for values, dtype in ((nv.E4, torch.float32), (nv.E2, torch.float64)):
            levels = torch.tensor(values, dtype=dtype)
            mid = (levels[:-1] + levels[1:]) / 2
            left = torch.arange(len(mid))
            for x, expected in ((levels, torch.arange(len(levels))),
                                (torch.nextafter(mid, levels[:-1]), left),
                                (mid, left + left % 2),
                                (torch.nextafter(mid, levels[1:]), left+1),
                                (levels[-1:]*100, torch.tensor([len(mid)]))):
                self.assertTrue(torch.equal(nv.nearest(x, levels), expected))

    def test_zero_and_ties(self):
        self.assertEqual(nv.global_scale(0)[0], 1)
        self.assertEqual(nv.global_scale(1e-16)[0], np.float32(1e-12))
        self.assertEqual(nv.global_scale(2688)[0], 1)
        raw = torch.zeros((2, 2, 16), dtype=torch.float64)
        code, sf = nv.search_fp4(raw, nv.global_scale(0))
        self.assertTrue(not code.any() and not sf.any())
        # 6/1 and 6/1.5 are both exact. Keep the first candidate.
        raw[0, 1, 0] = 6
        raw[1, 0, 0] = -1e-10
        code, sf = nv.search_fp4(raw, np.array([1], np.float32))
        self.assertEqual((sf[0, 1].item(), code[0, 8].item()), (56, 7))
        self.assertEqual((sf[1, 0].item(), code[1, 0].item()), (0, 0))

    def test_direct_search(self):
        rng = np.random.default_rng(70425)
        a = rng.normal(size=(8, 32, 16))
        a[0, 0, 0], a[0, 1], a[0, 2] = -40., 0., 1e-8
        g = nv.global_scale(abs(a).max())
        code, sf = nv.search_fp4(torch.from_numpy(a), g)
        changes = set()
        for j, group in enumerate(a.reshape(-1, 16)):
            scale, packed, shift = scalar_group(group.tolist(), g[0])
            self.assertEqual(sf.flatten()[j].item(), scale)
            self.assertEqual(code.reshape(-1, 8)[j].tolist(), packed)
            changes.add(shift)
        self.assertTrue({-1, 1} <= changes)

    def test_chunk_and_outlier(self):
        a = torch.randn(9, 512, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
        a[0] = 0
        a[-1, -1] = 137.
        expected, g, peak, counts = nv.quantize(a, 9)
        self.assertEqual(peak, 137.)
        self.assertEqual(g[0], np.float32(137.) / np.float32(2688))
        for chunk in (1, 4):
            other, scale, _, bins = nv.quantize(a, chunk)
            self.assertEqual(g.tobytes(), scale.tobytes())
            self.assertEqual(bins, counts)
            for m in nv.WIDTH:
                for x, y in zip(expected[m], other[m]):
                    self.assertEqual(x.tobytes(), y.tobytes())

    def test_independent_rotation(self):
        f, w8 = fixture(17, 31, 512)
        x, w, s = w8[:3]
        sm, d, u = f[3:6]
        w0 = rotate(w * s[:, None].astype(float), C.T)
        raw = rotate(w0 * real(sm) - real(u) @ real(d), H)
        packed, g, _, _ = nv.quantize(torch.from_numpy(raw), 7)
        items = dict(smooth_scale=sm, lora_up=u, lora_down=d)
        y, errors, checks = nv.evaluate(x.astype(float), w, s[:, None], items, packed, g, np.arange(len(w)))
        self.assertEqual(set(y), {"W8", *nv.WIDTH})
        self.assertTrue(all(c["max_abs"] < 1e-10 for c in checks.values()))
        self.assertTrue(all(e["residual"]["rmse"] > 0 for e in errors.values()))

    def test_rejection_and_missing_values(self):
        a = torch.ones(1, 1, 16, dtype=torch.float64)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                nv.search_fp4(a * bad, nv.global_scale(0))
            with self.assertRaises(ValueError):
                nv.search_fp4(a, np.array([bad], np.float32))
            with self.assertRaises(ValueError):
                nv.global_scale(bad)
        self.assertIsNone(nv.q.metrics(np.ones(1), np.zeros(1))["rel_l2"])
        for v, ref in ((None, 1), (1, 0), (1, None)):
            self.assertIsNone(nv.q.improvement(v, ref))

    def test_peak_mapping(self):
        y = np.zeros((128, 3))
        y[64+8*4+2, 1] = 3.
        stats = nv.output_stats(y, np.zeros_like(y), "both", [1, 42, 71])
        self.assertEqual([stats["peak_" + k] for k in ("scene", "step", "row", "col")], ["mug", 4, 209, 42])


if __name__ == "__main__":
    unittest.main(verbosity=2)
