"""CPU checks for grouped signed INT4. No real weights, inputs or CUDA required."""
import math
import unittest

import numpy as np
import torch

from oracle import C, H, fixture, real, rotate
import w4_i16e_i32_quality as lab


def direct(values, g):
    # Exhaustive nearest-even enumeration and Python integer rounding.
    levels = [math.ldexp((i % 8) + (8 if i >= 8 else 0), max(i//8, 1)-10) for i in range(127)]
    base = max(max(values)/7, -min(values)/8)
    tried = set()
    best = None
    for j, ratio in enumerate((1., .975, .95, .925, .90, .85, .80)):
        scale = base * ratio
        if g is not None:
            u = float(np.float32(scale/g))
            sf = min(range(127), key=lambda i: (abs(levels[i]-u), i % 2))
            scale = levels[sf]*g
        else:
            sf = scale = float(np.float16(min(max(scale, 2**-24), 65504)))
        if sf in tried:
            continue
        tried.add(sf)
        rounded = [round(v/scale) if scale else 0 for v in values]
        q = [min(7, max(-8, z)) for z in rounded]
        sse = math.fsum((v-z*scale)**2 for v, z in zip(values, q))
        if best is None or sse < best[0]:
            data = bytes((a % 16) + 16*(b % 16) for a, b in zip(q[::2], q[1::2]))
            best = sse, sf, data, j, sum(a != b for a, b in zip(q, rounded))
    return (*best[1:], len(tried))


class Tests(unittest.TestCase):
    def test_scalar_and_counts(self):
        a = np.random.default_rng(4321).normal(size=(7, 512))
        a[0, 0], a[0, 16], a[-1, 256:] = 12., -16., 0.
        packed, g, stats = lab.quantize_new(torch.from_numpy(a), 3)
        self.assertEqual(g[0], np.float32(2./448))
        for m, width in lab.NEW.items():
            code, scale = packed[m]
            ratios, kinds = [0]*7, [0]*7
            clips = 0
            for j, values in enumerate(a.reshape(-1, width)):
                sf, digits, idx, over, n = direct(values.tolist(), float(g[0]) if m == "I16E" else None)
                self.assertEqual(digits, code.reshape(-1, width//2)[j].tobytes())
                self.assertEqual(sf, scale.flat[j])
                ratios[idx] += 1
                kinds[n-1] += 1
                clips += over
            self.assertEqual(stats[m]["ratio_counts"], ratios)
            self.assertEqual(stats[m]["clipped"], clips)
            if m == "I16E":
                self.assertEqual(stats[m]["distinct_counts"], kinds)
                self.assertTrue(sum(kinds[:6]) > 0)

    def test_signed_global_precision(self):
        for high, low, expected in [(7, -8, 1.), (7, -7.5, 1.), (1, -8, 1.), (1, 0, 1/7), (0, 0, 0.)]:
            a = torch.zeros(3, 256, dtype=torch.float64)
            a[0, 0], a[-1, 160] = high, low
            bmax, g = lab.int_global(a)
            self.assertEqual(bmax, expected)
            self.assertEqual(g[0], np.float32(expected/448 if expected else 1))
        self.assertNotEqual(np.float32((1/7)/448), np.float32(1/7)/np.float32(448))
        self.assertEqual(lab.int_global(a + 1e-20)[1][0], np.float32(1e-12))

    def test_rounding_duplicates_and_zero(self):
        a = torch.zeros(1, 6, 16, dtype=torch.float64)
        a[0, :, 0] = torch.tensor([-3584., -9.5, -(8.5+2**-25), -2**-7, 0., -1e-18], dtype=torch.float64)
        g = lab.int_global(a.flatten(1))[1]
        self.assertEqual(g[0], 1)
        code, s, pick, _, count, zeroed = lab.search_i16e(a, g)
        self.assertEqual(s.tolist(), [[126, 58, 56, 0, 0, 0]])
        self.assertEqual(pick[0, 1].item(), 0)  # equal errors at 1.25 and 1.125
        self.assertTrue((count[0, 3:] == 1).all())
        self.assertEqual(zeroed, 2)
        self.assertFalse(code[0, 24:].any())
        code, s, *_ = lab.search_i16e(a[:, :1] * 10, g)
        self.assertEqual((code[0, 0].item(), s.item()), (8, 126))

    def test_nibbles_group_boundaries(self):
        digits = list(range(8)) + list(range(-8, 0))
        data = np.tile(np.arange(0x10, 0x100, 0x22, dtype=np.int64).astype(np.uint8), 32)[None]
        for m, width in lab.NEW.items():
            if m == "I16E":
                s = np.arange(32, 64, dtype=np.uint8)[None]
                g = np.array([.25], np.float32)
                values = [math.ldexp(8+i%8, i//8-12) for i in range(32, 64)]
            else:
                s, g = np.arange(1, 17, dtype=np.float16)[None], None
                values = list(range(1, 17))
            expected = np.tile(digits, 32) * np.repeat(values, width)
            for decode in (lab.decode, lab.independent):
                np.testing.assert_array_equal(decode(m, data, s, g)[0], expected)

    def test_chunk_invariance(self):
        a = torch.randn(11, 512, generator=torch.Generator().manual_seed(512), dtype=torch.float64)
        a[-1, -1] = -400
        expected, g, stats = lab.quantize_new(a, 11)
        for size in (1, 3, 7):
            packed, scale, counts = lab.quantize_new(a, size)
            self.assertEqual(stats, counts)
            self.assertEqual(g.tobytes(), scale.tobytes())
            for m in lab.NEW:
                for x, y in zip(expected[m], packed[m]):
                    self.assertEqual(x.tobytes(), y.tobytes())

    def test_rejections(self):
        g = np.ones(1, np.float32)
        a = torch.ones(1, 2, 16, dtype=torch.float64)
        for bad in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                lab.int_global((a*bad).flatten(1))
            with self.assertRaises(ValueError):
                lab.search_i16e(a*bad, g)
            with self.assertRaises(ValueError):
                lab.search_i16e(a, np.array([bad], np.float32))
        for bad in (127, 128, 255):
            with self.assertRaises(ValueError):
                lab.decode("I16E", np.zeros((1, 8), np.uint8), np.array([[bad]], np.uint8), g)

    def test_rotation_and_column(self):
        f, w8 = fixture(128, 2321, 512)
        x, w, scales = w8[:3]
        sm, down, up = f[3:6]
        raw = rotate(rotate(w*scales[:, None].astype(float), C.T)*real(sm) - real(up) @ real(down), H)
        raw = torch.from_numpy(raw)
        packed, gn, _, _ = lab.nv.quantize(raw)
        extra, ge, _ = lab.quantize_new(raw)
        items = dict(smooth_scale=sm, lora_down=down, lora_up=up)
        fixed = np.array([0, 255, 256, 2048])
        y, _, checks = lab.evaluate(x.astype(float), w, scales[:, None], items, {**packed, **extra},
                                    {"I16E": ge, "N16": gn}, fixed, True)
        self.assertEqual(set(checks["column2320"]), {"W8", *lab.WIDTH})
        self.assertEqual(tuple(lab.nv.WIDTH), ("A", "B", "I16", "N16"))
        rows, steps, col = lab.output_rows(153, "synthetic", w.shape[1], fixed, y)
        self.assertEqual((len(rows), len(steps), len(col)), (36, 96, 96))
        self.assertTrue(all(r["peak_col"] != 2320 for r in rows if r["scope"] == "fixed"))
        for r in col:
            offset = (64 if r["scene"] == "mug" else 0) + 8*r["step"]
            x = slice(offset, offset+8)
            err = abs(y[r["method"]][x, 2320] - y["W8"][x, 2320])
            self.assertEqual(r["peak_row"], lab.nv.ROWS[r["scene"]][err.argmax()])
            self.assertAlmostEqual(r["rmse"], np.mean(err**2)**.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
