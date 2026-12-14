import math
import unittest
import numpy as np

from fixtures import CASES, D, T, source
import oracle as o


class ReferenceTests(unittest.TestCase):
    def test_hand_and_visibility(self):
        q, k, v = source("hand", 0, 3)
        out, mx, z, lse = o.dense(q, k, v)
        self.assertTrue((out[:, 0] == 3).all() and (out[:, 1:] == 0).all())
        self.assertTrue((mx == 0).all() and (z == 3).all())
        np.testing.assert_allclose(lse, math.log(3))
        visible = np.array([True, False, True])
        self.assertEqual(o.dense(q, k, v, visible)[0][0, 0], 3.5)
        out, mx, z, lse = o.masked(q, k, v, np.array([False]))
        self.assertTrue((out == 0).all() and (z == 0).all())
        self.assertTrue(np.isneginf(mx).all() and np.isneginf(lse).all())

    def test_layout(self):
        tags, eng, order, s = o.layout(CASES["full"][1])
        np.testing.assert_array_equal(eng, np.r_[0:180, 30890:30950, 180:30890])
        np.testing.assert_array_equal(order, np.r_[710:30950, 0:710])
        self.assertEqual((s, s % T, (-len(tags)) % T), (30240, 32, 26))
        labels = "text cond cond_audio sheet guide ref_audio audio video".split()
        tags, eng, order, s = o.layout([(t, 1) for t in labels])
        self.assertEqual(eng.tolist(), [0, 3, 4, 6, 5, 7, 1, 2])
        self.assertEqual(order.tolist(), [4, 7, 0, 1, 2, 3, 5, 6])
        self.assertEqual(s, 2)

    def test_hilbert(self):
        self.assertEqual(o.hilbert((2, 2, 2)).tolist(), [0, 1, 3, 2, 6, 7, 5, 4])
        xyz = np.indices((8, 8, 8)).reshape(3, -1)[:, o.hilbert((8, 8, 8))]
        self.assertTrue((np.abs(np.diff(xyz)).sum(0) == 1).all())
        np.testing.assert_array_equal(o.samples((8, 8, 8)), o.hilbert((8, 8, 8))[32::64])
        self.assertEqual(len(np.unique(o.samples((1, 1, 30240)))), 472)

    def test_partition(self):
        # 17 leaves stress the uneven 16-way split. All ties use original ID.
        n = 17 * T + 5
        np.testing.assert_array_equal(o.partition(np.zeros((n, D))), np.r_[5:n, :5])
        p = np.zeros((129, D))
        p[101, 0] = 3
        self.assertEqual(o.partition(p)[-1], 101)
        p = np.zeros((128, D))
        p[:64, 0], p[64:, 0] = 1, -1
        p[[0, 64]] = p[[64, 0]]
        np.testing.assert_array_equal(o.partition(p), np.r_[1:65, 0, 65:128])
        q, k, _ = source("forced", 1, n)
        perm, _ = o.reblock(q, k)
        np.testing.assert_array_equal(perm, o.reblock(q, k)[0])
        self.assertFalse(np.array_equal(perm, o.reblock(q, -k[::-1])[0]))

    def test_route_and_bitmap(self):
        z = np.zeros((37, 37))
        z[0, [2, 33, 34]] = [3, 4, 2]
        mask = o.select(z, 35, 2)
        self.assertEqual(np.flatnonzero(mask[0]).tolist(), [2, 33, 35, 36])
        self.assertEqual(np.flatnonzero(mask[1]).tolist(), [0, 1, 35, 36])
        self.assertTrue(mask[35:].all())
        self.assertEqual(np.flatnonzero(o.complement(mask)[1]).tolist(), list(range(2, 35)))
        self.assertEqual(o.complement_words(mask)[1].tolist(), [0xfffffffc, 7])
        with self.assertRaises(ValueError):
            o.select(z, 35, 36)
        q, k, _ = source("forced", 2, 140)
        anchor, scores = o.routing(q, k, 100)
        expected = (q[:64].sum(0, dtype=float) + 36 * q[64:128].mean(0, dtype=float)) / 100
        np.testing.assert_allclose(anchor, expected)
        self.assertAlmostEqual(scores[1, 2], expected_score(q[64:128], k[128:]))

    def test_summary(self):
        q, k, v = source("forced", 0, 129).astype(float)
        a = q[0]
        summary = o.summarize(a, k, v)
        sk, sv, bias, mass = summary
        np.testing.assert_allclose(sk[-1], k[-1])
        np.testing.assert_allclose(sv[-1], v[-1])
        self.assertAlmostEqual(bias[-1], 0)
        for i in range(3):
            sl = slice(i*T, i*T+T)
            self.assertAlmostEqual(mass[i], np.logaddexp.reduce(k[sl] @ a / math.sqrt(D)))
            np.testing.assert_allclose(sk[i], o.dense(q[:1], k[sl], k[sl])[0][0], atol=1e-13)
            np.testing.assert_allclose(sv[i], o.dense(q[:1], k[sl], v[sl])[0][0], atol=1e-13)
        tiles = np.array([False, True, False])
        exact = o.dense(q, k, v)
        approx = o.spark(q, k, v, tiles, ~tiles, summary)
        for i in (0, 3):
            np.testing.assert_allclose(exact[i][0], approx[i][0], atol=1e-13)
            self.assertGreater(np.max(np.abs(exact[i][1:] - approx[i][1:])), .001)
        with self.assertRaises(ValueError):
            o.spark(q, k, v, tiles, tiles, summary)
        # Every constant tile is exact even away from the anchor.
        for x in (k, v):
            x[:64], x[64:128] = x[0].copy(), x[64].copy()
        summary = o.summarize(a, k, v)
        for i in (0, 3):
            np.testing.assert_allclose(o.spark(q, k, v, tiles, ~tiles, summary)[i],
                                       o.dense(q, k, v)[i], atol=1e-12)

    def test_operand_edges(self):
        x = np.array([[0, 0], [32, 1+2**-11], [2**-10, 0], [2**-20, 0], [2**20, 1]], np.float32)
        half, exp, restored = o.operand(x, True)
        self.assertEqual(exp.ravel().tolist(), [0, 0, 0, -24, 16])
        self.assertEqual(half[1, 1], 1)
        np.testing.assert_array_equal(restored[:, 0], x[:, 0])
        _, exp, restored = o.operand(x, False)
        self.assertEqual(exp.item(), 16)
        self.assertEqual(restored[3, 0], 0)  # V head range loses a small entry.
        for bad in (np.inf, -np.inf, np.nan, np.finfo(np.float32).max):
            with self.assertRaises(ValueError):
                o.operand(np.full((1, D), bad, np.float32), False)

    def test_scaled_dot_and_value_restoration(self):
        q, k, v = np.zeros((3, 2, D), np.float32)
        q[0, 0], q[1, 1] = 2**18, 2**-18
        k[0, 0], k[1, 1] = 2**-16, 2**20
        v[:, 0] = [2**19, -(2**18)]
        x, eq, _ = o.operand(q, True)
        y, ek, _ = o.operand(k, True)
        z, ev, _ = o.operand(v, False)
        logits = np.ldexp(x.astype('f') @ y.astype('f').T, eq + ek.T) / np.float32(math.sqrt(D))
        out, _, _, lse = o.normalize(logits, z.astype('f'))
        expected = o.dense(q, k, v)
        np.testing.assert_allclose(np.ldexp(out, ev), expected[0], rtol=1e-6)
        np.testing.assert_allclose(lse, expected[3], atol=1e-6)


def expected_score(q, k):
    return q.mean(0, dtype=float) @ k.mean(0, dtype=float) / math.sqrt(D)


if __name__ == "__main__":
    unittest.main(verbosity=2)
