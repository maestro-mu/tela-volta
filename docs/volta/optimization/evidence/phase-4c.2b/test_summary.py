"""Independent boundary tests for the split normalization and bitmap format."""
import unittest
import numpy as np
import oracle as o
from pack import D, T, routes


def merge(x, y):
    a, *_, lx = x
    b, *_, ly = y
    lse = np.logaddexp(lx, ly)
    base = np.where(np.isneginf(lse), 0., lse)
    return a*np.exp(lx-base)[:, None] + b*np.exp(ly-base)[:, None], lse


class SummaryTests(unittest.TestCase):
    def test_merge_empty_and_extreme(self):
        empty = o.normalize(np.empty((1, 0)), np.empty((0, 1)))
        for x, y in [(empty, empty), (empty, o.normalize(np.array([[0.]]), np.ones((1, 1))))]:
            for first, second in [(x, y), (y, x)]:
                val, lse = merge(first, second)
                np.testing.assert_equal(val, y[0])
                np.testing.assert_equal(lse, y[-1])
        for sign in (1, -1):
            logits = np.array([[sign*500., -sign*500.]])
            v = np.array([[1.], [3.]])
            val, lse = merge(o.normalize(logits[:, :1], v[:1]), o.normalize(logits[:, 1:], v[1:]))
            np.testing.assert_equal(val, o.normalize(logits, v)[0])
            np.testing.assert_equal(lse, [500.])

    def test_partial_group(self):
        rng = np.random.default_rng(12)
        for t in (15, 16, 17, 31, 32, 33, 63, 64, 65, 66, 484):
            a = rng.normal(size=D)
            k, v = rng.normal(size=(2, (t-1)*T+1, D))
            s = o.summarize(a, k, v)
            for mask in routes("anchor", np.empty((t, t)), len(k)).values():
                skip = o.complement(mask)[0]
                exact = o.masked(a[None], k, v, mask[0])
                logits = (s[0][skip] @ a / np.sqrt(D) + s[2][skip])[None]
                result, ls = merge(exact, o.normalize(logits, s[1][skip]))
                dense = o.dense(a[None], k, v)
                np.testing.assert_allclose(result, dense[0], rtol=0, atol=1e-12)
                np.testing.assert_allclose(ls, dense[3], rtol=0, atol=1e-12)

    def test_bad_partition(self):
        q = np.ones((1, D))
        for duplicate in (True, False):
            route = np.array([duplicate])
            with self.assertRaisesRegex(ValueError, "duplicate or missing"):
                o.spark(q, q, q, route, route, ())

    def test_near_zero(self):
        # Near-zero channels in a head whose peak still requires no scaling.
        q = np.full((65, D), 2**-26, np.float32)
        q[:, 0] = 2**-10
        for per_row in (True, False):
            x, shift, _ = o.operand(q, per_row)
            self.assertFalse(shift.any())
            self.assertTrue((x[:, 1:] == 0).all())
            self.assertTrue(o.operand(q/2, per_row)[1].all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
