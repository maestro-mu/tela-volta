"""Independent attention mathematics. All rows represent one head, after RoPE."""
from functools import lru_cache
import math
import numpy as np

T = 64


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layout(segments):
    """Logical -> engine and sparse-first -> logical. Stable within a group."""
    groups = "text audio video cond cond_audio guide sheet ref_audio".split()
    tags = np.repeat([s for s, _ in segments], [n for _, n in segments])
    eng = np.argsort([groups.index(t) for t in tags], kind="stable").argsort()
    sparse = np.isin(tags, ["video", "guide"])
    order = np.argsort(~sparse, kind="stable")
    return tags, eng, order, int(sparse.sum())


@lru_cache(None)
def hilbert(grid):
    """Vectorized Skilling axes -> transpose, then lexicographic bit order."""
    require(len(grid) == 3 and min(grid) > 0, "bad Hilbert grid")
    xyz = np.indices(grid).reshape(3, -1)
    bits = max(1, (max(grid) - 1).bit_length())
    for bit in range(bits - 1, 0, -1):
        mask = (1 << bit) - 1
        for axis in xyz:
            high = (axis >> bit) & 1
            swap = (xyz[0] ^ axis) & mask & (high - 1)
            xyz[0] ^= swap ^ (mask * high)
            axis ^= swap
    xyz = np.bitwise_xor.accumulate(xyz)
    correction = np.zeros_like(xyz[0])
    for bit in range(1, bits):
        correction ^= ((xyz[2] >> bit) & 1) * ((1 << bit) - 1)
    xyz ^= correction
    keys = [(axis >> bit) & 1 for bit in range(bits) for axis in xyz[::-1]]
    return np.lexsort(keys)


def samples(grid):
    order = hilbert(grid)
    count = len(order) // T
    return order[(2 * np.arange(count) + 1) * len(order) // (2 * count)] if count else order[:0]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def partition(projected):
    """Reserve the largest norms for the tail. Each node has up to 16 children."""
    n = len(projected)
    ids = np.arange(n)
    norms = np.linalg.norm(projected, axis=1)
    tail = np.sort(np.argsort(-norms, kind="stable")[:n % T])
    active = np.delete(ids, tail)
    u = unit(projected)

    def node(rows):
        leaves = len(rows) // T
        if leaves < 2:
            return rows
        bounds = np.arange(33) * len(rows) // 32
        centers = projected[rows[(bounds[1:] + bounds[:-1]) // 2]]
        landmarks = unit(centers)
        dist = 1 - landmarks @ landmarks.T
        pairs = np.triu(np.ones((32, 32), bool), 1)

        def split(group, weights, levels):
            if not levels:
                return node(group)
            # Refine the farthest pair using weighted landmarks, twice.
            live = weights > 0
            valid = pairs & live[:, None] & live
            a, b = np.unravel_index(np.argmax(np.where(valid, dist, -np.inf)), dist.shape)
            if not valid.any():
                a = b = np.argmax(live)
            left, right = centers[a], centers[b]
            capacity = (len(group) // T + 1) // 2 * T
            for _ in range(2):
                rank = np.argsort(landmarks @ (unit(right) - unit(left)), kind="stable")
                prefix = weights[rank].cumsum() - weights[rank]
                take = np.empty_like(weights)
                take[rank] = np.clip(capacity - prefix, 0, weights[rank])
                left = take @ centers / capacity
                right = (weights - take) @ centers / (len(group) - capacity)
            score = u[group] @ (unit(right) - unit(left))
            cut = np.lexsort((group, score))[:capacity]
            side = np.zeros(len(group), bool)
            side[cut] = True
            require(take.sum() == capacity == side.sum(), "partition capacity")
            return np.r_[split(group[side], take, levels - 1),
                         split(group[~side], weights - take, levels - 1)]

        return split(rows, np.diff(bounds), min(4, leaves.bit_length() - 1))

    return np.r_[node(active), tail]


def reblock(q, k):
    slots = samples((1, 1, len(q)))
    if not len(slots):
        return np.arange(len(q)), 0.
    sample = q[slots].astype(float)
    sample -= sample.mean(0)
    gram = sample.T @ sample / len(sample)
    gram.flat[::len(gram) + 1] += max(1e-6, 1e-3 * gram.trace() / len(gram))
    factor = np.linalg.cholesky(gram)
    projected = k.astype(float) @ factor
    residual = np.max(np.abs(gram - factor @ factor.T))
    require(residual < 1e-11, "Cholesky reconstruction")
    perm = partition(projected)
    require(np.array_equal(np.sort(perm), np.arange(len(k))), "not a permutation")
    return perm, float(residual)


def means(x):
    starts = np.arange(0, len(x), T)
    return np.add.reduceat(x, starts) / np.minimum(len(x) - starts, T)[:, None]


def routing(q, k, sparse):
    centroids, pool = means(q.astype(float)), means(k.astype(float))
    lengths = np.clip(sparse - T * np.arange(len(centroids)), 0, T)
    # The final mixed centroid is weighted by the number of sparse rows in it.
    anchor = lengths @ centroids / sparse if sparse else np.zeros(q.shape[1])
    return anchor, centroids @ pool.T / math.sqrt(q.shape[1])


def select(scores, first_sink, keep):
    """Stable high score selection. Verify independently by threshold and tie rank."""
    n = len(scores)
    require(0 <= keep <= first_sink <= n and np.isfinite(scores).all(), "invalid route")
    block = scores[:first_sink, :first_sink]
    order = np.argsort(-block, axis=1, kind="stable")[:, :keep]
    exact = np.ones((n, n), bool)
    sub = exact[:first_sink, :first_sink]
    sub[:] = False
    np.put_along_axis(sub, order, True, axis=1)
    if keep:
        cutoff = np.partition(block, first_sink - keep, axis=1)[:, first_sink - keep, None]
        gt, tie = block > cutoff, block == cutoff
        check = gt | (tie & (tie.cumsum(1) <= keep - gt.sum(1, keepdims=True)))
        require(np.array_equal(sub, check), "score or tie mismatch")
    require((sub.sum(1) == keep).all() and exact[first_sink:].all()
            and exact[:, first_sink:].all(), "missing tile or sink")
    return exact


def complement(mask):
    words = complement_words(mask)
    skipped = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little").astype(bool)
    require(not skipped[:, mask.shape[1]:].any(), "bitmap padding")
    skipped = skipped[:, :mask.shape[1]]
    require((mask ^ skipped).all(), "overlap or hole")
    return skipped


def complement_words(mask):
    bits = np.pad(~mask, ((0, 0), (0, -mask.shape[1] % 32)))
    return np.packbits(bits, axis=1, bitorder="little").view("<u4")


def normalize(logits, values):
    """Return O, m, sum(exp(z-m)), natural LSE. Empty rows have a sentinel."""
    if logits.shape[1] == 0:
        return (np.zeros((len(logits), values.shape[1])), np.full(len(logits), -np.inf),
                np.zeros(len(logits)), np.full(len(logits), -np.inf))
    m = logits.max(1)
    w = np.exp(logits - m[:, None])
    denom = w.sum(1)
    return w @ values / denom[:, None], m, denom, m + np.log(denom)


def dense(q, k, v, visible=None):
    """A. Original coordinates. A shared visibility predicate per query group."""
    if visible is not None:
        k, v = k[visible], v[visible]
    q, k, v = (x.astype(float, copy=False) for x in (q, k, v))
    return normalize(q @ k.T / math.sqrt(q.shape[1]), v)


def masked(q, k, v, tiles):
    """B. Enumerate only the selected valid keys."""
    return dense(q, k, v, tiles[np.arange(len(k)) // T])


def summarize(anchor, k, v):
    """Weighted K/V, natural correction, true log mass. No padding input."""
    k, v = k.astype(float, copy=False), v.astype(float, copy=False)
    starts = np.arange(0, len(k), T)
    block = np.arange(len(k)) // T
    z = k @ anchor / math.sqrt(len(anchor))
    peak = np.maximum.reduceat(z, starts)
    w = np.exp(z - peak[block])
    total = np.add.reduceat(w, starts)
    p = (w / total[block])[:, None]
    sk = np.add.reduceat(p * k, starts)
    sv = np.add.reduceat(p * v, starts)
    mass = peak + np.log(total)
    bias = mass - sk @ anchor / math.sqrt(len(anchor))
    return sk, sv, bias, mass


def spark(q, k, v, tiles, skipped, summary):
    """C. One softmax over original rows and the complementary representatives."""
    require((tiles ^ skipped).all(), "duplicate or missing contribution")
    sk, sv, bias, _ = summary
    live = np.repeat(tiles, T)[:len(k)]
    keys = np.vstack((k[live], sk[skipped]))
    values = np.vstack((v[live], sv[skipped]))
    z = q.astype(float) @ keys.T / math.sqrt(q.shape[1])
    z[:, live.sum():] += bias[skipped]
    return normalize(z, values)


def operand(x, per_row):
    """Half RN, explicit per-row Q/K or per-head V exponent."""
    require(np.isfinite(x).all(), "nonfinite input")
    peak = np.max(np.abs(x), axis=1 if per_row else None, keepdims=True)
    shift = np.where((peak > 32) | ((peak > 0) & (peak < 2**-10)), np.frexp(peak)[1] - 5, 0)
    with np.errstate(over="ignore"):
        half = np.ldexp(x, -shift).astype(np.float16)
        restored = np.ldexp(half.astype(np.float32), shift)
    require(np.isfinite(restored).all(), "conversion overflow")
    return half, shift, restored


def accumulated(q, k, v, tiles):
    """FP32 arithmetic control. No claim of the same reduction tree or P rounding."""
    live = np.repeat(tiles, T)[:len(k)]
    return normalize((q @ k[live].T) * np.float32(1 / math.sqrt(q.shape[1])), v[live])
