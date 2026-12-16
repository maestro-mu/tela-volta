"""CPU reference. No CUDA inputs, transforms, decoded weights or partial sums."""
import json
import numpy as np

G, R = 256, 32
SHAPES = {"qkv": (21504, 5376), "out": (5376, 7168),
          "fc1": (28672, 5376), "fc2": (5376, 14336)}
H = np.array([[(-1.) ** ((i & j).bit_count()) / 16 for j in range(G)] for i in range(G)])
C = np.ones((1, 1))
for _ in range(4):
    C = np.kron(C, (1 - 2 * np.fliplr(np.eye(4))) / 2)


def bf(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def real(x):
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def rotate(x, matrix):
    return (x.reshape(-1, G) @ matrix).reshape(x.shape)


def decode(q, scale):
    signed = np.array([*range(8), *range(-8, 0)], np.float64)
    raw = np.stack((q % 16, q // 16), axis=-1).reshape(len(q), -1, G)
    return (signed[raw] * scale[:, :, None]).reshape(len(q), -1)


def fixture(m, n, k):
    rng = np.random.default_rng(70401 + n + k)
    x = rng.standard_normal((m, k), dtype=np.float32)
    q = rng.integers(0, 256, (n, k // 2), np.uint8)
    q[0, [0, 127, 128, -1]] = [0x80, 0x7f, 0xf1, 0x08]
    s = rng.uniform(.0005, .005, (n, k // G)).astype(np.float16)
    smooth = bf(rng.uniform(.5, 2, k))
    down = bf(rng.normal(0, .01, (R, k)))
    up = bf(rng.normal(0, .025, (n, R)))
    bias = bf(rng.normal(0, .125, n)) if n < 256 else None
    i8 = rng.integers(-128, 128, (n, k), np.int8)
    row = rng.uniform(.00005, .0003, n).astype(np.float32)
    return (x, q, s, smooth, down, up, bias), (x, i8, row, None, None, None, bias)


def reference(tensors, rows, cols):
    x, q, s, smooth, down, up, bias = tensors
    x = x[rows].astype(np.float64)
    b = real(bias[cols]) if bias is not None else 0.
    if smooth is None:
        a, w = rotate(x, C), q[cols] * s[cols, None].astype(np.float64)
        return a @ w.T + b, abs(a) @ abs(w.T) + abs(b)
    z = x / real(smooth)
    a, w = rotate(z, H), decode(q[cols], s[cols])
    d, u = real(down), real(up[cols])
    y = a @ w.T + (z @ d.T) @ u.T + b
    mag = abs(a) @ abs(w.T) + (abs(z) @ abs(d.T)) @ abs(u.T) + abs(b)
    return y, mag


def compare(tensors, y):
    m, n = y.shape
    rows, cols = np.arange(m), np.arange(n)
    if n >= 256:
        rows = np.unique(np.r_[0, 1, 31, 32, 255, 256, m//2, m-2, m-1])
        cols = np.unique(np.r_[0, 1, 7, 8, 31, 32, 255, 256, np.linspace(0, n-1, 64, dtype=int)])
    ref, mag = reference(tensors, rows, cols)
    diff = y[np.ix_(rows, cols)] - ref
    limit = .002 * mag + 1e-6 * abs(ref) + 1e-40
    assert np.isfinite(y).all() and np.all(abs(diff) <= limit)
    rel = np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-40)
    assert rel < .001
    return dict(count=ref.size, relative_l2=float(rel), max_abs=float(abs(diff).max()),
                max_bound_fraction=float((abs(diff) / limit).max()))


def requantize():
    # The input is synthetic W8 in ConvRot coordinates. No model or calibration file.
    w4, w8 = fixture(67, 96, 512)
    x, q, scale, _, _, _, bias = w8
    original = rotate(q * scale[:, None].astype(np.float64), C.T)
    baseline = reference(w8, np.arange(len(x)), np.arange(len(q)))[0]
    np.testing.assert_allclose(x @ original.T + real(bias), baseline, rtol=0, atol=1e-12)
    smooth = w4[3]
    w = original * real(smooth)
    a, sv, b = np.linalg.svd(w, full_matrices=False)
    up, down = bf(a[:, :R] * sv[:R]), bf(b[:R])
    residual = w - real(up) @ real(down)
    v = rotate(residual, H).reshape(len(q), -1, G)
    s = np.clip(np.maximum(v.max(2) / 7, -v.min(2) / 8), 1e-7, 65504).astype(np.float16)
    t = np.rint(v / s[:, :, None]).clip(-8, 7).astype(np.int16).reshape(q.shape) & 15
    packed = (t[:, ::2] | (t[:, 1::2] << 4)).astype(np.uint8)
    approx = (rotate(decode(packed, s), H.T) + real(up) @ real(down)) / real(smooth)
    converted = (x, packed, s, smooth, down, up, bias)
    pred = reference(converted, np.arange(len(x)), np.arange(len(q)))[0]
    np.testing.assert_allclose(pred, x @ approx.T + real(bias), rtol=0, atol=1e-12)
    return converted, dict(weight_rel_l2=float(np.linalg.norm(approx-original)/np.linalg.norm(original)),
                           output_rel_l2=float(np.linalg.norm(pred-baseline)/np.linalg.norm(baseline)))


def checks():
    q = np.arange(256, dtype=np.uint8)[None, :]
    scale = np.array([[.5, 2]], np.float16)
    expected = [int.from_bytes(bytes([(int(t) << 4) & 255]), 'little', signed=True) // 16
                for v in q[0] for t in (v, v >> 4)]
    np.testing.assert_array_equal(decode(q, scale)[0], expected * np.repeat(scale[0], G))
    np.testing.assert_array_equal(H @ H.T, np.eye(G))
    np.testing.assert_array_equal(C @ C.T, np.eye(G))
    assert not np.array_equal(C, H)
    f, _ = fixture(17, 31, 512)
    x, q, s, sm, d, u, bias = f
    z, w = x / real(sm), decode(q, s)
    main, low = rotate(z, H) @ w.T, (z @ real(d).T) @ real(u).T
    folded = (x @ (real(d) / real(sm)).T) @ real(u).T
    ref = reference(f, np.arange(len(x)), np.arange(len(q)))[0]
    independent = x @ ((rotate(w, H.T) + real(u) @ real(d)) / real(sm)).T + real(bias)
    np.testing.assert_allclose(independent, ref, atol=1e-13, rtol=0)
    np.testing.assert_allclose(low, folded, atol=1e-13, rtol=0)
    wrong = dict(nibbles=rotate(z, H) @ decode(((q << 4) | (q >> 4)), s).T + low,
                 a8_factor=main/16 + low, double_low=main + low*2, missing_low=main,
                 double_smooth=main + (z @ (real(d) / real(sm)).T) @ real(u).T,
                 double_rotation=rotate(rotate(x, C) / real(sm), H) @ w.T + low)
    rejected = {key: float(np.linalg.norm(v + real(bias) - ref)/np.linalg.norm(ref)) for key, v in wrong.items()}
    assert min(rejected.values()) > .001
    return dict(bytes_tested=256, independent_max_abs=float(abs(ref-independent).max()),
                folded_max_abs=float(abs(low-folded).max()), negative_controls_rel_l2=rejected,
                synthetic_requantization=requantize()[1], numpy=np.__version__)


if __name__ == '__main__':
    print(json.dumps(checks(), indent=2))
