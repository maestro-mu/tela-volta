"""Independent binary32 bit oracle and adversarial tests, including signed zero."""
import math
import struct


def rn_bits(x):
    """Round an exact binary64 ratio with integer quotient/remainder, ties to even."""
    sign = int(math.copysign(1, x) < 0) << 31
    if math.isnan(x):
        return sign | 0x7fc00000
    if math.isinf(x):
        return sign | 0x7f800000
    n, d = abs(x).as_integer_ratio()
    if not n:
        return sign
    exponent = max(-126, n.bit_length() - d.bit_length())
    shift = 23 - exponent
    n <<= max(shift, 0)
    d <<= max(-shift, 0)
    q, rem = divmod(n, d)
    q += 2*rem > d or (2*rem == d and q % 2)
    return sign | min(0x7f800000, ((exponent+126) << 23) + q)


def as_float(bits):
    return struct.unpack(">f", bits.to_bytes(4, "big"))[0]


def cases():
    u = 2.**-149
    tie = u/2
    lo = math.nextafter(tie, 0.)
    hi = math.nextafter(tie, math.inf)
    # name, reference, output, kind, should pass, LSE error input, structure valid
    yield "zero", [0., -0.], [-0., 0.], "B", True, 0., True
    yield "false_zero", [0.], [u], "B", False, 0., True
    for label, s in [("plus", 1), ("minus", -1)]:
        for name, ref, out, kind, passed in [
                ("below", lo, 0., "C", True), ("tie", tie, 0., "C", True),
                ("above", hi, u, "A", False), ("above_lost", hi, 0., "D", False),
                ("below_min_sub", math.nextafter(u, 0.), u, "A", True),
                ("min_sub", u, u, "A", True), ("min_sub_lost", u, 0., "D", False),
                ("above_min_sub", math.nextafter(u, math.inf), u, "A", True),
                ("odd_tie", 1.5*u, 2*u, "A", False), ("even_tie", 2.5*u, 2*u, "A", False),
                ("smallest64", 2.**-1074, 0., "C", True)]:
            yield label+"_"+name, [s*ref], [s*out], kind, passed, 0., True
    yield "all_round", [lo, -tie, 0.], [0.]*3, "C", True, 0., True
    yield "some_round", [lo, -tie, 1.], [0., 0., 1.], "A", True, 0., True
    yield "mixed_lost", [lo, -u], [0., 0.], "D", False, 0., True
    yield "ordinary_lost", [1.], [0.], "D", False, 0., True
    yield "wrong_nonzero", [tie], [u], "C", False, 0., True
    yield "bad_mask", [tie], [0.], "C", False, 0., False
    yield "bad_lse", [tie], [0.], "C", False, .011, True
    yield "zero_bad_lse", [0.], [0.], "B", False, .011, True
    yield "ordinary_bad_lse", [1.], [1.], "A", False, .011, True
    yield "ordinary_error", [1.], [1.003], "A", False, 0., True
    maximum = float.fromhex("0x1.fffffep+127")
    yield "max_finite", [maximum], [maximum], "A", True, 0., True
    yield "overflow", [2.**128], [0.], "E", False, 0., True
    for label, x in [("inf", math.inf), ("neg_inf", -math.inf), ("nan", math.nan)]:
        yield "ref_"+label, [x], [0.], "E", False, 0., True
        yield "out_"+label, [tie], [x], "E", False, 0., True
        yield "lse_"+label, [tie], [0.], "E", False, x, True


def run():
    import json
    import numpy as np
    from acceptance import assess

    rows = []
    for name, values, out, kind, passed, error, valid in cases():
        ref, actual = np.array([values], "f8"), np.array([out], "f4")
        lse, expected = np.array([error], "f4"), np.zeros(1, "f8")
        result, rounded = assess(actual, ref, lse, expected, structure_ok=valid)
        bits = rounded.view("u4")[0].tolist()
        if bits != list(map(rn_bits, values)):
            raise ValueError((name, "RN mismatch"))
        if (result["kind"], result["new"]) != (kind, "pass" if passed else "fail"):
            raise ValueError((name, result))
        rows.append(dict(name=name, reference_hex=[v.hex() for v in values],
                         rn32_bits=bits, output_hex=[float(x).hex() for x in actual[0]],
                         lse_hex=float(lse[0]).hex(), structure_ok=valid, **result))
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
