"""Phase 4C.2E-0. Only the independent FP64 oracle uses this contract."""
import numpy as np
from compare import measure


def assess(output, reference, lse, expected, *, structure_ok):
    """One complete group. Callers must also validate masks, owners and operands."""
    if (reference.ndim != 2 or not reference.size or reference.shape != output.shape
            or lse.shape != expected.shape or lse.shape != (len(reference),)
            or (output.dtype, reference.dtype, lse.dtype, expected.dtype)
            != (np.float32, np.float64, np.float32, np.float64)):
        raise ValueError("invalid group dimensions or dtypes")

    with np.errstate(over="ignore", under="ignore"):
        rounded = reference.astype(np.float32)
    if not all(np.isfinite(x).all() for x in (reference, rounded, output, lse, expected)):
        return dict(old="fail", kind="E", new="fail"), rounded

    ref_nz, rn_nz, out_nz = (int(np.count_nonzero(x)) for x in (reference, rounded, output))
    if not ref_nz:
        kind = "B"
    elif not rn_nz:
        kind = "C"
    else:
        kind = "A" if out_nz else "D"

    out_peak = float(np.abs(output).max())
    with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
        rel, cos, absolute, peak, logerr, legacy = measure(output, reference, lse, expected)
    ok = legacy and kind in ("A", "B")
    if kind == "C":
        ok = not out_nz and absolute <= .01 * max(1., peak) and logerr <= .01
        # Preserve observations even when squaring the reference would underflow.
        if not out_nz:
            rel, cos = 1.0, None
        else:
            x, y = output.astype(float) / out_peak, reference / peak
            rel = float(np.linalg.norm((output-reference) / out_peak) / np.linalg.norm(y)) * (out_peak / peak)
            if not np.isfinite(rel):
                rel = "+inf"
            cos = float(np.vdot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    old = "pass" if structure_ok and legacy else "fail"
    return dict(old=old, kind=kind, ref_nz=ref_nz, rn_nz=rn_nz, out_nz=out_nz, peak=peak,
                rn_peak=float(np.abs(rounded).max()), out_peak=out_peak, rel=rel, cos=cos,
                absolute=absolute, lse=logerr, new="pass" if structure_ok and ok else "fail"), rounded
