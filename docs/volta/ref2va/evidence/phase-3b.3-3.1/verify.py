"""Tie independent host results to the captured data and measure local interventions."""
import json
from pathlib import Path

import numpy as np

from identity import digest, fixtures, File
from linear import metrics, pack_input
from oracle import model, read, rotate


def scaling(folder):
    # Counterfactual on the frozen pre-half values only. No GEMM, attention or dispatch changes.
    def evaluate(x, back, threshold, axis):
        assert np.all(np.isfinite(x))
        peak = abs(x).max(axis=axis, keepdims=True)
        shift = np.floor(np.log2(65504. / peak.astype(float))).astype(int)
        assert np.all(shift >= 0)
        candidate = np.ldexp(np.ldexp(x, shift).astype("<f2").astype(float), -shift)
        assert np.isfinite(candidate).all()
        def losses(a):
            return int((abs(a-x) > threshold*abs(x)).sum())
        return dict(extra_bits=[int(shift.min()), int(shift.max())], before=losses(back), after=losses(candidate),
                    changed=int((candidate != back).sum()), absolute_before=int((abs(x-back)>.001).sum()),
                    absolute_after=int((abs(x-candidate)>.001).sum()))
    result = {}
    for i in range(9):
        name = f"l{i}"
        e = read(folder, name + ".e", "<i4")
        x = read(folder, name + ".x").reshape(len(e), -1)
        t = pack_input(x, e, i != 0)
        back = read(folder, name + ".half", "<f2").reshape(t.shape).astype(float)
        result[name] = evaluate(t, back, np.float32(.001), 1)
    for name in ("b0", "b1"):
        v = read(folder, name + ".v").reshape(-1, 56, 128)
        e = read(folder, name + ".ve", "<i4")[None, :, None]
        hv = read(folder, name + ".hv", "<f2").reshape(v.shape).astype(float)
        result[name] = evaluate(v, np.ldexp(hv, e), 2**-10, (0, 2))
        result[name]["absolute_head_rows"] = int((abs(v-np.ldexp(hv, e)) > .001).any(2).sum())
    return result


def verify(key):
    folder = Path(key, "diagnostic")
    names = [f"l{i}.{part}" for i in range(9) for part in ("x", "half", "e", "columns", "y")]
    names += [f"b{i}.{part}" for i in range(2) for part in (
        "q", "k", "v", "hq", "hk", "hv", "qe", "ke", "ve", "scales", "lse", "y", "residual", "end")]
    names.append("final")
    assert read(folder, "l0.x").tobytes() == File(fixtures[key]).get("text").tobytes()
    for name in names:
        assert digest(folder/name) == digest(Path(key, "normal", name)), name
    first = ["l0.x", "l0.half", "l0.e", "l0.flags", "l0.columns"]
    if key == "B":
        first += ["l0.y", "l1.x", "l1.y", "b0.q", "b0.k", "b0.v", "b0.hv", "b0.ve"]
    for name in first:
        assert digest(folder/name) == digest(Path(key, "strict", name)), name
    strict = {}
    for name in ["l0.y", "l1.y", "b0.q", "b0.v", "b0.y", "b0.lse", "l2.y", "b0.residual", "b0.end", "b1.end", "final"]:
        a = read(Path(key, "strict"), name)
        strict[name] = dict(count=a.size, nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()))
    assert strict["l0.y"]["nan"] == (5376 if key == "A" else 0)
    assert strict["b0.y"]["nan"] == strict["b0.y"]["count"]
    x = read(folder, "l8.x").reshape(-1, 14336)
    flagged = read(folder, "l8.flags", "<u4") != 0
    flagged[0] = True
    cross = read(folder, "rotation", "<f8").reshape(-1, 14336)
    diff = float(abs(cross-rotate(x[flagged])).max())
    np.testing.assert_allclose(cross, rotate(x[flagged]), rtol=0, atol=1e-10)
    h = read(folder, "b1.end").reshape(-1, 5376).astype(float)
    wanted = h / np.sqrt(np.mean(h**2, 1, keepdims=True) + float(np.float32(1e-5))) * model.get("token_refiner.final_norm.weight")
    final = metrics(read(folder, "final").reshape(h.shape), wanted)
    arms = {}
    for arm in ("diagnostic", "first", "linear", "attention", "both"):
        stats = {}
        for name in ["l0.y", "b0.residual", "b0.end", "b1.residual", "b1.end", "final"]:
            ref = Path(key, arm, name)
            if name == "l0.y" and ref.with_suffix(".replacement").exists():
                ref = ref.with_suffix(".replacement")
            a, b = (np.fromfile(f, "<f4").reshape(-1, 5376).astype(float) for f in [Path(key, "normal", name), ref])
            m = metrics(a, b)
            row = np.linalg.norm(a-b, axis=1)/np.linalg.norm(b, axis=1)
            m.update(reference_sha256=digest(ref), changed=int((a != b).sum()),
                     worst_row=int(row.argmax()), worst_row_rel=float(row.max()))
            stats[name] = m
        arms[arm] = stats
        print(key, arm, [f"{stats[n]['rel']:.9g}" for n in stats], stats["final"]["max_abs"], stats["final"]["cosine"])
    return dict(normal_diagnostic_equal=names, strict_input_equal=first, strict=strict,
                rotation_crosscheck_max=diff, final_norm=final, arms=arms, scaling=scaling(folder))


if __name__ == "__main__":
    data = json.loads(Path("attention.json").read_text())
    checks = Path("crosscheck.log").read_text().splitlines()
    assert len(checks) == 8
    for line in checks:
        name, arm, *values = line.split()
        ref = data[name[0]][int(name[-1])][arm]
        np.testing.assert_allclose([float(v) for v in values],
                                   [ref["output"]["rel"], ref["output"]["max_abs"], ref["lse"]["max_abs"]],
                                   rtol=0, atol=1e-12)
    print("C++ Reference::compare matched NumPy (8 comparisons)")
    results = {key: verify(key) for key in fixtures}
    Path("propagation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
