"""Compare staged F32, actual half operands, full output and the semantic diagnostic."""
import csv
import json
from pathlib import Path

import numpy as np

from linear import metrics
from oracle import attention, model, raw, read, scale, softmax


def spans(mask):
    rows = np.flatnonzero(mask)
    if not len(rows):
        return "-"
    parts = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    return " ".join(str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}" for g in parts)


def where_max(x):
    return [int(i) for i in np.unravel_index(x.argmax(), x.shape)]


def bars(y, lse, output, logsum, peak, prepared):
    # native/tests/volta/component_oracle.h and Phase 2C.2 per-head criterion.
    err = abs(y-output)
    row_rel = np.linalg.norm(err, axis=2) / np.linalg.norm(output, axis=2)
    row_max = err.max(2)
    head_rel = np.linalg.norm(err, axis=(1, 2)) / np.linalg.norm(output, axis=(1, 2))
    head_max = row_max.max(1)
    lse_err = abs(lse-logsum)
    lse_bar = (.0001 + 2**-20*abs(logsum)) if prepared else (.005 + .002*abs(logsum))
    head_limit = (.002 if prepared else .004)*np.maximum(1., peak)
    checks = dict(head=(head_rel > .004) & (head_max > 1e-6), absolute=head_max > head_limit,
                  row=(row_rel > .004) & (row_max > 1e-6), lse=lse_err > lse_bar)
    result = dict(output=metrics(y, output), lse=metrics(lse, logsum),
                  worst_head_rel=float(head_rel.max()), worst_head=int(head_rel.argmax()),
                  worst_row_rel=float(row_rel.max()), worst_hr=where_max(row_rel),
                  max_abs_hrc=where_max(err), worst_lse_hr=where_max(lse_err),
                  max_abs_limit_ratio=float((head_max/head_limit).max()), max_lse_ratio=float((lse_err/lse_bar).max()),
                  failures={k: int(v.sum()) for k, v in checks.items()})
    result["passed"] = not any(result["failures"].values()) and result["output"]["rel"] <= .004
    return result, head_rel, row_rel, row_max, lse_err, lse_bar, checks


def operands(folder, name, values):
    trace = read(folder, name + ".scales", "<i4").reshape(9, 56)
    half, shifts, details = [], [], {}
    for i, (t, a) in enumerate(zip("qkv", values)):
        h = read(folder, name + ".h" + t, "<f2").reshape(-1, 56, 128).transpose(1, 0, 2)
        e = read(folder, name + "." + t + "e", "<i4").reshape(-1, 56).T
        peak = abs(a).max(-1)
        if t == "v":
            peak = peak.max(-1, keepdims=True)
            assert np.array_equal(trace[2], e[:, 0])
        else:
            assert np.array_equal(trace[i], np.any(e != 0, axis=1))
            assert np.array_equal(trace[3+3*i:6+3*i], e[:, [0, (e.shape[1]-1)//2, -1]].T)
        expect = np.where((peak > 32) | ((peak > 0) & (peak < 2**-10)), np.frexp(peak)[1]-5, 0)
        assert np.array_equal(expect, e)
        assert np.ldexp(a, -e[:, :, None]).astype("<f2").tobytes() == h.tobytes()
        restored = np.ldexp(h.astype(float), e[:, :, None])
        half.append(restored)
        shifts.append(e)
        details[t] = dict(peak=float(abs(a).max()), min_nonzero=float(abs(a[a != 0]).min()),
                          subnormal=int(((abs(h) < 2**-14) & (h != 0)).sum()), zero=int(((a != 0) & (h == 0)).sum()),
                          shifts={str(v): int((e == v).sum()) for v in np.unique(e)}, error=metrics(restored, a))
    return half, shifts, details


def audit(key, block, rows, failures):
    folder = Path(key, "diagnostic")
    observer = Path(key, "observe")
    name = "b" + str(block)
    q, k, v = raw(folder, name)
    count = q.shape[1]
    qkv = read(folder, f"l{1+block*4}.y").reshape(count, 3, 56, 128).transpose(1, 2, 0, 3).astype(float)
    assert np.array_equal(v, qkv[2])
    transform = {}
    for t, before, after in zip("qk", qkv, [q, k]):
        w = model.get(f"token_refiner.blocks.{block}.attn.{t}_norm.weight")
        ideal = before/np.sqrt(np.mean(before**2, axis=2, keepdims=True)+float(np.float32(1e-5)))*w
        transform[t] = metrics(after, ideal)
    (hq, hk, hv), shifts, converted = operands(folder, name, [q, k, v])
    y = read(folder, name + ".y").reshape(count, 56, 128).transpose(1, 0, 2).astype(float)
    lse = read(folder, name + ".lse").reshape(56, count).astype(float)
    full, logsum, score, p = attention(q, k, v)
    packed, plogsum, pscore, pp = attention(hq, hk, hv)
    vp = abs(v).max((1, 2))
    dv = abs(v-hv)
    relative = dv > 2**-10 * abs(v)
    absolute = dv > .001
    recorded = []
    for t, source, restored in zip("qk", [q, k], [hq, hk]):
        pairs = read(folder, name + "." + t + "err", "<f8").reshape(count, 56, 2).transpose(1, 0, 2)
        expected = np.stack([np.linalg.norm(restored, axis=2), np.linalg.norm(source-restored, axis=2)], axis=2)
        np.testing.assert_allclose(pairs, expected, atol=0, rtol=2e-15)
        recorded.append(pairs)
    nq, eq = recorded[0].transpose(2, 0, 1)
    nk = recorded[1].sum(2).max(1, keepdims=True)
    ek = recorded[1][:, :, 1].max(1, keepdims=True)
    gamma = 128*2**-24/(1-128*2**-24)
    bound = (eq*nk + nq*ek + (gamma+2**-22)*nq*nk)*scale
    weighted = bound * vp[:, None]
    assert np.max((nq+eq)*nk*scale) < np.finfo("f4").max
    qk_bad = (bound > .01) | (weighted > .05)
    pcheck = read(observer, name + ".pcheck", "<f8").reshape(56, count, 2)
    pbound = pcheck[:, :, 0]/pcheck[:, :, 1]*vp[:, None]
    semantic = np.concatenate([read(observer, name + f".score{i}").reshape(count, 56, 128)
                               for i in range((count+127)//128)], axis=-1)[:, :, :count].transpose(1, 0, 2).astype(float)
    sp, _ = softmax(semantic)
    total = bars(y, lse, full, logsum, vp, False)
    kernel = bars(y, lse, packed, plogsum, vp, True)
    errors = dict(qk=metrics(pscore, score), p=metrics(pp, p), lse=metrics(plogsum, logsum),
                  output=metrics(packed, full), qk_only_output=metrics(pp @ v, full),
                  v_only_output=metrics(p @ hv, full), v16_only_delta_max=float(abs(p @ np.where(relative, v-hv, 0.)).max()),
                  diagnostic_score_vs_packed=metrics(semantic, pscore), diagnostic_softmax_vs_packed=metrics(sp, pp))
    v16 = []
    for h, r, c in np.argwhere(relative):
        v16.append(dict(head=int(h), row=int(r), channel=int(c), value=float(v[h,r,c]),
                        half=float(np.ldexp(hv[h,r,c], -shifts[2][h,0])), restored=float(hv[h,r,c]),
                        e=int(shifts[2][h,0]), relative=float(dv[h,r,c]/abs(v[h,r,c]))))
    peak_error = abs(pscore-score).max(2)
    result = dict(rows=count, elements=v.size, transform=transform, operands=converted,
                  v16=v16, v_abs_count=int(absolute.sum()), v_abs_heads=int(absolute.any((1,2)).sum()),
                  v_abs_max_hrc=where_max(dv), v_abs_min_head_max=float(dv.max((1,2)).min()),
                  qk_fail=int(qk_bad.sum()), qk_direct=int((bound>.01).sum()), qk_weighted=int((weighted>.05).sum()),
                  qk_max=float(bound.max()), weighted_max=float(weighted.max()), qk_worst_hr=where_max(bound),
                  max_score_to_bound=float((peak_error/bound).max()), p_fail=int((pbound>.01).sum()),
                  p_max=float(pbound.max()), p_worst_hr=where_max(pbound),
                  conversion=errors, raw=total[0], prepared=kernel[0], groups={})
    has16 = relative.any((1,2))
    for group, subset in [("v16", has16), ("no_v16", ~has16)]:
        result["groups"][group] = dict(heads=int(subset.sum()), output=metrics(y[subset], full[subset]),
                                       max_row_rel=float(total[2][subset].max()))
    for h in range(56):
        hr = int(total[2][h].argmax())
        vr, vc = where_max(dv[h])
        record = dict(fixture=key, block=block, head=h, ve=int(shifts[2][h,0]), v_peak=vp[h],
                      v_rel_count=int(relative[h].sum()), v_abs_count=int(absolute[h].sum()),
                      v_abs_rows=spans(absolute[h].any(1)), v_max=dv[h,vr,vc], v_row=vr, v_channel=vc,
                      qk_bound_max=bound[h].max(), weighted_max=weighted[h].max(), qk_rows=spans(qk_bad[h]),
                      p_bound_max=pbound[h].max(), p_rows=spans(pbound[h]>.01),
                      score_max=peak_error[h].max(), p_max=abs(pp[h]-p[h]).max(),
                      lse_conversion_max=abs(logsum[h]-plogsum[h]).max(),
                      conversion_rel=np.linalg.norm(packed[h]-full[h])/np.linalg.norm(full[h]),
                      native_rel=total[1][h], native_max=total[3][h].max(), worst_row=hr, row_rel=total[2][h,hr],
                      lse_max=total[4][h].max(), kernel_rel=kernel[1][h], kernel_row_rel=kernel[2][h].max(),
                      kernel_max=kernel[3][h].max(), kernel_lse_max=kernel[4][h].max())
        rows.append({k: f"{v:.10g}" if isinstance(v, float) else v for k,v in record.items()})
        for arm, data in [("raw", total), ("prepared", kernel)]:
            for r in np.flatnonzero(data[6]["row"][h] | data[6]["lse"][h]):
                failures.append([key, block, arm, h, r, data[2][h,r], data[3][h,r], data[4][h,r], data[5][h,r]])
    print(key, name, "raw", result["raw"]["failures"], "prepared", result["prepared"]["failures"],
          "row max", total[2].max(), kernel[2].max(), "QK", qk_bad.sum(), "P", result["p_fail"], flush=True)
    return result


if __name__ == "__main__":
    rows, failures = [], []
    data = {key: [audit(key, b, rows, failures) for b in range(2)] for key in "AB"}
    Path("attention.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with Path("heads.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with Path("failures.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("fixture block reference head query rel max_abs lse_abs lse_limit".split())
        writer.writerows(failures)
