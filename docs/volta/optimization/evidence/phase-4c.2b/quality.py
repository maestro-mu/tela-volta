"""One real head at a time. Only scalar quality statistics leave the private directory."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
import oracle as o
from compare import grouped, measure, sample_rows
from fixtures import CASES, D, T, masks, shape
from pack import array_hash, open_array

ROOT = Path("private")
TARGETS = list(itertools.product((2, 7), (0, 24, 40, 45, 48, 49), (0, 27, 55)))
MODES = ("p10", "p20", "p50")


def quantiles(x):
    return np.quantile(x, [0, .05, .5, .95, 1]).tolist()


def histogram(x):
    values, counts = np.unique(x, return_counts=True)
    return dict(zip(map(str, values), counts.tolist()))


def checks(capture):
    ref = json.loads(Path("source/docs/volta/optimization/evidence/phase-4a/full-stats.json").read_text())
    for k in ("video_sha256", "raw_audio_sha256", "refiner_status"):
        o.require(capture[k] == ref[k], k)
    o.require(capture["step_status"] == [r["status"] for r in ref["steps"]], "step status")
    o.require([(r["step"], r["block"], r["head"]) for r in capture["captures"]] == TARGETS,
              "missing, duplicate or wrong capture")
    o.require(capture["shape"] == [3, 30950, D], "capture shape")


def evaluate(target, writer):
    n, _, _ = shape("full")
    name = "-".join(map(str, target))
    x = open_array(ROOT/(name+".fp32"), "<f4", (3, n, D))
    ex = open_array(ROOT/(name+".i32"), "<i4", (2*n+1,))
    for i, data in enumerate(x):
        shift = o.operand(data, i != 2)[1].ravel()
        o.require(np.array_equal(shift, ex[i*n:(i+1)*n]), "exponent mismatch")
    scaled = bool(ex.any())
    tags, engine, order, sparse = o.layout(CASES["full"][1])
    base = engine[order[:sparse]]
    perm, residual = o.reblock(x[0, base], x[1, base])
    logical = order.copy()
    logical[:sparse] = order[perm]
    mapped = engine[logical]
    q, k, v = x[:, mapped].astype(float)
    inv = np.argsort(mapped)
    o.require(np.array_equal(np.sort(mapped), np.arange(n)) and
              np.array_equal(q[inv], x[0]), "engine inverse")
    ids = sample_rows("full", tags[logical], sparse)
    o.require(len(ids) == 24, "unexpected sample")
    # The complete map and row exponents stay with the source head on sweet.
    table = np.stack((logical, mapped, ex[:n][mapped], ex[n:2*n][mapped]), axis=1).astype("<i4")
    np.save(ROOT/(name+".rows.npy"), table)
    a, scores = o.routing(q, k, sparse)
    summary = o.summarize(a, k, v)
    dense, _, _, lse = o.dense(q[ids], k[inv], v[inv])
    dist = np.linalg.norm(q[ids]-a, axis=1)
    routes = masks("full", scores, sparse)
    start = sparse//T
    selected_scores = scores[:start, :start]
    meta = dict(step=target[0], block=target[1], head=target[2], scaled=scaled,
                qe=histogram(ex[:n]), ke=histogram(ex[n:2*n]), ve=int(ex[-1]),
                cholesky_max=residual, sample=ids.tolist(), row_sha256=array_hash(table),
                route_quantiles=quantiles(selected_scores))
    for mode in MODES:
        mask = routes[mode]
        missing = o.complement(mask)
        masked, ml = grouped(q, k, v, ids, mask, o.masked)
        spark, sl = grouped(q, k, v, ids, mask, o.spark, missing, summary)
        sink = ids >= start*T
        for data, base_data in ((masked, dense), (spark, dense), (ml, lse), (sl, lse)):
            np.testing.assert_allclose(data[sink], base_data[sink], rtol=1e-12, atol=1e-11)
        o.require(np.max(ml-lse) < 1e-10, "mass above one")
        delta = np.minimum(ml-lse, 0.)
        delta[sink] = 0.
        for tag in np.unique(tags[logical[ids]]):
            group = tags[logical[ids]] == tag
            ref = dense[group]
            def metrics(out, ls):
                rel, cos, err, _, logerr, _ = measure(out[group], ref, ls[group], lse[group])
                ratio = float(np.linalg.norm(out[group])/np.linalg.norm(ref))
                return [rel, cos, err, logerr, ratio]
            b, c = metrics(masked, ml), metrics(spark, sl)
            improvement = 1-c[0]/b[0] if b[0] and not sink[group].all() else None
            rows = np.unique(ids[group]//T)
            # Sink query tiles have no routing decision. Include only actually routed queries.
            route = scores[rows[rows < start], :start]
            writer.writerow([*target, int(scaled), mode, tag, group.sum(), sink[group].sum(),
                             *b, *c, improvement, np.exp(delta[group]).mean(),
                             (-np.expm1(delta[group])).mean(), dist[group].mean(), dist[group].max(),
                             *(quantiles(route) if route.size else [None]*5)])
    return meta


if __name__ == "__main__":
    checks(json.loads(Path("capture.json").read_text()))
    details = []
    with open("quality.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("step block head scaled mode modality rows sinks "
                         "mask_rel mask_cos mask_abs mask_lse mask_rms spark_rel spark_cos spark_abs "
                         "spark_lse spark_rms improvement selected omitted distance max_distance "
                         "route_min route_p05 route_median route_p95 route_max").split())
        for case in TARGETS:
            details.append(evaluate(case, writer))
            print(case, details[-1]["scaled"], flush=True)
    with open("quality.csv") as f:
        video = [r for r in csv.DictReader(f) if r["modality"] == "video"]
    aggregates = {}
    for mode in MODES:
        rows = [r for r in video if r["mode"] == mode]
        aggregates[mode] = {k: quantiles([float(r[k]) for r in rows])
                            for k in ("mask_rel", "spark_rel", "mask_cos", "spark_cos", "mask_lse",
                                      "spark_lse", "improvement", "selected", "distance")}
        aggregates[mode]["improved"] = sum(float(r["improvement"]) > 0 for r in rows)
    Path("quality.json").write_text(json.dumps(dict(heads=details, video=aggregates),
                                               allow_nan=False, indent=2)+"\n")
    print(json.dumps(aggregates, indent=2))
