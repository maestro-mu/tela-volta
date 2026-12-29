"""Read completed trajectories only. Keep the W8 denominator separate for each modality."""
import json
import os
import sys

import numpy as np

from analysis import stats
from i16e_convert import FINAL, OUT, WORK, v
from i16e_inputs import OLD, B, FOLDERS, w4_short
from i16e_linear import weights, reference
from i16e_short import SHORT, ROWS, split_hidden, norms
from w4_screen import save_csv, save_json, read_csv

ALL = dict(FOLDERS, I16E=SHORT)
PATHS = dict(W8=v.source, A=v.packed, B=B, I16E=FINAL)
OLD_PAIR = {"A": "old_w8", "B": "new_w8"}


def match(row, old):
    for key in ("rel", "cos", "maximum", "rms_ratio", "dot", "diff_sq", "ref_sq", "sum_sq", "decoded_scale_max"):
        if key in old:
            np.testing.assert_allclose(row[key], float(old[key]), rtol=2e-12, atol=1e-13, err_msg=key)


def latents():
    saved = {(r["pair"], int(r["step"]), r["modality"]): r for r in read_csv(OLD/"latent.csv")}
    data = {key: np.fromfile(f/"post.f32", "<f4").reshape(8, 42688) for key, f in ALL.items()}
    rows = []
    for step in range(8):
        for kind, sl in w4_short.SPLIT.items():
            for name, base, pair in (("A", "W8", "old_w8"), ("B", "W8", "new_w8"),
                                     ("B", "A", "new_old"), ("I16E", "W8", None)):
                m = norms(data[name][step, sl], data[base][step, sl])
                m["decoded_scale_max"] = m["maximum"]/(4 if kind == "audio" else 1)
                if pair:
                    match(m, saved[pair, step, kind])
                if base == "W8":
                    rows.append(dict(step=step, modality=kind, method=name, **m))
            if step == 7:
                print(kind, [r["rel"] for r in rows[-3:]], flush=True)
    assert len(saved) == len(rows) == 48
    save_csv(OUT/"latent.csv", rows)


def previous_hidden():
    saved = {(r["pair"], int(r["step"]), int(r["block"])): r for r in read_csv(OLD/"hidden.csv")}
    partial = {(r["pair"], int(r["step"]), int(r["block"]), r["segment"]): r for r in read_csv(OLD/"segments.csv")}
    hidden, segments = [], []
    for method, pair in OLD_PAIR.items():
        with (FOLDERS[method]/"hidden.f32").open("rb") as f, (FOLDERS["W8"]/"hidden.f32").open("rb") as b:
            data = np.empty((585, 5376), "<f4")
            ref = np.empty_like(data)
            for step in range(8):
                for block in range(50):
                    assert f.readinto(data) == b.readinto(ref) == data.nbytes
                    row, parts = split_hidden(step, block, method, data, ref)
                    match(row, saved[pair, step, block])
                    for r in parts:
                        key = pair, step, block, r["segment"]
                        if key in partial:
                            match(r, partial.pop(key))
                    hidden.append(row)
                    segments.extend(parts)
        print("checked all 400 hidden states", method, flush=True)
    assert not partial
    save_json(WORK/"previous.json", dict(hidden=hidden, segments=segments))


def compare():
    assert (WORK/"render.completed").is_file()
    info = {}
    ops = {}
    for name, folder in ALL.items():
        doc, flags = stats(folder)
        assert doc["inputs"] == stats(FOLDERS["W8"])[0]["inputs"]
        if name in ("B", "I16E"):
            assert doc["metrics"]["audio_scale"] == 4
        else:
            prior = json.loads((v.public/"short_boat-stats.json").read_text())
            assert doc == prior["w8" if name == "W8" else "w4"]
        assert not doc["metrics"]["spark_hits"] and not doc["metrics"]["spark_misses"]
        assert len(flags) == 2011
        assert all(int(phase["fatal"]) == 0 for phase in read_csv(folder/"ops.csv"))
        info[name], ops[name] = doc, flags
    assert all(list(o) == list(ops["W8"]) for o in ops.values())
    sizes = {k: int(n) for k, n, _ in info["W8"]["inputs"]}
    assert [sizes[k] for k in ("text", "audio", "video", "cond_video")] == [91*5120, 74*32, 420*96, 0]
    flags = []
    for key in ops["W8"]:
        step, block, op, chunk = key
        bits = {name: o[key] for name, o in ops.items()}
        delta = {}
        for name in FOLDERS:
            delta["added_"+name] = bits["I16E"] & ~bits[name]
            delta["removed_"+name] = bits[name] & ~bits["I16E"]
        flags.append(dict(step=step, block=block, operation=op, chunk=chunk, **bits, **delta))
    save_csv(OUT/"warnings.csv", flags)
    save_json(OUT/"run.json", info)
    latents()
    before, stream = [json.loads(p.read_text()) for p in (WORK/"previous.json", SHORT/"stream.json")]
    for name in ("hidden", "segments"):
        save_csv(OUT/(name+".csv"), before[name]+stream[name])
    print("Request 21 fields and 2011 statuses per run verified", flush=True)


def sampled_input(folder):
    widths = [k*8 for n, k in v.shapes]
    data = np.memmap(folder/"samples.f32", "<f4", "r").reshape(8, sum(widths))
    return data[:, sum(widths[:153]):sum(widths[:154])].reshape(64, 7168)


def column():
    n = 5376
    col = 2320
    inputs = {name: sampled_input(folder) for name, folder in ALL.items()}
    np.testing.assert_array_equal(inputs["I16E"], np.fromfile(SHORT/"in38.f32", "<f4").reshape(64, 7168))
    state = {name: np.memmap(f/"hidden.f32", "<f4", "r").reshape(w4_short.SHAPE) for name, f in FOLDERS.items()}
    captured = np.fromfile(SHORT/"h38_39.f32", "<f4").reshape(8, 2, 8, n)
    gate = []
    for step in range(8):
        ids = np.fromfile(SHORT/f"map38-{step}", "<i4")
        assert len(ids) == 585 and list(np.flatnonzero(np.diff(ids))+1) == [91, 165]
        mod = np.fromfile(SHORT/f"ada38-{step}", "<f4").reshape(-1, 6, n)
        gate.append(mod[ids[ROWS], 2, :])
    gate = np.stack(gate).astype(float)
    outputs, gated = {}, {}
    rows = []

    def report(kind, where, method, a, ref):
        for step in range(8):
            whole = norms(a[step], ref[step])
            one = norms(a[step, :, col], ref[step, :, col])
            peak = whole["peak"]
            rows.append(dict(step=step, comparison=kind, location=where, method=method,
                             **{"all_"+k: value for k, value in whole.items()},
                             **{"col_"+k: value for k, value in one.items()},
                             fraction=one["diff_sq"]/whole["diff_sq"], col_peak_row=int(ROWS[one["peak"]]),
                             all_peak_row=int(ROWS[peak//n]), all_peak_col=peak % n))

    for name, path in PATHS.items():
        params = weights(153, path)
        own = reference(inputs[name], params).reshape(8, 8, n)
        if name != "W8":
            common = reference(inputs["W8"], params).reshape(8, 8, n)
            report("requant_W8_input", "out", name, common, outputs["W8"])
        if name in ("W8", "A"):
            outputs[name] = own
            gated[name] = state[name][:, 37][:, ROWS].astype(float) + gate*own
        else:
            def capture(prefix):
                data = np.fromfile(ALL[name]/(prefix+"38.f32"), "<f4").reshape(8, -1, n)
                return data[:, ROWS] if name == "B" else data
            outputs[name], gated[name] = capture("out"), capture("gate")
            report("CUDA_vs_FP64_own_input", "out", name, outputs[name], own)
            if name == "B":
                expected = state[name][:, 37][:, ROWS].astype(float) + gate*outputs[name]
                np.testing.assert_array_equal(expected.astype("<f4"), gated[name])
        if name != "W8":
            report("trajectory_vs_W8", "out", name, outputs[name], outputs["W8"])
            report("trajectory_vs_W8", "gate", name, gated[name], gated["W8"])
            for j in (38, 39):
                hidden = state[name][:, j][:, ROWS] if name != "I16E" else captured[:, j-38]
                report("trajectory_vs_W8", "hidden"+str(j), name, hidden, state["W8"][:, j][:, ROWS])
    save_csv(OUT/"column2320.csv", rows)


def block():
    import eros
    params = [weights(i, FINAL) for i in range(4)]
    old = eros.layer
    def project(i, x, four):
        return reference(x, params[i]) if four else old(i, x, four)
    eros.layer = project
    os.chdir(SHORT)
    try:
        _, _, result = eros.block(585, True)
    finally:
        os.chdir("../..")
    save_json(OUT/"block.json", result)
    print("step 0 block 0", result)


if __name__ == "__main__":
    {"previous": previous_hidden, "compare": compare, "column": column, "block": block}[sys.argv[1]]()
