"""Identity checks for the private Phase 0B run. Invoke from the read directory."""
import json
from pathlib import Path
import sys

import convert as v
import inputs
import w4_i16e_i32_quality as pilot
import w4_short
from analysis import stats
from w4_screen import save_json

BASE = "d762aa845ea3a4d51de441ca3e8a4ccaff961793"
OLD = pilot.PRIOR.parent / "phase-0b"
REF = OLD.parent / "phase-0a-i16e-i32"
OUT = Path("../out")
B = Path("prior") / "eros-v1-orthfix-w4-r32-phase0b.safetensors"
FOLDERS = dict(zip(("W8", "A"), w4_short.PAST), B=B.parent / "short_boat_new")
LEDGER = json.loads((v.public / "ledger.json").read_text())


def snapshot():
    prior = json.loads((REF / "summary.json").read_text())
    state, rms = pilot.snapshot(v, LEDGER, json.loads((pilot.PRIOR / "summary.json").read_text()))
    assert state["inputs"] == prior["before"]["inputs"]
    assert all(v.digest(rms[i]) == p["rms_sha"] for i, p in enumerate(LEDGER["projections"]))
    assert all(v.sha(pilot.ROOT / key) == value for key, value in prior["before"]["files_sha256"].items())
    print("W8, A, 10416 rows, saved inputs verified", flush=True)
    model = json.loads((OLD / "model.json").read_text())
    assert v.sha(B) == model["sha256"]
    old = json.loads((OLD / "preflight.json").read_text())
    run = json.loads((OLD / "run.json").read_text())
    movie = json.loads((OLD / "media.json").read_text())["new"]["sha256"]
    folder = FOLDERS["B"]
    files = dict(run["files"], **{"ops.csv": run["ops"], "short.mp4": movie})
    assert all(v.sha(folder / name) == digest for name, digest in files.items())
    assert stats(folder)[0]["inputs"] == stats(FOLDERS["W8"])[0]["inputs"]
    print("B and its saved trajectory verified", flush=True)
    w4_short.PRE = OUT / ("preflight_" + sys.argv[1] + ".json")
    w4_short.preflight()
    assert json.loads(w4_short.PRE.read_text()) == old
    assert inputs.knots == old["knots"]
    return dict(base=BASE, inputs=state["inputs"], B=model["sha256"], trajectory_B=files,
                preflight=v.sha(w4_short.PRE), reference=v.sha(REF / "summary.json"))


if __name__ == "__main__":
    assert sys.argv[1:] in (["before"], ["after"])
    result = snapshot()
    if sys.argv[1] == "after":
        assert result == json.loads((OUT / "before.json").read_text())
    save_json(OUT / (sys.argv[1] + ".json"), result)
