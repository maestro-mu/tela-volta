"""Compare every decoded frame and the complete stereo PCM stream with the archived CLI outputs."""
import json
from pathlib import Path
import sys

evidence = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(evidence / "phase-3b.3-7"))
from compare import decode, fields

label = sys.argv[1]
full = json.loads((evidence / "phase-3b.3-8a/baseline.json").read_text())["full"]
family = "t2va" if label == "toy" else "ref2va"
sampler = "res_multistep" if label == "res" else "lcm"
archive = Path.home() / "tela-phase3b3-7.1/run" / (label + ".mp4")
baseline = decode(archive, None)[0]
assert baseline["file_sha256"] == full[family][sampler]["mp4_sha256"]
results = {}
for suffix in ([""] if label == "toy" else ["", "_00001"]):
    name = label + suffix
    record = decode(Path("run", name + ".mp4"), None if suffix else name)[0]
    for key in fields:
        assert record[key] == baseline[key], (name, key)
    results[name] = {k: record[k] for k in fields + ["pcm_finite", "max_pts_error_s"] if k != "frame_sha256"}
    results[name]["matching_frame_hashes"] = len(record["frame_sha256"])
    print(name, "all 141 frames and all PCM bytes match", record["pcm_f32le_sha256"])
Path("logs", label + "-decoded.json").write_text(json.dumps(results, indent=2) + "\n")
