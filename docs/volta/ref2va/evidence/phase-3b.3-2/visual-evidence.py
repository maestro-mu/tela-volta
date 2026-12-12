import hashlib
import json
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1])
baseline = Path("/home/mune/tela-pr1-api-migration/matched-pair/new.mp4")
expected = "616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92"
if hashlib.sha256(baseline.read_bytes()).hexdigest() != expected:
    raise RuntimeError("historical media identity mismatch")
compared = json.loads((work / "logs/media-comparison.json").read_text())
if not compared["all_bit_exact"]:
    raise RuntimeError("media comparison must pass first")
output = work / "visuals"
output.mkdir(exist_ok=True)
records = []
for name, source in [("baseline", baseline), ("candidate", Path(compared["media"][1]["actual_cli_output"]))]:
    for kind, filter_text in [
        ("strip", "select='eq(n,0)+eq(n,35)+eq(n,70)+eq(n,105)+eq(n,140)',scale=320:576,tile=5x1"),
        ("native-crop", "select='eq(n,70)',crop=320:320:160:416"),
    ]:
        target = output / (name + "-" + kind + ".png")
        argv = ["ffmpeg", "-v", "error", "-y", "-threads", "1", "-i", str(source),
                "-vf", filter_text, "-frames:v", "1", str(target)]
        subprocess.run(argv, check=True)
        records.append({"source": str(source), "kind": kind, "path": str(target), "argv": argv,
                        "bytes": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
for kind in ["strip", "native-crop"]:
    pair = [r for r in records if r["kind"] == kind]
    if pair[0]["sha256"] != pair[1]["sha256"]:
        raise RuntimeError(kind + " images differ")
(work / "logs/visual-evidence.json").write_text(json.dumps({"frames": [0, 35, 70, 105, 140],
    "strip_frame_size": [320, 576], "native_crop": {"frame": 70, "xywh": [160, 416, 320, 320]},
    "records": records, "pair_images_bit_exact": True}, indent=2) + "\n")
print("five-frame strips and 1:1 native crops: bit-exact")
