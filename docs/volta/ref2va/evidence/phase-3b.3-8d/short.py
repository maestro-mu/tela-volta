"""Cross-check the new diagnostics directly against the approved C4–C6 run on sweet."""
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess

if not __debug__:
    raise RuntimeError("run without -O")
old = Path.home() / "tela-phase3b3-8c-back"
logs = Path("logs")
records = json.loads((logs / "short.json").read_text())
assert records == json.loads((old / "logs/short.json").read_text())


def digests(folder):
    return {str(p.relative_to(folder)): sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def pcm(path):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", path,
                                    "-map", "0:a:0", "-f", "f32le", "-"])


results = {}
for label, record in records.items():
    path = Path("run", label)
    files = digests(path)
    assert len(files) == record["matched_files"] and files == digests(old / path)
    cli = path.with_name(label + "-cli.mp4")
    assert sha256(cli.read_bytes()).hexdigest() == record["mp4"]
    assert cli.read_bytes() == (old / cli).read_bytes()
    stream = pcm(cli)
    assert stream and stream == pcm(old / cli)
    log = (logs / (label + ".log")).read_text()
    reference = (old / logs / (label + ".log")).read_text()
    raw, = re.findall(r"^raw_dit_audio=([0-9a-f]{64}) reconstructed=\1$", log, re.M)
    assert "raw_dit_audio=" + raw in reference
    for key in ("prompt rows=", "sheet h=", "layout rows=", "decoder_audio=", "raw rgb="):
        lines = lambda text: [s for s in text.splitlines() if s.startswith(key)]
        assert lines(log) == lines(reference)
        if not (key == "sheet h=" and label.startswith("toy")):
            assert lines(log)
    results[label] = dict(files=files, raw_audio=raw, decoded_pcm=sha256(stream).hexdigest(), pcm_bytes=len(stream))
print(json.dumps(results, indent=2))
