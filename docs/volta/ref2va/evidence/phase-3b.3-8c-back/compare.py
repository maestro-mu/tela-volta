"""Run on sweet after short.sh. Read only the fixed inputs, diagnostics and renders."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess


def digest(data):
    return sha256(data).hexdigest()


def tensor(path, name):
    with path.open("rb") as file:
        record = json.loads(file.read(int.from_bytes(file.read(8), "little")))[name]
        start, end = record["data_offsets"]
        file.seek(start, 1)
        data = file.read(end - start)
        assert len(data) == end - start
        return data


def aac(path):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "f32le", "-"])


def qwen(tag):
    path = Path("run", "qwen-" + tag)
    log = Path("logs", "qwen-" + tag + ".log").read_text()
    assert log.count("matched_lm_tensors=900 bytes=24394777600") == 1
    assert log.count("\nphase6 ") == 47
    stacks = [dict(re.findall(r"(\w+)=(\w+)", line)) for line in log.splitlines() if line.startswith("stack ")]
    assert [s["rows"] for s in stacks] == ["180", "91"]
    for s in stacks:
        assert all(len(s[k]) == 64 for k in ["bf16", "rope", "text_rows"])
    toy = {k: digest(tensor(path / "toy.safetensors", k)) for k in ("token_ids", "positions", "states")}
    assert toy["states"] == "8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770"
    mug = digest((path / "final.f32").read_bytes())
    assert mug == "f91d2d42351ab19a9cd4af1f71b79766cf45e33d3612bc942cf47f050a2fac7c"
    return {"stacks": stacks, "mug": mug, "toy": toy}


def compare(label, row):
    old = Path(row["baseline"])
    audio = tensor(old / "result/audio.safetensors", "latent")
    packed = tensor(old / "result/latent-7.safetensors", "packed")
    scale, = struct.unpack("<f", tensor(old / "request.safetensors", "audio_scale"))
    raw = packed[-len(audio):]
    assert scale == 12/3 and audio == b"".join(struct.pack("<f", v / scale) for v, in struct.iter_unpack("<f", raw))
    for phase in ["c4", "c5", ""]:
        log = Path("logs", phase, label + ".log").read_text()
        assert "\ndecoder_audio=" + digest(audio) in log and "pcm=" + row["pcm"] in log
        if phase != "c4":
            assert "\nraw_dit_audio=" + digest(raw) + " reconstructed=" + digest(raw) in log
    decoded = aac(old.with_suffix(".mp4"))
    assert decoded and decoded == aac(Path("run", label + "-cli.mp4"))
    return {"scale": scale, "raw_bytes": len(raw), "packed_audio": digest(raw), "decoder_audio": digest(audio),
            "pcm": row["pcm"], "aac_f32le": digest(decoded), "aac_bytes": len(decoded)}


if not __debug__:
    raise RuntimeError("run without -O")
result = qwen("before")
assert result == qwen("after")
short = json.loads(Path("logs/short.json").read_text())
print(json.dumps({"qwen": result, "short": {k: compare(k, v) for k, v in short.items()}}, indent=2))
