import array
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
import struct
import subprocess
import sys

work = Path(sys.argv[1])
expected = json.loads((work / "baseline-manifest.json").read_text())["api_migration_bit_exact"]["artifact_hashes"]

def tensor(path):
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(count))
        view = header["latent"]
        first, last = view["data_offsets"]
        stream.seek(8 + count + first)
        payload = stream.read(last - first)
    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "dtype": view["dtype"], "shape": view["shape"],
            "payload_bytes": len(payload), "payload_sha256": hashlib.sha256(payload).hexdigest(), "file_sha256": file_hash}

latents = {}
for name in ["video", "audio"]:
    a = tensor(work / "baseline-latents" / (name + ".safetensors"))
    b = tensor(work / "candidate-latents" / (name + ".safetensors"))
    latents[name] = {"baseline": a, "candidate": b, "bit_exact": all(a[k] == b[k] for k in ["dtype", "shape", "payload_sha256"])}

media = []
actual_paths = re.findall(r"clip i=1/1 guide=none out=(\S+) hit=", (work / "logs/native-repeat2.log").read_text())
if len(actual_paths) != 2 or len(set(actual_paths)) != 2:
    raise RuntimeError("two distinct actual CLI outputs are required")
for repeat in [1, 2]:
    actual = Path(actual_paths[repeat - 1])
    path = work / f"native-repeat-{repeat}.mp4"
    shutil.copyfile(actual, path)
    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))
    streams = [{k: s[k] for k in ["codec_type", "codec_name", "width", "height", "r_frame_rate", "nb_frames", "sample_rate", "channels", "duration"] if k in s} for s in probe["streams"]]
    process = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    frame_bytes = 640 * 1152 * 3
    combined = hashlib.sha256()
    frames = []
    nonblank = True
    while True:
        data = process.stdout.read(frame_bytes)
        if not data:
            break
        while len(data) < frame_bytes:
            chunk = process.stdout.read(frame_bytes - len(data))
            if not chunk:
                raise RuntimeError("partial RGB frame")
            data += chunk
        frames.append(hashlib.sha256(data).hexdigest())
        combined.update(data)
        nonblank = nonblank and data.count(data[:1]) != len(data)
    if process.wait():
        raise RuntimeError("RGB decode failed")
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"])
    samples = array.array("f", pcm)
    entry = {"repeat": repeat, "actual_cli_output": str(actual), "path": str(path), "bytes": path.stat().st_size, "file_sha256": file_hash,
             "streams": streams, "rgb24_sha256": combined.hexdigest(), "frame_count": len(frames), "frame_sha256": frames,
             "every_frame_nonblank": nonblank, "moving": len(set(frames)) > 1,
             "pcm_f32le_sha256": hashlib.sha256(pcm).hexdigest(), "pcm_floats": len(samples),
             "pcm_finite": all(math.isfinite(s) for s in samples), "pcm_peak": max(map(abs, samples)),
             "pcm_rms": math.sqrt(sum(s * s for s in samples) / len(samples))}
    entry["comparison"] = {key: entry[key] == expected[key] for key in ["file_sha256", "rgb24_sha256", "frame_count", "frame_sha256", "pcm_f32le_sha256", "pcm_floats"]}
    media.append(entry)
result = {"baseline_source_commit": "6b3d9166bce353e1746ba210826c9a701accc5b6", "latents": latents, "media": media,
          "all_bit_exact": all(r["bit_exact"] for r in latents.values()) and all(all(r["comparison"].values()) for r in media)}
(work / "logs/media-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"all_bit_exact": result["all_bit_exact"], "latents": {k: v["bit_exact"] for k, v in latents.items()},
                  "media": [{"repeat": r["repeat"], "comparison": {k: v for k, v in r["comparison"].items() if k != "frame_sha256"}, "all_141_frames": r["comparison"]["frame_sha256"]} for r in media]}, indent=2))
sys.exit(not result["all_bit_exact"])
