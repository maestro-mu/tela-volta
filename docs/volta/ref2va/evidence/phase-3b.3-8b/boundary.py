"""Check the conditioning and decoder handoffs on sweet. Keep only digests and counters."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parent.parent
prior = root / "phase-3b.3-7"
patch = root / "phase-3b.3-7.1"
short = json.loads((root / "phase-3b.3-8a/short.json").read_text())


def measure(name):
    lines = Path("logs", name + ".log").read_text()
    matches = lambda expr: re.search(expr, lines, re.M)
    assert "exit 0" in lines and "fp32=1" in lines
    video, audio = matches(r"^trajectory ref_unchanged=1 .*video=(\w+) audio=(\w+)$").groups()
    rgb, pcm = matches(r"^raw rgb=(\w+) pcm=(\w+)$").groups()
    decoder = matches(r"^decoder_audio=(\w+)$")[1]
    assert audio == decoder
    nfe, weights, scale = matches(r"^dit nfe=(\d+) weight_transfer_bytes=(\d+) audio_scale=([0-9.]+)").groups()
    assert int(nfe) == 8 and int(weights) > 0 and float(scale) == 12 / 3
    stages = {k: dict(zip(("device", "h2d", "d2h", "pinned"), map(int, values)))
              for k, *values in re.findall(r"^boundary (\w+) ms=[0-9.]+ device_bytes=(\d+) h2d=(\d+) d2h=(\d+) pinned_bytes=(\d+)$", lines, re.M)}
    order = ["render", "vision", "vision_done", "switch", "upload", "lm", "readback", "text_return",
             "vae", "vae_return", "conditioned", "dit", "dit_return", "video", "video_return", "audio", "audio_return", "return"]
    if "toy" in name:
        order = order[:1] + order[10:]
    assert list(stages) == order
    for k in ("conditioned", "dit", "dit_return", "video", "return"):
        assert stages[k]["pinned"] == 0
    tags = matches(r"^conditioning tags=(\w+)")[1]
    if name in short:
        archive = Path(short[name]["baseline"]) / "request.safetensors"
        with archive.open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            data = f.read()
        tag_bytes = data[slice(*header["tags"]["data_offsets"])]
        assert tags == sha256(tag_bytes).hexdigest()
        assert rgb == short[name]["rgb24"] and pcm == short[name]["pcm"]
    elif name == "observed-lcm-full":
        prev = (prior / "switch.log").read_text()
        assert f"video={video} audio={audio}" in prev and f"raw rgb={rgb} pcm={pcm}" in prev
    elif name == "observed-res":
        prev = (patch / "B.log").read_text()
        for v, key in [(video, "video"), (audio, "audio"), (pcm, "pcm")]:
            assert f"{v}  run/B/{key}.f32" in prev
    elif name == "observed-toy":
        assert f"video={video} audio={audio}" in (prior / "toy-observed.log").read_text()
        assert f"audio={audio} pcm={pcm}" in Path("logs/pcm.log").read_text()
    else:
        raise ValueError(name)
    return dict(tags=tags, video=video, audio=audio, decoder_audio=decoder, raw_rgb=rgb, raw_pcm=pcm,
                nfe=int(nfe), weight_transfer_bytes=int(weights), audio_scale=float(scale), stage_bytes=stages)


names = list(short)
if "--short" not in sys.argv:
    names.extend(["observed-lcm-full", "observed-res", "observed-toy"])
print(json.dumps({n: measure(n) for n in names}, indent=2))
