"""Check the frozen reference and record all acceptance criteria before implementing the leaf."""
import hashlib
import json
from pathlib import Path

home = Path.home()
fixture = home / "tela-phase3b3-3/fixture"
model = home / "ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors"
expected = {model: "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
            fixture / "reference.png": "fedc5b65b2987e09797a979c5f04020c2bb309cc8a3a96d33583025b16b486fa",
            fixture / "conditioning.safetensors": "a17cbc8a7e9e4672049374b328579e7ef92a2452c586bcfdb702e97f134fd5b6"}
for path, sha in expected.items():
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha, path
with (fixture / "conditioning.safetensors").open("rb") as f:
    meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))["reference_latent"]
    begin, end = meta["data_offsets"]
    f.seek(begin, 1)
    digest = hashlib.sha256(f.read(end - begin)).hexdigest()
    assert digest == "95511bfbee971ace950391a51c192fd9eb70f05842e0210c254e7a4609efbf32"
    assert meta["shape"] == [1, 24, 1, 12, 20] and meta["dtype"] == "F32" and end - begin == 5760 * 4
shapes = Path("docs/volta/ref2va/evidence/phase-3b.3-4/shapes.json")
print(json.dumps(dict(start="cb5415ec6e0c1a85f01128ae2ab96a272dcde162", files={p.name: h for p,h in expected.items()},
                      reference_latent_sha256=digest, reference=meta, width=320, height=192, x=[0,64],
                      shapes_sha256=hashlib.sha256(shapes.read_bytes()).hexdigest(),
                      conv="SSE against FP64 <= 1.05^2 * rounding SSE, exact if zero. FP32 FMA separate.",
                      sampling="all small outputs; both tiles, all channels, boundary, center, evenly spaced and chunk edges, 300M MAC/shape",
                      activation="unchanged kernels_conv_prepare locked hash and FP64 bounds",
                      intermediate="per tile and tap max of independent FP32 and FP64 relative L2 to ComfyUI, absolute if zero",
                      final="both inputs relative L2 <= 0.002 to frozen latent, no nonfinite values",
                      repeat="bit-exact all taps and final for each input, reload, retry, B=1 and B=2",
                      integration="22 frames, 320x192 seed 703033, LCM8 CFG1, compare independent native vs fixed; frozen case bit-exact"),
                 indent=2))
