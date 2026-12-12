import hashlib
import importlib.util
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

work = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("tela_profile_mem", work / "source/scripts/profile_mem.py")
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
original = profile.run_once
models = Path("/home/mune/ComfyUI/models")
files = [models / "diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors",
         models / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
         models / "vae/minimax_h3_video_vae_fp16.safetensors", models / "vae/minimax_h3_audio_vae_fp32.safetensors"]
expected = ["267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2",
            "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
            "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
            "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"]
prewarms = []

def run_once(command, index, label, *args):
    start = time.monotonic()
    identities = []
    for path in files + [work / "build-sm70/tela", work / "build-sm70/libtela.so"] + list((work / "source/native/assets/qwen2-tokenizer").glob("*.json")) + list((work / "source/native/assets/qwen2-tokenizer").glob("*.txt")):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        identities.append({"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    for identity, wanted in zip(identities, expected):
        if identity["sha256"] != wanted:
            raise RuntimeError("fixed model identity mismatch: " + identity["path"])
    cached = subprocess.run(["fincore", "--bytes", "--json", *map(str, files)], capture_output=True, text=True)
    prewarms.append({"run_index": index, "seconds": time.monotonic() - start, "files": identities,
                    "fincore_exit": cached.returncode, "fincore": cached.stdout, "fincore_error": cached.stderr})
    (work / "logs/prewarm.json").write_text(json.dumps(prewarms, indent=2) + "\n")
    before = {p for p in work.glob("native*.mp4") if re.fullmatch(r"native(?:_\d+)?\.mp4", p.name)}
    result = original(command, index, label, *args)
    if result["exit_code"] == 0:
        after = {p for p in work.glob("native*.mp4") if re.fullmatch(r"native(?:_\d+)?\.mp4", p.name)}
        created = after - before
        if len(created) != 1:
            raise RuntimeError("cannot identify the actual CLI output for this run")
        shutil.copyfile(created.pop(), work / f"native-repeat-{index}.mp4")
    return result

profile.run_once = run_once
sys.exit(profile.main(["--repeat", "2", "--max-swap-mb", "0", "--max-vram-leak-mb", "0", "--timeout-s", "900",
                       "--json", str(work / "logs/native-memory.json"), "--", *sys.argv[2:]]))
