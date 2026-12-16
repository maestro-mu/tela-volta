"""Use 4C.4 arguments for the short CLI and API gates, with 4C.3's T2VA control."""
import json
import hashlib
import os
from pathlib import Path
import subprocess as sp

from run import command

args = command("A1")
args[args.index("640x1152")] = "320x192"
args[args.index("141")] = "22"
prior = Path(os.environ["PRIOR"])
fixture = Path(os.environ["FIXTURE"])
hashes = {}
for name in ("t2va", "ref2va", "short-spark", "api"):
    out = Path("run", name + ".mp4")
    assert not out.exists()
    c = args.copy()
    if name == "api":
        c = ["build/test_volta_ref2va_api", os.environ["CHECKPOINT"], os.environ["MODELS"],
             fixture / "reference.png", fixture / "prompt.txt", args[args.index("--knots") + 1], "short"]
    else:
        if name == "t2va":
            i = c.index("--ref")
            del c[i:i+2]
            c[c.index("--prompt") + 1] = "@" + str(Path("source/native/tests/fixtures/volta_t2va.txt").resolve())
            c[c.index("--seed") + 1] = "702026"
        if name == "short-spark":
            c[c.index("--spark") + 1] = "on"
        c.insert(0, "bin/tela")
    sp.run([*c, out], check=True)
    assert out.read_bytes() == (prior / ("toy-lcm-cli.mp4" if name == "t2va" else "lcm-cli.mp4")).read_bytes()
    hashes[name] = hashlib.sha256(out.read_bytes()).hexdigest()
Path("public/short.json").write_text(json.dumps(hashes, indent=2) + "\n")
