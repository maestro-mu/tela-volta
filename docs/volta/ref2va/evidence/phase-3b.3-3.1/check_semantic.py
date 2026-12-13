"""Run inside the same gpu-run.py lock. Only the additional observer uses this binary."""
from pathlib import Path
import subprocess
import sys

from identity import fixtures, checkpoint, digest
from run import idle

tools = sys.argv[1:] or ["observe"]
for tool in tools:
    for key, path in fixtures.items():
        idle()
        folder = Path(key, tool)
        folder.mkdir()
        launch = []
        if tool != "observe":
            launch = ["/usr/local/cuda-12.9/bin/compute-sanitizer", "--tool", tool, "--error-exitcode", "91"]
            if tool in ("racecheck", "synccheck"):
                launch += ["--kernel-name", "kns=semantic"]
        print(folder, launch, flush=True)
        subprocess.run([*launch, Path("semantic").resolve(), checkpoint, path, "diagnostic"], cwd=folder, check=True)
        for name in ("b0.y", "b1.y", "b0.pcheck", "b1.pcheck", "b0.score0", "b1.score0", "final"):
            other = "observe" if ".pcheck" in name or ".score" in name else "diagnostic"
            assert digest(folder / name) == digest(Path(key, other, name))
        print("verified", folder, digest(folder / "final"), flush=True)
idle()
