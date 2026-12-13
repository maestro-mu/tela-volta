"""Execute only the requested compilation commands, avoiding unrelated order-only link dependencies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess

build = Path("modern-final")
targets = Path("logs/modern-objects.txt").read_text().splitlines()
assert len(targets) == 18 and len(set(targets)) == 18


def compile_one(target):
    lines = subprocess.check_output(["ninja", "-C", build, "-t", "commands", target], text=True).splitlines()
    cmd = shlex.split(lines[-1])
    assert cmd[0] == "ccache" and "-c" in cmd and cmd[cmd.index("-o") + 1] == target
    if target.endswith(".cpp.o"):
        assert "-Werror" in cmd
    else:
        assert all(f"--generate-code=arch=compute_{arch},code=[sm_{arch}]" in cmd for arch in (75, 86))
    subprocess.run(cmd, check=True, cwd=build)
    print("compiled", target, flush=True)


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(compile_one, targets))
