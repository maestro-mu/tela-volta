"""Run on sweet with the Git blob manifest of the approved commit."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess as sp

BASE = "51faaf867929df69c71fdf8926e19e862d89d347"
prior = json.loads(Path("phase4a.json").read_text())


def command(*args):
    return sp.check_output(args, text=True).strip()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def sources():
    count = collections.Counter()
    for row in Path("4c4-tree.txt").read_text().splitlines():
        _, kind, oid, path = row.split(maxsplit=3)
        assert kind == "blob"
        raw = (Path("source") / path).read_bytes()
        for key, data in (("exact", raw), ("normalized_lf", raw.replace(b"\r\n", b"\n"))):
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == oid:
                count[key] += 1
                break
        else:
            raise ValueError(path)
    assert sum(count.values()) == 1070
    return count


def main():
    result = dict(base=BASE, native_and_monitor=sources())
    for d, rev in prior["clean_dependencies"].items():
        root = Path.home() / d
        assert command("git", "-C", root, "rev-parse", "HEAD") == rev
        assert not command("git", "-C", root, "status", "--porcelain")
    result["clean_dependencies"] = prior["clean_dependencies"]
    result["inputs"] = {}
    for p, expected in prior["inputs"].items():
        if p.endswith("request.safetensors") or p.endswith("volta_t2va.txt"):
            continue
        path = Path(p.removeprefix("source/native/"))
        assert sha(path) == expected, path
        result["inputs"][path.name] = expected
    result["binaries"] = {p: sha(p) for p in ("bin/tela", "build/tela", "build/test_volta_spark", "observed/tela")}
    assert result["binaries"]["bin/tela"] == result["binaries"]["build/tela"]
    result["build"] = [s for s in Path("build/CMakeCache.txt").read_text().splitlines() if
                       s.startswith(("CMAKE_BUILD_TYPE:", "CMAKE_CUDA_ARCHITECTURES:", "CMAKE_CUDA_COMPILER:",
                                     "CMAKE_CXX_COMPILER:", "CMAKE_CUDA_HOST_COMPILER:", "TELA_VOLTA_"))]
    result["gcc"] = command("g++-14", "--version").splitlines()[0]
    result["cuda"] = command("nvcc", "--version").splitlines()[-2]
    result["nvprof"] = command("nvprof", "--version").splitlines()[-1]
    result["ffmpeg"] = command("ffmpeg", "-version").splitlines()[0]
    assert result["gcc"] == prior["gcc"] and result["cuda"] in prior["cuda"] and result["nvprof"] in prior["nvprof"]
    result["gpu"] = command("nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.memory",
                            "--format=csv").splitlines()[-1]
    assert result["gpu"] == prior["gpu"].splitlines()[-1]
    result["warmup_sha256"] = sha("run/warmup.mp4")
    assert result["warmup_sha256"] == sha(Path.home() / "tela-phase4a/run/warmup.mp4")
    Path("public/identity.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
