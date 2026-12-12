import ctypes
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

work = Path(sys.argv[1])
installed = Path("/home/mune/tela-pr1-api-migration/candidate/install-sm70")

def run(argv):
    return subprocess.check_output(argv, text=True).strip()

def identity(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}

paths = [work / "build-sm70/tela", work / "build-sm70/libtela.so",
         work / "baseline-sm70/tela-volta-trajectory", installed / "bin/tela", installed / "lib/libtela.so"]
identities = [identity(p) for p in paths]
if identities[3]["sha256"] != "c78549a477c61a5d84f2a594849ed6c0784933c4151cd24de5f0cb62a7e8680b":
    raise RuntimeError("historical installed CLI mismatch")
exports = []
for p in [paths[1], paths[4]]:
    symbols = run(["nm", "-D", "--defined-only", str(p)]).splitlines()
    exports.append(sorted(line.split()[-1] for line in symbols if line.split()[-1].startswith("tela_")))
if not exports[0] or exports[0] != exports[1]:
    raise RuntimeError("C API exports differ")
abi_versions = [ctypes.CDLL(str(p)).tela_abi_version() for p in [paths[1], paths[4]]]
if abi_versions != [5, 5]:
    raise RuntimeError("C ABI v5 was not retained")
dependencies = []
for directory, revision in [("/home/mune/tela-phase2c-1cat", "d02a050666497ba88c9c048f656f46ae544fc170"),
                            ("/home/mune/tela-phase2c-cutlass", "da5e086dab31d63815acafdac9a9c5893b1c69e2")]:
    head = run(["git", "-C", directory, "rev-parse", "HEAD"])
    dirty = run(["git", "-C", directory, "status", "--porcelain", "--untracked-files=no"])
    if head != revision or dirty:
        raise RuntimeError("pinned dependency is not clean: " + directory)
    dependencies.append({"path": directory, "revision": head, "tracked_status": dirty})
cache = (work / "build-sm70/CMakeCache.txt").read_text().splitlines()
keys = ["CMAKE_BUILD_TYPE", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER",
        "CMAKE_CXX_COMPILER_LAUNCHER", "CMAKE_CUDA_COMPILER_LAUNCHER", "TELA_VOLTA_CUTLASS_ROOT", "TELA_VOLTA_FMHA_ROOT"]
record = {"host": platform.node(), "platform": platform.platform(),
          "compiler": run(["g++-14", "--version"]), "cuda": run(["/usr/local/cuda-12.9/bin/nvcc", "--version"]),
          "cmake": run(["cmake", "--version"]),
          "cmake_cache": [line for line in cache if line.split(":")[0] in keys],
          "binaries": identities, "dependencies": dependencies, "c_api_exports_equal": True,
          "c_api_exports": exports[0], "baseline_and_candidate_abi_version": 5}
(work / "logs/provenance.json").write_text(json.dumps(record, indent=2) + "\n")
print("binary identities, pinned clean dependencies and C ABI exports: PASS")
