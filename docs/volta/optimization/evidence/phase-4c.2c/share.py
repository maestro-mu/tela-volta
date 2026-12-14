"""Generate a private translation-unit include from pinned, unmodified source blocks."""
from pathlib import Path
import hashlib
import sys

root = Path(sys.argv[1])
compat = root/"native/src/kernels/attn/compat"
prev = root/"docs/volta/optimization/evidence/phase-4c.2b"


def pinned(path, blob):
    data = path.read_bytes()
    if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() != blob:
        raise ValueError(path)
    return data.decode()


def section(src, start, end):
    left = src.index(start)
    return src[left:src.index(end, left)]


prep = pinned(compat/"prepare.cu", "3b558e0869b61cd07d102bad1853fbb84e2a8612")
leaf = pinned(compat/"leaf.cu", "8823d63346a50ac97a7f686037e6aea35ddd38ac")
bench = pinned(prev/"l0.cu", "c9eee4c38ba5a575ee0ed77fe0a3edd45d7cf622")
Path("shared.inc").write_text(
    "namespace tela::attn::compat {\n"+
    section(prep, "__device__ int exponent", "template<class T>\n__global__ void check_output")+
    section(prep, "template<class T>\n__global__ void finish", "void event(")+
    section(leaf, "using General =", "__global__ __launch_bounds__(128, 1) void full(")+
    "}\n"+
    section(bench, "namespace {", "__global__ __launch_bounds__")+
    section(bench, "template<class T>\nstd::vector<T> read_exact", "void run(")+
    "}\n")
