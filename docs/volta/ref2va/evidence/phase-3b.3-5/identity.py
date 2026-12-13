"""Verify the same-directory cb5415e build snapshot against the SM70 candidate and saved history."""
import hashlib
import json
from pathlib import Path
import subprocess

def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run(*args):
    return subprocess.check_output(args, text=True).strip()

def objects(root):
    return {str(p.relative_to(root)): sha(p) for p in (root/"CMakeFiles").glob("*.dir/**/*.o")}

old, new = Path("pre-build"), Path("build-sm70")
deps = {}
for name in ["1cat", "cutlass"]:
    d = Path.home()/("tela-phase2c-"+name)
    assert not run("git","-C",d,"status","--porcelain","--untracked-files=all")
    deps[name] = run("git","-C",d,"rev-parse","HEAD")
for line in Path("source.sha256").read_text().splitlines():
    h, file = line.split("  ")
    assert sha(Path("source")/file)==h
a, b = objects(old), objects(new)
assert len(a)==92
assert not [k for k in a if a[k] != b[k]]
common_hash = hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
added = {k: b[k] for k in sorted(b.keys()-a.keys()) if "/tela" in k}
assert len(added)==4
fixed = {}
for name in ["tela","libtela.so","test_volta_ref2va_request","decode"]:
    final = new/name if name!="decode" else Path("connection/decode")
    assert sha(old/name)==sha(final)
    symbols = run("nm","-C",final)
    assert "tela::vae::Encoder::" not in symbols and "tela::conv::convolve(" not in symbols
    fixed[name]=sha(final)
modern = {k:sha(Path("modern")/k) for k in Path("modern-objects").read_text().splitlines()}
assert len(modern)==8
encoder = next(Path("modern")/s for s in modern if s.endswith("/video_vae_encode.cpp.o"))
references = [s.strip() for s in run("nm","-C",encoder).splitlines() if "U tela::conv::" in s]
assert len(references)==8 and not any("workspace" in s or "validate_stream" in s for s in references)
history = Path("logs/history.json")
assert sha(history) == sha(Path("docs/volta/ref2va/evidence/phase-3b.3-4/history.json"))
repeat = {}
for name in ("rgb","model"):
    items = {p.name:sha(p) for p in sorted((Path("traced")/name).iterdir())}
    assert len(items)==71
    for file,h in items.items():
        assert sha(Path("rechecked")/name/file)==h
    repeat[name] = hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
assert repeat["rgb"] == repeat["model"]
report = dict(base="cb5415ec6e0c1a85f01128ae2ab96a272dcde162", implementation="70ee7049ce7640c1eb7f07c55378424f108ab4e6",
              native_git_tree="474e8461ee1830007dee494607eb858c4071e7ae", source_manifest=sha(Path("source.sha256")),
              clean_dependencies=deps, toolchain=[run("g++-14","--version").splitlines()[0],
                  run("nvcc","--version").splitlines()[-2],run("cmake","--version").splitlines()[0]],
              matching_objects=len(a), matching_object_set_sha256=common_hash, added_production_objects=added,
              unchanged_binaries_no_encoder_symbols=fixed, history_identical_sha256=sha(history),
              candidate={p:sha(new/p) for p in ["libtela_volta_codecs.a","test_volta_video_encoder",
                        "test_volta_encoder_conv","test_kernels_conv_prepare"]},
              diagnostics={p:sha(Path("tmp")/p) for p in ["clocked","sanitized","local-check"]},
              modern_75_86_objects=modern, modern_external_conv_symbols=references,
              input_plus_34_on_two_tiles_and_latent=repeat)
print(json.dumps(report,indent=2))
