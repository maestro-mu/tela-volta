"""Verify pinned Git objects locally. Run at the repository root."""
from hashlib import sha256
import json
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def patch(commit, paths):
    diff = subprocess.check_output(["git", "diff", commit + "^", commit, "--", *paths])
    return subprocess.check_output(["git", "patch-id", "--stable"], input=diff).decode().split()[0]


def rev(name):
    return git("rev-parse", name)


start, end = "51c7ede", "e9ae94e"
keys = [start, "12c579f", "857a995", "29465e3", "86971e1", "8054704", "f8aa354", "c57767b", "2a0d09a", "d608126", end]
data = dict(revisions={k: rev(k) for k in keys}, merge_base=git("merge-base", end, "86971e1"), patches={}, blobs={})
assert data["merge_base"] == rev("857a995")
assert git("rev-list", "--count", "29465e3..86971e1") == "14"
for pr, key, port in [(235, "8054704", "c57767b"), (285, "f8aa354", "2a0d09a")]:
    paths = git("diff", "--name-only", port + "^", port).splitlines()
    assert patch(key, paths) == patch(port, [])
    assert pr == 235 or patch(key, []) == patch(port, [])
    assert all(rev(key + suffix + ":" + p) == rev(port + suffix + ":" + p)
               for p in paths for suffix in ("^", ""))
    assert subprocess.run(["git", "merge-base", "--is-ancestor", key, end]).returncode == 1
    data["patches"][pr] = dict(port=rev(port), source=rev(key), parent=rev(key + "^"), paths=paths,
                               stable_patch_id=patch(port, []), upstream_is_ancestor=False)
    for p in paths + ["native/src/kernels/conv/prepare.cu", "native/src/kernels/common/launch.cuh"]:
        other = p.replace("/l0/kernels_conv_convolve", "/l1/kernels_conv_convolve")
        ids = {r: rev(r + ":" + (other if r == "86971e1" else p)) for r in [start, "29465e3", "86971e1", end]}
        assert ids[end] == ids["29465e3"]
        assert (ids[end] == ids["86971e1"]) == (not p.endswith("/launch.cuh"))
        data["blobs"][p] = ids
paths = git("diff", "--name-only", start, end, "--", "native").splitlines()
data["native_sha256"] = {p: sha256(subprocess.check_output(["git", "show", end + ":" + p])).hexdigest()
                         for p in paths}
print(json.dumps(data, indent=2))
