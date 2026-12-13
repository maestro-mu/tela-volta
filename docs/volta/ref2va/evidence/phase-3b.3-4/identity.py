"""Offline comparison on sweet. Run in the new build root after both builds."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

root = Path.cwd()
old = root.parent / "tela-phase3b3-3"
records = root / "docs/volta/ref2va/evidence/phase-3b.3-3"
build = root / "build-sm70"
baseline = root / "pre-build"
prior = old / "build-sm70"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compiles(directory):
    commands = json.loads((directory / "compile_commands.json").read_text())
    return {x["output"]: x["command"].replace(str(old) + "/", str(root) + "/") for x in commands}


def link(directory, target):
    return (directory / "CMakeFiles" / (target + ".dir") / "link.txt").read_text()


def hashes(name):
    data = json.loads((records / (name + ".json")).read_text())
    return {Path(x["path"]).name: x["sha256"] for x in data["binaries"]}


def binary_check():
    targets = {"tela-cli": "tela", "tela": "libtela.so", "test_volta_ref2va_request": "test_volta_ref2va_request"}
    archives = sorted(file.name for file in baseline.glob("lib*.a"))
    assert archives and "libtela_volta_encoder_check.a" not in archives
    owners = list(targets) + [name[3:-2] for name in archives]
    commands = compiles(build)
    inputs = {x for x in commands if x.split("/")[1][:-4] in owners}
    assert inputs
    dependencies = set()
    for directory in (prior, baseline):
        original = compiles(directory)
        assert inputs == {x for x in original if x.split("/")[1][:-4] in owners}
        assert all(commands[x] == original[x] for x in inputs)
        for target in owners:
            assert link(build, target) == link(directory, target).replace(str(old) + "/", str(root) + "/")
    for obj in inputs:
        assert digest(build / obj) == digest(baseline / obj), obj
        for directory, source in [(build, root), (prior, old)]:
            dep = (directory / (obj + ".d")).read_text()
            deps = {Path(x).relative_to(source / "source") for x in dep.split()
                    if x.startswith(str(source / "source") + "/")}
            assert deps, obj
            dependencies.update(deps)
    for path in dependencies:
        assert digest(root / "source" / path) == digest(old / "source" / path), path
    for name in archives:
        assert digest(build / name) == digest(baseline / name)
    assert digest(build / "tela.map") == digest(prior / "tela.map")
    for name in owners:
        for path in (build / "CMakeFiles" / (name + ".dir")).glob("*.rsp"):
            earlier = prior / path.relative_to(build)
            assert path.read_text() == earlier.read_text().replace(str(old) + "/", str(root) + "/")

    result = {"same_build_path": {}, "relink_with_prior_inputs": {}, "same_objects": len(inputs),
              "same_source_dependencies": len(dependencies), "same_archives": archives,
              "link_and_compile_commands_match_after_root_mapping": owners}
    saved = hashes("provenance")
    measured = hashes("measurement-provenance")
    for target, name in targets.items():
        assert digest(build / name) == digest(baseline / name)
        result["same_build_path"][name] = digest(build / name)
        symbols = subprocess.check_output(["nm", "-C", str(build / name)], text=True)
        assert not re.search(r"tela::(conv::(convolve|prepare\(|stats\()|vae::Encoder::)", symbols)
        # Use the candidate link command with unchanged historical objects. Write only in the new root.
        args = [a for a in shlex.split(link(build, target)) if not a.startswith("-Wl,--dependency-file=")]
        args = [a.replace(r"\$ORIGIN", "$ORIGIN") for a in args]
        args = [str(prior / a) if a.endswith((".o", ".a")) else a for a in args]
        out = root / "tmp" / name
        args[args.index("-o") + 1] = str(out)
        subprocess.run(args, check=True, cwd=build)
        assert digest(out) == digest(prior / name) == saved[name], name
        result["relink_with_prior_inputs"][name] = digest(out)
    assert measured["tela"] == saved["tela"] and measured["libtela.so"] == saved["libtela.so"]
    name = "test_volta_ref2va_request"
    assert measured[name] == digest(old / (name + "-measured"))
    result["historical_request_before_test_only_change"] = measured[name]
    return result


def link_probe():
    args = [a for a in shlex.split(link(build, "test_volta_video_plan"))
            if not a.startswith("-Wl,--dependency-file=")]
    args[args.index("-o") + 1] = str(root / "tmp" / "forced-link")
    obj = "CMakeFiles/tela_volta_encoder_check.dir/src/models/h3/video_vae_encode.cpp.o"
    args.insert(args.index("libtela_volta_encoder_check.a"), obj)
    test = subprocess.run(args, cwd=build, stderr=subprocess.PIPE, text=True)
    (root / "logs/expected-link-failure.log").write_text(test.stderr)
    missing = sorted(set(re.findall(r"undefined reference to .([^(]+)\(", test.stderr)))
    assert test.returncode and missing == ["tela::conv::" + f for f in
                                          ("convolve", "prepare_weight", "weight_at", "weight_bytes")], missing
    return missing


report = binary_check()
report["forced_encoder_link_expected_missing"] = link_probe()
print(json.dumps(report, indent=2))
