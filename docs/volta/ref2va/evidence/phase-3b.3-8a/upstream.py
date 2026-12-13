"""Compare pinned endpoints without updating the index or any refs."""
import json
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


start = "6343e85c71520737e4aae600e4b2f82e639328f4"
old = "86971e180abe7de497b12c3e2086f2e1e2c603c0"
main = "f4f5c6826248d4812e9b5c1dc8a3da10e865e13b"
base = git("merge-base", start, main)


def files(a, b):
    return set(git("diff", "--name-only", "--no-renames", a, b).splitlines())


def conflicts(rev):
    result = subprocess.run(["git", "merge-tree", "--write-tree", "--name-only", start, rev],
                            text=True, stdout=subprocess.PIPE)
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.stdout.split("\n\n")[0].splitlines()[1:]


print(json.dumps({
    "fork": start, "merge_base": base, "prior_reference": old, "upstream_main": main,
    "commits_since_reference": git("log", "--format=%H %s", f"{old}..{main}").splitlines(),
    "changes_since_reference": sorted(files(old, main)),
    "overlap_from_base": sorted(files(base, start) & files(base, main)),
    "conflicts_prior_reference": conflicts(old), "conflicts_main": conflicts(main)
}, indent=2, ensure_ascii=False))
