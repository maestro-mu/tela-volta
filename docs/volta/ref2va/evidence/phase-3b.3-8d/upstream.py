"""Use local objects and a temporary object directory, leaving refs and the index untouched."""
import json
import os
import subprocess
import sys
import tempfile


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def changes(base, rev):
    return set(git("diff", "--no-renames", "--name-only", base, rev).splitlines())


def compare(rev, target):
    base = git("merge-base", rev, target)
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_OBJECT_DIRECTORY=tmp,
                   GIT_ALTERNATE_OBJECT_DIRECTORIES=git("rev-parse", "--path-format=absolute", "--git-path", "objects"))
        proc = subprocess.run(["git", "merge-tree", "--write-tree", "--name-only", rev, target],
                              stdout=subprocess.PIPE, text=True, env=env)
        if proc.returncode not in (0, 1):
            proc.check_returncode()
        conflicts = proc.stdout.split("\n\n")[0].splitlines()[1:]
    return dict(rev=rev, base=base, overlap=sorted(changes(base, rev) & changes(base, target)), conflicts=conflicts)


target = "f4f5c6826248d4812e9b5c1dc8a3da10e865e13b"
revs = ["6343e85c71520737e4aae600e4b2f82e639328f4", "84680f06f3e5b5ea6efcc2d6008bb9b4473067fd",
        git("rev-parse", sys.argv[1] + "^{commit}")]
print(json.dumps(dict(target=target, comparisons=[compare(rev, target) for rev in revs]), indent=2))
