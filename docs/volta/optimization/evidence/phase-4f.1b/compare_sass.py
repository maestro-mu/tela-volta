"""Compare SM70 A16 machine instructions in the measurement probe and the final test."""
import hashlib
import subprocess


def instructions(path):
    text = subprocess.check_output(["cuobjdump", "--dump-sass", path], text=True)
    result = {}
    for section in text.split("Function : ")[1:]:
        name = section.split()[0]
        if "compat2w4" not in name and "compat3a16" not in name:
            continue
        code = "\n".join(line.strip() for line in section.splitlines() if "/*" in line)
        assert code and name not in result
        result[name] = hashlib.sha256(code.encode()).hexdigest()
    return result


assert __debug__
src = instructions("probe.so")
dst = instructions("build/test_volta_w4a16")
assert src == dst and len(src) == 20 and sum("compat2w4" in k for k in src) == 7
for name, digest in sorted(src.items()):
    print(digest, name)
