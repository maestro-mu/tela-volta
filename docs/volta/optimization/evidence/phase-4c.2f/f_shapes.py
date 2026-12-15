from pathlib import Path
import numpy as np
import shutil

n, h, s = 30950, 56, 30240
base = Path("data/bench")
for name in ("mixed", "few", "scaled"):
    dst = Path("data")/("f_"+name)
    dst.mkdir()
    for f in ("table", "description"):
        shutil.copyfile(base/f, dst/f)
    shutil.copyfile(base/"fp", dst/"fp")
    a = np.memmap(dst/"fp", "f4", "r+", shape=(3,n,h,128))
    step = 2 if name == "mixed" else 1
    stride = 1 if name == "scaled" else 8192
    a[0, ::stride, ::step] *= 2.**-25
    a[1, 1::stride, ::step] *= 2.**-25
    a[2, :, ::step] *= 2.**16
    a.flush()
    del a
