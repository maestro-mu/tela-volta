"""All heads and all rows, synthetic FP32 input. Compare FP64 CPU membership separately."""
import os
import numpy as np
import tests as t
from compare_rb import replay
from compare_scaled import bits

root = t.DATA/"bench"
n,h,s = map(int,(root/"description").read_text().split())
assert (n,h,s) == (30950,56,30240)
os.environ.update(CACHE="off", PROJECTION="64")
row, = t.invoke("rb", ["bench p20 normal dump D 1"])
assert row["admission"] == row["warnings"] == "0"


def read(name, dtype, *shape):
    return np.memmap(root/name, dtype, "r", shape=shape)


table = read("table","i4",n)
assert np.array_equal(np.sort(table),np.arange(n))
e = read("map","i4",h,n)
inv = read("inverse","i4",h,n)
perm = read("perm","i4",h,s)
sample = read("sample","i4",s//64)
assert np.array_equal(sample,t.o.samples((1,1,s)))
norm = read("norm","f8",h,s)
scores = read("score","f8",10,h,s)
raw = read("fp","f4",3,n,h,128)
gather = read("gathered","f4",3,n,h,128)
y, lse = t.read_gpu(root,"D.p20",n,h,484)
engine_y = read("engine_y","f4",n,h,128)
engine_lse = read("engine_lse","f4",h,n)
half = read("D.p20.normal.actual","f2",3,484*64,h,128)
ex = read("D.p20.normal.shifts","i4",2*n*h+h)
g = read("gram","f8",h,128,128)
l = read("factor","f8",h,128,128)
ridge = read("ridge","f8",h)
answers = []
for j in range(h):
    ids = e[j]
    assert np.array_equal(np.sort(perm[j]),np.arange(s))
    assert np.array_equal(perm[j],replay(norm[j],scores[:,j]))
    assert np.array_equal(ids,np.r_[table[perm[j]],table[s:]])
    assert np.array_equal(inv[j,ids],np.arange(n))
    bits(gather[:,:,j],raw[:,ids,j])
    for i in range(3):
        v, shift, _ = t.o.operand(raw[i,:,j],i<2)
        bits(half[i,:n,j],v[ids])
        if i < 2:
            assert np.array_equal(shift[ids,0],ex[i*n*h+j:(i+1)*n*h:h])
        else:
            assert int(shift.item()) == ex[2*n*h+j]
    assert np.isfinite(y[:,j]).all() and np.isfinite(lse[j]).all()
    bits(y[:,j],engine_y[ids,j])
    bits(lse[j],engine_lse[j,ids])
    q = raw[0,table[sample],j].astype(float)
    q -= q.mean(0)
    gram = q.T @ q / len(q)
    assert np.allclose(gram,g[j],rtol=1.e-12,atol=1.e-12)
    v = max(1.e-6, .001*gram.trace()/128)
    assert abs(ridge[j]/v-1) < 1.e-11
    regular = gram+v*np.eye(128)
    residual = np.linalg.norm(regular-l[j]@l[j].T)/np.linalg.norm(regular)
    assert residual < 1.e-11
    ref = t.o.partition(raw[1,table[:s],j].astype(float) @ np.linalg.cholesky(regular))
    answers.append(dict(head=j,rows=n,structure_errors=0,residual=residual,
                        position_changes=int((perm[j]!=ref).sum()),
                        tile_changes=int((np.argsort(perm[j])//64!=np.argsort(ref)//64).sum())))
t.write(t.OUT/"full.csv",answers)
