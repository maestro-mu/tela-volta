"""Replay current Dense, original controls and unmasked limit cases."""
import audit_gpu as a
import numpy as np

def dense():
    report = []
    for c in a.manifest:
        name, n, v, base = (c[k] for k in ("name","n","sparse","base"))
        if c.get("stats") or "-" not in name:
            continue
        root = a.D/"data"/name
        assert a.replay([(root,"dense","normal",name)])[name] == (0,0)
        y, ls = a.read(name,n,1)
        old = np.fromfile(root/"dense","f4")
        a.t.bits(y[:,0], old[:n*128].reshape(n,128))
        a.t.bits(ls[0], old[n*128:])
        logical = np.load(root/"logical.npy")[0]
        stream = a.t.o.layout(a.t.CASES[base][1])[0][logical]
        ids = a.t.sample_rows(base,stream,v)
        groups = {tag: stream[ids]==tag for tag in np.unique(stream[ids])}
        groups["pure_video"] = groups["video"] & (ids < v//64*64)
        groups["mixed_video"] = groups["video"] & (ids >= v//64*64)
        for tag, mask in groups.items():
            idx = ids[mask]
            ref = a.t.reference(f"{name}.0.{tag}.dense_oracle")
            stats = a.t.evaluate(y[idx,0],ls[0,idx],ref)
            assert stats["new"]=="pass", (name,tag)
            report.append(dict(case="rb_"+name,tag=tag,**stats))
    assert len(report)==216
    a.save("dense",report)
    print("Dense both buffers bitwise equal, FP64 216/216")


def controls():
    out = []
    for src in ["attention","limits"]:
        for row in a.records(a.F/"public"/(src+".csv")):
            name, mode = row["case"], row["mode"]
            if row.get("path")=="A":
                continue
            m = "dense" if row["variant"]=="dense" else mode
            root = a.F/"data"/name
            assert a.replay([(root,m,"normal",name)])[name]==(0,0)
            y, ls = a.read(name,129,1)
            if m=="dense":
                ref = a.t.o.dense(*a.t.controls.fixture(name).astype(float))[::3]
            elif src=="attention":
                ref = a.t.reference("control."+name+"."+m)
            else:
                ref = a.t.reference(name+".D."+m)
            stats = a.t.evaluate(y[:,0],ls[0],ref)
            assert stats["new"]==row["new"], (name,m,stats)
            out.append(dict(case=name,mode=m,**stats))
    assert len(out)==22
    a.save("controls",out)
    print("6 Dense + 12 k15 controls, 4 unmasked limits unchanged")


controls()
dense()
