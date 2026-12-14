"""Check GPU bytes on sweet. Export only aggregate metrics per head and stratum."""
import csv
import json

import sys
from pathlib import Path

import numpy as np
import oracle as o
from compare import grouped, measure, sample_rows
from compare_scaled import OLD_REAL, bits, read_gpu, rounding
from diagnostics import errors
from fixtures_scaled import CASES, DATA, TARGETS, open_array


records = json.loads(Path("manifest.json").read_text())
batch = sys.argv[1]
files = []


def writer(name, columns):
    f = open(f"{batch}-{name}.csv","w",newline="")
    files.append(f)
    w = csv.writer(f,lineterminator="\n")
    w.writerow(columns.split())
    return w.writerow


stats = writer("stats","case head item rel absolute peak minimum maximum")
selection = writer("selection","case head mode queries sparse keep selected structural changed swaps "
                   "jaccard min_gap max_changed_gap mass_delta mass_max float_swaps")
anchor = writer("anchor","case head direct_stable gpu_stable bias_min upper_excess one_row "
                "mass_error weighted_v operand_mass_error operand_weighted_v ks_diff half_k_diff half_v_diff")
attention = writer("attention","case head tag rows step rel cos absolute peak lse status")
quality = writer("quality","case tag rows cpu_rel gpu_stats_rel gpu_out_rel cpu_mass gpu_mass")
loss = writer("loss","case q_abs k_abs v_relative v_zero v_abs sv_relative sv_zero sv_abs "
              "ks_abs exact_p16 summary_p16 both_p16 gpu residual")
coverage = writer("coverage","case rows heads checked padding fast semantic")


def check_selection(root, name, head, h, mode, reference, alt, sparse, q,k, ids):
    t = len(reference)
    sink = sparse//64
    keep = sink if mode == "all" else max(0,min(sink-1,max(1,round(float(np.float32(int(mode[1:])/100))*sink))))

    def fetch(key,dtype,width):
        return open_array(root/f"D.{mode}.normal.{key}",dtype,(h,t,width))[head]

    score = fetch("scores","f4",t)
    exact = o.select(reference,sink,keep)
    same = o.select(score,sink,keep)
    counts = fetch("count","i4",1).ravel()
    packed = fetch("ids","i4",t)
    mask = np.zeros_like(same)
    bits(counts,same.sum(1).astype("i4"))
    # A different order, out-of-range key or duplicate fails before use.
    valid = np.arange(t) < counts[:,None]
    bits(packed[valid],np.nonzero(same)[1].astype("i4"))
    mask[np.nonzero(valid)[0],packed[valid]] = True
    bits(mask,same)
    bits(fetch("bits","u4",(t+31)//32),o.complement_words(mask))
    o.complement(mask)
    if (root/mode).exists():
        bits(exact,open_array(root/mode,"?",(h,t,t))[head])
    swapped = (exact & ~mask).sum(1)
    changed = swapped > 0
    gap = np.zeros(t)
    if 0 < keep < sink:
        ranked = np.sort(reference[:sink,:sink],axis=1)
        gap[:sink] = ranked[:,-keep]-ranked[:,-keep-1]
    j = (exact & mask).sum(1)/(exact | mask).sum(1)
    logits = q[ids] @ k.T/np.sqrt(128)
    w = np.exp(logits-logits.max(1,keepdims=True))
    mass = np.add.reduceat(w,np.arange(0,len(k),64),axis=1)/w.sum(1,keepdims=True)
    old, new = [(mass*m[ids//64]).sum(1) for m in (exact,mask)]
    fp32 = o.select(alt,sink,keep)
    selection([name,head,mode,t,sink,keep,mask.sum(),0,changed.sum(),swapped.sum(),
               j[:sink].mean() if sink else 1,gap[:sink].min(initial=np.inf) if sink else 0,
               gap[changed].max(initial=0),(new-old).mean(),abs(new-old).max(),(exact & ~fp32).sum()])
    return exact,mask,old,new,score


def check(c):
    name,n,h,sparse,base = [c[k] for k in ("name","n","h","sparse","base")]
    real = "-" in name
    root = DATA/name
    t = (n+63)//64
    width = (t+15)//16*16
    mode = "p20" if sparse >= 128 else "all"
    prefix = f"D.{mode}.normal."
    only = c.get("stats",False)

    def get(key,dtype,*shape):
        return open_array(root/(prefix+key),dtype,shape)

    fp = open_array(root/"fp","f4",(3,n,h,128))
    logical = np.load(root/"logical.npy")
    if base:
        tags,engine,_,length = o.layout(CASES[base][1])
        o.require(length == sparse,"sparse length")
    else:
        tags,engine = np.repeat("video",n),np.arange(n)
    means,pool = [get(key,"f8",h,t,128) for key in ("means","pool")]
    a = get("anchor","f8",h,128)
    raw = get("raw","f8",2,h,width,128)
    bias = get("offset","f8",h,width)
    if not only:
        actual = get("actual","f2",3,t*64,h,128)
        ex = get("shifts","i4",2*n*h+h)
        owners = get("owners","u4",2,h)
        kv = get("kv","f2",2,h,width,128)
        ks = get("ks","i4",h,width)
        b32 = get("bias","f4",h,width)
        o.require(not (actual[:,n:].any() or kv[:,:,t:].any() or ks[:,t:].any() or b32[:,t:].any()),"padding")
        out,ls = read_gpu(root,"D."+mode,n,h,t)
        o.require(np.isfinite(out).all() and np.isfinite(ls).all(),"finite all")
        coverage([name,n,h,n*h,(t*64-n)*h,(owners[0]==t).sum(),(owners[1]==t).sum()])
    for head in range(h):
        def compare(key,got,ref):
            got = got.astype(float)
            o.require(np.isfinite(got).all(),key)
            diff = got-ref
            norm = np.linalg.norm(ref)
            stats([name,head,key,np.linalg.norm(diff)/norm if norm else None,
                   abs(diff).max(),abs(ref).max(),got.min(),got.max()])

        x = np.ascontiguousarray(fp[:,:,head])
        q,k,v = x.astype(float)
        ref_a,scores = o.routing(q,k,sparse)
        sk,sv,direct,_ = s64 = o.summarize(ref_a,k,v)
        gk,gv = raw[:,head,:t]
        gb = bias[head,:t]
        z = k @ ref_a/np.sqrt(128)
        first = np.arange(0,n,64)
        lengths = np.minimum(n-first,64)
        block = np.arange(n)//64
        peak = np.maximum.reduceat(z,first)
        w = np.exp(z-peak[block])
        den = np.add.reduceat(w,first)
        stable = np.log(den)+np.add.reduceat(w*(peak[block]-z),first)/den
        for key,y,ref in [("centroid",means[head],o.means(q)),("pool",pool[head],o.means(k)),
                          ("anchor",a[head],ref_a),("K",gk,sk),("V",gv,sv),
                          ("bias",gb,stable),("bias_direct",gb,direct)]:
            compare(key,y,ref)

        def conservation(y,value,b):
            # Center against a maximizing K before the dot. Even 2^64-common logits are safe.
            index = np.minimum(first[:,None]+np.arange(64),n-1)
            pivot = first+np.argmax(z[index],axis=1)
            delta = (y-k[pivot]) @ ref_a/np.sqrt(128)+b-np.log(den)
            return abs(np.expm1(delta)).max(),abs(np.exp(delta[:,None])*value-sv).max()

        pre = conservation(gk,gv,gb)
        metrics = [name,head,abs(direct-stable).max(),abs(gb-stable).max(),gb.min(),
                   (gb-np.log(lengths)).max(),abs(gb[lengths==1]).max(initial=0),*pre]
        if only:
            anchor(metrics+[None]*5)
            continue
        restored = []
        for i in range(3):
            half,shift,_ = o.operand(x[i],i != 2)
            got_exp = ex[i*n*h+head:(i+1)*n*h:h,None]
            bits(actual[i,:n,head],half)
            bits(got_exp,shift.astype("i4"))
            restored.append(np.ldexp(half.astype(float),got_exp))
        ev = got_exp
        semantic = int(ex[head:2*n*h:h].any())
        o.require(owners[semantic,head]==t and owners[1-semantic,head]==0,"mixed dispatch")
        kh,es,_ = o.operand(gk,True)
        vh = np.ldexp(gv,-ev).astype("f2")
        bits(ks[head,:t],es.ravel().astype("i4"))
        bits(kv[0,head,:t],kh)
        bits(kv[1,head,:t],vh)
        bits(b32[head,:t],gb.astype("f4"))
        operand = (np.ldexp(kh.astype(float),es),np.ldexp(vh.astype(float),ev),b32[head,:t].astype(float),None)
        if name == "ks_only":
            o.require(not semantic and not ev.any() and np.count_nonzero(es)==2,"KS-only")
        cpu_k,cpu_e,_ = o.operand(sk,True)
        anchor(metrics+[*conservation(*operand[:3]),(es!=cpu_e).sum(),(kh!=cpu_k).sum(),
                        (vh!=np.ldexp(sv,-ev).astype("f2")).sum()])
        for key,y,ref in zip(("Kh","Vh","bias32"),operand,(gk,gv,gb)):
            compare(key,y,ref)
        stream = tags[logical[head]]
        ids = sample_rows(base,stream,sparse)
        if real:
            target = TARGETS.index(tuple(map(int,name.split("-"))))
            o.require(OLD_REAL[target]["sample"] == ids.tolist(),"stratification")
        alt = get("float","f4",h,t,t)[head]
        args = (root,name,head,h)
        exact,mask,old,new,score = check_selection(*args,mode,scores,alt,sparse,q,k,ids)
        for other in ("p10","p50","all"):
            if other != mode and (root/f"D.{other}.normal.scores").exists():
                check_selection(*args,other,scores,alt,sparse,q,k,ids)
        compare("score",score,scores)
        compare("float",alt,scores)
        compare("rounded",score,scores.astype("f4").astype(float))
        inv = np.argsort(engine[logical[head]])
        dense = o.dense(q[ids],k[inv],v[inv])[::3]
        groups = {tag:stream[ids]==tag for tag in np.unique(stream[ids])}
        if real:
            groups["pure_video"] = groups["video"] & (ids < sparse//64*64)
            groups["mixed_video"] = groups["video"] & (ids >= sparse//64*64)
            o.require([groups[g].sum() for g in ("video","pure_video","mixed_video")] == [9,7,2],"video")

        def evaluate(step,result,ref,gate=False):
            for tag,g in groups.items():
                m = measure(result[0][g],ref[0][g],result[1][g],ref[1][g])
                status = ("pass" if m[-1] else "fail") if gate else "observe"
                attention([name,head,tag,g.sum(),step,*m[:-1],status])

        def spark(data,selection,reps):
            return grouped(*data,ids,selection,o.spark,~selection,reps)

        got = out[ids,head],ls[head,ids]
        ref = spark(restored,mask,operand)
        evaluate("D_oracle",got,ref,True)
        original = spark((q,k,v),exact,s64)
        routed = original if np.array_equal(exact,mask) else spark((q,k,v),mask,s64)
        generated = spark((q,k,v),mask,(gk,gv,gb,None))
        evaluate("route",routed,original)
        evaluate("summary",generated,routed)
        evaluate("operand",ref,spark(restored,mask,(gk,gv,gb,None)))
        if real:
            def samples(path,m="p20"):
                y,z = read_gpu(root,path+"."+m,n,h,t)
                return y[ids,head],z[head,ids]
            cpu = samples("A")
            evaluate("B_A",samples("B"),cpu)
            evaluate("C_A",samples("C"),cpu)
            evaluate("D_A",got,cpu)
            full = o.dense(restored[0][ids],*restored[1:])[::3]
            evaluate("all_oracle",samples("D","all"),full,True)
            y = np.fromfile(root/"dense","f4")
            evaluate("dense_oracle",(y[:n*128].reshape(n,128)[ids],y[n*128:][ids]),full,True)
            for tag,g in groups.items():
                rel = [measure(y[0][g],dense[0][g])[0] for y in (original,generated,got)]
                quality([name,tag,g.sum(),*rel,old[g].mean(),new[g].mean()])
            terms = rounding(*restored,operand,mask,ids,ref,got)
            loss([name,abs(q-restored[0]).max(),abs(k-restored[1]).max(),
                  *errors(v,restored[2]),*errors(gv,operand[1]),abs(gk-operand[0]).max(),
                  *np.sqrt(np.array(terms[1:])/terms[0])])
    print(name,flush=True)


for case in records:
    if ("-" in case["name"]) == (batch == "real"):
        check(case)
for f in files:
    f.close()
