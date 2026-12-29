"""Offline checks for the published Phase 0C data. Python 3.10+, no GPU or third-party packages."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

if not __debug__:
    raise RuntimeError("checks require assertions")

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]/"scripts/volta/eros"
OLD = HERE.parent/"phase-4f.1c"
BASE = HERE.parent/"phase-0b-i16e"
CASES = ("mug_dense", "mug_spark_cache", "boat_dense")
METHODS = ("W8", "A", "I16E")
PLAN = [c+"_I16E_observed" for c in CASES]+[CASES[1]+"_"+m+"_normal" for m in ("W8","I16E")]


def load(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def table(path):
    with (HERE/path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=3e-11,abs_tol=1e-13), (a,b)


def identity():
    paths = {p.relative_to(HERE).as_posix():digest(p) for p in HERE.rglob("*")
             if p.is_file() and p.suffix in (".json",".csv",".sh",".py",".md")}
    sums = (HERE/"SHA256SUMS").read_text().splitlines()
    assert {k:v for v,k in (s.split("  ") for s in sums)}==paths and len(sums)==len(paths)
    audit = load("verification.json")
    assert audit["evidence"] == {k:v for k,v in paths.items() if k.endswith((".json",".csv")) and k!="verification.json"}
    for f,h in audit["scripts"].items():
        assert f==Path(f).name and digest(LAB/f)==h
    doc, build = load("inputs.json"), load("build.json")
    assert doc["base"]=="7012c2d35ff22e6970fe23322f8fa42b7dcdcdf2"
    assert doc["deps"]==load(BASE/"tests.json")["dependencies"]
    assert build["smoke"]==dict(exit=0,ordered_steps=8,bytes=160)
    for f in ("build/tela","build/libtela.so"):
        assert build["hashes"][f]==load(BASE/"tests.json")["binaries"][f]==doc["assets"][Path(f).name]
    split = load(OLD/"split.json")
    for f,h in split["expected_4e"].items():
        assert doc["assets"][f]==h
    assert doc["assets"]["volta_t2va.txt"]==split["inputs"]["volta_t2va.txt"]
    assert doc["models"]["I16E"]["sha256"]==load(BASE/"model.json")["sha256"]
    assert doc["models"]["A"]["sha256"]==load(OLD/"ledger.json")["checkpoint"]
    assert doc["models"]["B"]["sha256"]==load(HERE.parent/"phase-0b/model.json")["sha256"]
    for v in doc["models"].values():
        assert v["sha256"]==doc["assets"][Path(v["path"]).name]
    for c in CASES:
        commands = doc["commands"][c]
        a = commands["A"]
        expected = {"--knots":split["knots"],"--cfg":"1","--sampler":"lcm","--shift":"12/3",
                    "--seed":"702026" if c==CASES[2] else "703033","--size":"640x1152","--frames":"141",
                    "--spark":"on" if c==CASES[1] else "off","--cuda-graph":"off","--audio":"generate",
                    "--lora":"none","--reuse":"off","--encode-cache":"off"}
        if c==CASES[1]:
            expected.update({"--spark-reblock-reuse":"on","--spark-warmup":"0.2","--spark-topk":"0.2",
                             "--spark-min-rows":"12288","--spark-tau":"1"})
        assert all(a[a.index(k)+1]==v for k,v in expected.items())
        assert ("--ref" in a)==(c!=CASES[2]) and "text=int8" in a and "vae-video-dec=fp16" in a
        for m,cmd in commands.items():
            want = list(a)
            want[2] = doc["models"][m]["path"]
            if m=="W8":
                want[want.index("dit=w4a16")]="dit=int8"
            assert cmd==want
    test = load("detector.json")
    assert test["detector_sha256"]==audit["scripts"]["i16e_stripes.py"]
    assert load("regions.json")["source"]==audit["scripts"]["i16e_full_regions.py"]
    assert test["expected_recovered"]=={str(x):list(range(lo,hi)) for first,end,lo,hi in
        [(101,104,2,8),(330,339,1,5),(500,502,0,10)] for x in range(first,end)}
    assert test["thresholds"]==dict(frame=3,local=12,steam=24) and test["ratio"]==.6
    assert test["moving_step_full"]==test["rectangle_full"]==test["blank"]==0
    assert test["rectangle_local"] and test["zigzag_local"]
    return doc, audit


def warning_keys():
    yield -1,-1,"condition",0
    for s in range(-1,8):
        for b in range(2 if s<0 else 50):
            for op in ("qkv","attention","out"):
                yield s,b,op,0
            for ch in range(1 if s<0 else 8):
                for op in ("fc1","fc2"):
                    yield s,b,op,ch


def warnings(c,metrics):
    old = {(int(r["step"]),int(r["block"]),r["operation"],int(r["chunk"])):(int(r["w8"]),int(r["w4"]))
           for r in table(OLD/(c+"-warnings.csv"))}
    rows = table(c+"/warnings.csv")
    assert len(rows)==7611
    masks = dict.fromkeys(METHODS,0)
    changes = {d+"_"+m:Counter() for m in METHODS[:2] for d in ("added","removed")}
    for r,(s,b,op,ch) in zip(rows,warning_keys(),strict=True):
        assert (int(r["step"]),int(r["block"]),r["operation"],int(r["chunk"]),int(r["fatal"]))==(s,b,op,ch,0)
        assert (int(r["W8"]),int(r["A"]))==old.pop((s,b,op,ch),(0,0))
        for m in METHODS:
            masks[m] |= int(r[m])
            saved = metrics["controls"][m]
            if s<0:
                assert masks[m] & ~int(saved["metrics"]["refiner"])==0
            elif b==49 and op=="fc2" and ch==7:
                assert saved["steps"][s]==[s,0,0,0,masks[m]]
        for k,counts in changes.items():
            d,m = k.split("_")
            i,o = int(r["I16E"]),int(r[m])
            assert int(r[k])==(i & ~o if d=="added" else o & ~i)
            if int(r[k]):
                counts[op]+=1
    assert not old and metrics["changes"]=={k:dict(v) for k,v in changes.items()}
    for m in METHODS:
        rec = metrics["warnings"][m]
        assert masks[m]==rec["mask"] and rec["occurrences"]==sum(bool(int(r[m])) for r in rows)
        assert rec["by_operation"]==dict(Counter(r["operation"] for r in rows if int(r[m])))
        assert rec["bit_counts"]=={str(1<<j):sum(bool(int(r[m]) & (1<<j)) for r in rows) for j in range(8)}
        fc = [(int(r["step"]),int(r["block"]),int(r["chunk"]),int(r[m]))
              for r in rows if r["operation"]=="fc2" and r["step"]!="-1"]
        assert rec["fc2_main"]==[[s,b,h] for s,b,h,v in fc if v & 2]
        assert rec["fc2_watch"]=={str(k):[v for s,b,_,v in fc if s==0 and b==k] for k in (13,36)}
    return not changes["added_W8"]


def quality(c,doc):
    m = load(c+"/metrics.json")
    ctrl = m["controls"]
    for method,k in (("W8","w8"),("A","w4")):
        assert ctrl[method]==load(OLD/(c+"-stats.json"))[k]
        assert ctrl[method]["post"]==doc["controls"][c][method]["post"]
    fresh = load(c+"_I16E_observed.json")
    assert ctrl["I16E"]==fresh["stats"] and fresh["files"]["post.f32"]==fresh["stats"]["post"]
    for q in ctrl.values():
        assert len(q["inputs"])==21 and q["inputs"]==ctrl["W8"]["inputs"]
        assert [int(q["inputs"][n][1]) for n in (15,16,18,19,20)]==[2903040,15040,2903040,15040,9]
        st = q["metrics"]
        assert st["rows"]==(30801 if c==CASES[2] else 30950)
        assert st["forwards"]==8 and st["audio_scale"]==4 and st["ring_bytes"]==0
        assert st["spark_hits"]==st["spark_misses"]==(150 if c==CASES[1] else 0)
    clean = warnings(c,m)
    rows = table(c+"/latent.csv")
    old = table(OLD/(c+"-latent.csv"))
    assert len(rows)==32 and len(old)==16
    for j,r in enumerate(rows):
        kind = ("video","audio")[j//2%2]
        method = METHODS[1+j%2]
        assert (r["case"],r["method"],r["modality"],int(r["step"]))==(c,method,kind,j//4)
        a,b,d,dot = (float(r[k]) for k in ("sum_sq","ref_sq","diff_sq","dot"))
        assert a>0 and b>0 and d>=0 and 0<=int(r["peak"])<(15040 if kind=="audio" else 2903040)
        close(a+b,d+2*dot)
        close(r["rel"],(d/b)**.5)
        close(r["cos"],dot/(a*b)**.5)
        close(r["rms_ratio"],(a/b)**.5)
        close(r["decoded_scale_max"],float(r["maximum"])/(4 if kind=="audio" else 1))
        close(r["ref_sq"],rows[j-j%2]["ref_sq"])
        close(r["improvement_pct"],100*(1-float(r["rel"])/float(rows[j-j%2]["rel"])))
        if method=="A":
            for k in ("cos","rel","rms_ratio","maximum"):
                close(r[k],old[j//2][k])
        elif j>=28:
            summary = m["final"][kind]
            assert all(str(summary[k])==v for k,v in r.items())
            gates = dict(relative=summary["rel"]<=.05, cosine=summary["cos"]>=.998,
                         rms=.98<=summary["rms_ratio"]<=1.02, no_new_warning=clean)
            assert gates==summary["gates"] and all(gates.values())==summary["passed"]
            print(c,kind,round(summary["rel"],6),round(summary["improvement_pct"],2),gates)

def screen(c,methods):
    rows = table(c+"/stripes.csv")
    peaks = load(c+"/peaks.json")
    profiles = load("verification.json")["profiles"][c]
    for m in methods:
        full = peaks[m]["frame"]
        profile = profiles[m]
        assert profile["signed_peak"]==full["value"] and profile["x_range"]==[0,640]
        if full["qualifying_frames"]:
            assert (profile["t"],profile["x"])==(full["t"],full["x"])
            assert len(profile["bins_96px"])==12 and profile["frames"]<=full["peak_occurrences"]
    thresholds = load("detector.json")["thresholds"]
    bins = {(m,k):{} for m in methods for k in thresholds}
    for r in rows:
        k,v,x,t = r["kind"],float(r["value"]),int(r["x"]),int(r["peak_frame"])
        assert r["case"]==c and abs(v)>=thresholds[k] and .6<=float(r["support"])<=1
        assert int(r["gap"]) in (2,5,12,24) and r["channel"] in ("Y","R-G","B-G")
        assert 0<=int(r["x0"])<=x<=int(r["x1"])<640
        assert int(r["width"])==int(r["x1"])-int(r["x0"])+1
        assert 0<=int(r["y0"])<int(r["y1_exclusive"])<=1152
        intervals = [tuple(map(int,s.split("-"))) for s in r["periods"].split()]
        assert all(0<=l<=h<141 for l,h in intervals)
        assert all(a[1]+1<b[0] for a,b in zip(intervals,intervals[1:]))
        active = {f for l,h in intervals for f in range(l,h+1)}
        assert t in active and len(active)==int(r["frames"])
        close(len(active)/141,r["rate"])
        assert max(h-l+1 for l,h in intervals)==int(r["longest"])
        column = bins[r["method"],k].setdefault(x,{})
        assert (v>0) not in column
        column[v>0] = (active,t,v)
    for (m,k),cols in bins.items():
        peak = peaks[m][k]
        frames = {}
        for x,events in cols.items():
            combined = set()
            for active,t,v in events.values():
                assert not combined.intersection(active) and abs(v)<=abs(peak["value"])
                combined.update(active)
            frames[x] = combined
        assert len(cols)==peak["qualifying_columns"]
        assert len(set().union(*frames.values()))==peak["qualifying_frames"]
        if cols:
            x = peak["x"]
            assert len(frames[x])==peak["peak_occurrences"]
            assert cols[x][peak["value"]>0][1:]==(peak["t"],peak["value"])
        else:
            assert abs(peak["value"])<thresholds[k]
    if c.startswith("mug"):
        strokes = table(c+"/strokes.csv")
        areas = load("regions.json")
        for m in methods:
            q = load(c+"/regions.json") if m=="I16E" else areas["old"][c][m]
            for area,(lo,hi) in zip(q["waves"],areas["waves"],strict=True):
                frames = {int(r["frame"]) for r in strokes if r["method"]==m and lo<=int(r["x"])<hi
                          and int(r["y0"])<490 and int(r["y1"])>=350}
                assert area["x_range"]==[lo,hi] and len(frames)==area["frames"]
                assert frames=={t for l,h in area["runs"] for t in range(l,h+1)}
                assert area["longest"]==max((h-l+1 for l,h in area["runs"]),default=0)
                close(area["rate"],len(frames)/141)


def media(c,doc):
    originals = load("old_decode.json")[c]
    items = load(c+"/media.json")
    review = load(c+"/review.json")
    methods = ["W8","A","B","I16E"] if c==CASES[1] else list(METHODS)
    assert list(items)==review["order"]==methods
    assert {"compare_silent.mp4","same_gain.wav","compare_silent.json"}<=review["files"].keys()
    assert all(f"frame_{t:03}.png" in review["files"] for t in range(0,141,35))
    for m,a in items.items():
        meta = load(c+"_I16E_observed.json")["media"] if m=="I16E" else originals[m]
        assert (a["video"],a["width"],a["height"],a["fps"],a["audio"],a["rate"])==("h264",640,1152,24,"aac",32000)
        assert a["pts_count"]==[141,184] and a["samples"]==188416 and len(a["channels"])==2
        assert a["start"]==[0,0] and a["duration"]==[5.875]*2 and a["start_delta_ms"]==a["end_delta_ms"]==0
        close(a["pcm_end_delta_ms"],13)
        assert all(a[k]==meta[k] for k in ("sha256","pcm","rgb","samples"))
        if m!="I16E":
            assert doc["controls"][c][m]["sha256"]==a["sha256"]
        if c==CASES[1] and m in ("W8","I16E"):
            normal = load(c+"_"+m+"_normal.json")
            assert all(a["regular_match"][k] for k in ("rgb","pcm","pts"))
            assert all(a[k]==normal["media"][k] for k in ("rgb","pcm"))
            assert (a["sha256"]==normal["sha256"])==a["regular_match"]["sha256"]
            assert review["inputs"][m]==normal["path"]
        else:
            assert review["inputs"][m]==a["path"]
        for j,v in enumerate(a["channels"]):
            close(v["rms"],meta["rms"][j])
            close(v["db_w8"],20*math.log10(v["rms"]/items["W8"]["channels"][j]["rms"]))
            assert 0<=v["first100"]<=v["peak"] and not set(v["silent"]).intersection(v["low"])
        assert sum(v["clips"] for v in a["channels"])==meta["clips"]
        close(max(v["peak"] for v in a["channels"]),meta["peak"])
    screen(c,methods)


def performance(doc,audit):
    result = load("resources.json")
    last = 0
    for name,r,check in zip(PLAN,result["runs"],audit["runs"],strict=True):
        record = load(name+".json")
        wall,start = r["wall"],record["started"]
        assert start["tag"]==name==check["tag"]==r["name"] and start["free"]>=start["required"]
        assert check["confirmed_sha"]==digest(HERE/(name+".json")) and check["ended"]["exit"]==0
        c = next(k for k in CASES if name.startswith(k+"_"))
        method = "W8" if "_W8_" in name else "I16E"
        binary = "observed/tela" if name.endswith("observed") else "build/tela"
        assert start["binary"]==load("build.json")["hashes"][binary]
        assert start["command"]==[binary,*doc["commands"][c][method],record["path"]]
        assert start["driver_sha"]==audit["scripts"]["i16e_full.py"]
        assert record["wall"]==wall and wall["exit"]==wall["swap_kib"]==wall["leak_mib"]==0
        assert last<wall["begin_ns"]<wall["end_ns"]
        last = wall["end_ns"]
        close(wall["wall_s"],(last-wall["begin_ns"])*1e-9)
        assert 0<r["median_ms"]<=r["max_ms"] and 0<wall["process_mib"]<=wall["device_mib"]<=32768
        stages = r["stages"]
        if name.endswith("observed"):
            assert sum(s["samples"] for s in stages)==r["samples"]
            assert stages[0]["start_ns"]==wall["begin_ns"] and stages[-1]["end_ns"]==last
            assert all(s["end_ns"]==t["start_ns"] for s,t in zip(stages,stages[1:]))
            for k in ("process_mib","device_mib","rss_kib","swap_kib"):
                assert max(s[k] for s in stages if s["samples"])==wall[k]
            assert any(s["stage"]==r["peak_stage"] and s["process_mib"]==wall["process_mib"] for s in stages)
        else:
            assert not stages and r["peak_stage"] is None and start["capture"] is None
    w,i = [r["wall"] for r in result["runs"][-2:]]
    close(result["wall_ratio"],i["wall_s"]/w["wall_s"])
    close(result["denoise_ratio"],i["perf"]["denoise_ms"]/w["perf"]["denoise_ms"])
    for k in ("process","device"):
        close(result[k+"_saving_mib"],w[k+"_mib"]-i[k+"_mib"])
    assert result["weights_saving_bytes"]==20208156672-12067012608
    print("Normal wall ratio, process MiB saved",result["wall_ratio"],result["process_saving_mib"])


if __name__=="__main__":
    data, audit = identity()
    for case in CASES:
        quality(case,data)
        media(case,data)
    performance(data,audit)
    print("OK: 5 captures, 96 latent comparisons, 22,833 operation keys, 10 original screens.")
