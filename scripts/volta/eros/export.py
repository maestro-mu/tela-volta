"""Export selected fields and logs only. Run inside the private directory on sweet."""
import json
import os
from pathlib import Path
import re
import sys

from inputs import public, sha, private

logs=Path("logs")
inputs={}
for line in Path("inputs.sha256").read_text().splitlines():
    key,name=line.split("  ",1)
    inputs[Path(name).name]=key
assert len(inputs)==3
with (public/"integrity.log").open("w") as f:
    for stage,path in (("before",Path("before.log")),("after",logs/"verified.log")):
        assert [Path(line).name for line in path.read_text().splitlines()]==[n+": OK" for n in inputs]
        for name,digest in inputs.items():
            print(stage,digest,name,"OK",file=f)
keys=("wall_s","peak_rss_mb","peak_vram_mb","peak_gpu_total_mb","peak_swap_mb","write_mb",
      "vram_leak_mb","exit_code","status","failures","orphan_pids","oom_killed")
request={}
for storage in ("int8","w4a16"):
    raw=json.loads((logs/f"request-{storage}.json").read_text())
    assert raw["passed"] and not raw["failures"] and len(raw["runs"])==2
    request[storage]=[{k:r[k] for k in keys if k in r} for r in raw["runs"]]
(public/"request.json").write_text(json.dumps(request,indent=2))

initial=("cpu-crlf","style-initial","oldtest","short-analysis","assemble","convert")
for name in (*initial,"cpu","gpu","memcheck","initcheck","synccheck","racecheck","block","trajectory",
             "layout","spills","style"):
    if name in initial and not (logs/(name+".log")).exists():
        continue
    lines=(logs/(name+".log")).read_text().splitlines()
    output=[]
    for line in lines:
        if name=="convert" and not re.match(r"^(?:[0-3]|199) blocks\.|^exit |^idle |^locked ",line):
            continue
        if name=="convert" and line.startswith("locked "):
            output.append("locked convert.py"+line.split("convert.py",1)[1])
            continue
        if line.startswith("locked "):
            continue
        line=line.replace(str(Path.cwd()),"$WORK").replace(str(Path.home()),"$HOME")
        assert "/home/" not in line
        output.append(line)
    (public/(name+".log")).write_text("\n".join(output)+"\n")

review=Path(os.environ["REVIEW"])
catalog={}
index=[]
for path in sorted(review.rglob("*.mp4")):
    name=str(path.relative_to(review))
    key=sha(path)
    if key not in catalog:
        from media import inspect
        catalog[key]=inspect(path,paired=path.name.startswith("compare_"))
    index.append(dict(path=name,bytes=path.stat().st_size,sha256=key))
for path in sorted(private.glob("short_*_w?/short.mp4")):
    index.append(dict(path=str(path.relative_to(private)),bytes=path.stat().st_size,sha256=sha(path)))
from analysis import save
save("movies.csv",index)
(public/"decoded.json").write_text(json.dumps(catalog,indent=2))
scripts=Path(__file__).parent
with (public/"scripts.sha256").open("w") as f:
    for p in sorted(scripts.iterdir()):
        if p.suffix in (".py",".cpp",".h",".sh"):
            print(sha(p)," scripts/volta/eros/"+p.name,file=f)
for path in sorted(public.iterdir()):
    assert path.suffix in (".json",".csv",".sha256",".log")
    assert path.stat().st_size < 4*2**20
    text=path.read_text()
    assert not re.search(r"/home/|subject_definitions|-----BEGIN",text)
    if path.suffix==".json":
        json.loads(text,parse_constant=lambda value:sys.exit("nonfinite JSON"))
print(len(index),"indexed,",len(catalog),"distinct review MP4s")
