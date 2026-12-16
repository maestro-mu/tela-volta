"""Hold allocated pages in a second process. Never run another workload in that process."""
import json
import subprocess as sp
import sys
import time
from inputs import public, private
from run import render, titles

gib = int(sys.argv[1])
mib = 1<<20
prefix=f"reserve{gib}"


def free():
    return int(sp.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"]))


def result(group):
    return json.loads((public/("mug_"+group+"_"+titles[1]+".json")).read_text())


if gib>4:
    assert json.loads((public/f"reserve{gib-2}.json").read_text())["result"]=="complete"
peak=max(result(group)["process_mib"] for group in ("first","second","third"))
data=dict(gib=gib, expected_peak_mib=peak, safety_mib=512, idle_mib=free(), result="untested")
with sp.Popen(["./hold", str(gib)], stdin=sp.PIPE, stdout=sp.PIPE, text=True) as holder:
    try:
        line=holder.stdout.readline()
        if not line:
            raise RuntimeError("reservation did not reach ready state")
        initial,held,written=map(int,line.split())
        assert written==gib<<30
        data.update(cuda_initial=initial,cuda_held=held,written=written,nvml_held_mib=free())
        margin=min(held/mib,data["nvml_held_mib"])-peak
        data["projected_margin_mib"]=margin
        if margin < data["safety_mib"]:
            data["result"]="safety_stop_before_cli"
        else:
            try:
                render("mug",2,prefix)
                assert result(prefix)["sha256"]==result("first")["sha256"]
                data["result"]="complete"
            except RuntimeError:
                folder=private/("mug_"+prefix+"_"+titles[1])
                msg=(folder/"cli.log").read_text().lower()
                if "exceeds vram" in msg or "budget" in msg:
                    data["result"]="budget_rejection"
                elif "out of memory" in msg or "cudaerrormemoryallocation" in msg:
                    data["result"]="oom"
                else:
                    raise
    finally:
        if holder.poll() is None:
            holder.stdin.close()
            data["cuda_released"]=int(holder.stdout.readline())
        assert holder.wait()==0
time.sleep(.5)
data["released_mib"]=free()
print(data,flush=True)
(public/(prefix+".json")).write_text(json.dumps(data,indent=2))
assert data["released_mib"]>=data["idle_mib"] and data["cuda_released"]>=initial
if data["result"]!="complete":
    sys.exit(3)
