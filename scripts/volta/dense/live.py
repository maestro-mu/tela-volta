"""SM70 SASS GPR dataflow estimate, specific to the pinned fast entries."""
import csv
from pathlib import Path
import re


def decode(body):
    inst = []
    labels = {}
    for line in body.splitlines():
        if line.startswith(".L_x_"):
            labels[line.strip()[:-1]] = len(inst)
        match = re.match(r"\s*/\*([\da-f]+)\*/\s+(@!?P\w+\s+)?(\w+[\w.]*)(.*?)\s*;", line)
        if match:
            inst.append(match.groups())
    return inst, labels


def registers(field, width=1):
    m = re.search(r"\bR(\d+)", field)
    return set(range(int(m[1]), int(m[1]) + width)) if m else set()


def operands(op, args):
    a = args.strip().split(", ")
    width = 4 if ".128" in op else 2 if ".64" in op else 1
    if op.startswith("HMMA"):
        return registers(a[0], 2), set.union(*(registers(x, 2) for x in a[1:]))
    if op.startswith(("STS", "STG")):
        return set(), registers(a[0], 2 if op.startswith("STG") else 1) | registers(a[1], width)
    if op.startswith(("LDS", "LDG")):
        return registers(a[0], width), registers(a[1], 2 if op.startswith("LDG") else 1)
    if op.startswith("SHFL"):
        a = a[1:]
    if op.startswith("IMAD.WIDE"):
        return registers(a[0], 2), registers(a[1]) | registers(a[2]) | registers(a[3], 2)
    if op.startswith("CALL"):
        # The leaf's reciprocal slow path is outside the tile loop. Model as fall-through.
        return set(), set()
    return registers(a[0], 2 if op == "CS2R" else 1), set().union(*(registers(x) for x in a[1:]))


def liveness(inst, labels):
    graph = []
    for i, (_, pred, op, args) in enumerate(inst):
        dest, src = operands(op, args)
        nxt = [] if op.startswith(("RET", "EXIT", "BRA")) and not pred else [i + 1]
        if op == "BRA":
            nxt.append(labels[re.search(r"\.L_x_\d+", args)[0]])
        graph.append((set() if pred else dest, src, nxt))
    live = [set() for _ in range(len(inst) + 1)]
    changed = True
    while changed:
        changed = False
        for i in reversed(range(len(inst))):
            kills, uses, nxt = graph[i]
            incoming = uses | (set().union(*(live[j] for j in nxt)) - kills)
            if incoming != live[i]:
                live[i] = incoming
                changed = True
    return live


def analyze(name, kernel):
    text = Path(f"tmp/{name}.sass").read_text()
    kind = kernel if name == "current" else f"{name}_{kernel}"
    symbol = str(len(kind)) + kind + "EN"
    body, = [s for s in text.split("\n.text.")[1:] if symbol in s.split(":", 1)[0]]
    ptx, = [s for s in Path(f"tmp/{name}.ptx").read_text().split("\n.entry ")[1:] if symbol in s.split("(", 1)[0]]
    inst, labels = decode(body)
    live = liveness(inst, labels)

    def find(op):
        return [i for i, (_, _, mnemonic, _) in enumerate(inst) if mnemonic.startswith(op)]

    def extent(indices):
        return inst[indices[0]][0] + "-" + inst[indices[-1]][0]

    def peak(first, last):
        i = max(range(first, last + 1), key=lambda j: len(live[j]))
        return len(live[i]), inst[i][0]

    qk = [i for i in find("HMMA") if ".COL" in inst[i][3]]
    pv = [i for i in find("HMMA") if ".COL" not in inst[i][3]]
    half = find("F2F.F16")
    v = find("LDG.E.128")[-8:-4]
    staged = find("STS.128")[:4]
    vr = set().union(*(operands(*inst[i][2:])[0] for i in v))
    if len(vr) != 16 or vr != set().union(*(operands(*inst[i][2:])[1] & vr for i in staged)):
        raise ValueError((name, kernel, vr))
    scores, outputs = [set().union(*(operands(*inst[i][2:])[0] for i in seq)) for seq in (qk, pv)]
    if (len(scores), len(outputs)) != (32 if name == "k64" else 64, 64):
        raise ValueError((name, kernel, scores, outputs))
    loop = [i for i in find("BRA") if i > pv[-1] and labels[re.search(r"\.L_x_\d+", inst[i][3])[0]] < qk[0]][0]
    entry = qk[-1] + 1
    start = next(i for i in find("BAR") if i > entry)
    qpeak = max(range(qk[0], entry), key=lambda i: len(live[i]))
    definitions = {}
    for _, _, op, args in inst[:qpeak]:
        for r in operands(op, args)[0]:
            definitions[r] = op.split(".")[0]
    kinds = [definitions.get(r) for r in live[qpeak]]
    q_fields = [len(scores & live[qpeak]), len(outputs & live[qpeak]), kinds.count("LDS"), kinds.count("LDG")]
    remaining = len(live[qpeak]) - sum(q_fields)
    return [name, kernel, ptx.count("mma.sync.aligned.m8n8k4.row.col"),
            ptx.count("mma.sync.aligned.m8n8k4.row.row"), ptx.count("cvt.rn.f16.f32"),
            len(qk), len(pv), len(half), len(find("BAR")), len(find("IMAD")), len(find("LDG")),
            len(find("LDL")) + len(find("STL")), extent(qk), extent(v), extent(half), extent(staged),
            extent(pv), extent(find("STG.E.128")), len(live[entry]), len(scores & live[entry]),
            len(outputs & live[entry]), len(live[v[-1] + 1] & vr),
            *peak(qk[0], qk[-1]), *q_fields, remaining, *peak(start, half[0] - 1), *peak(half[0], staged[-1]),
            *peak(pv[0], pv[-1]), len(live[loop]), *peak(loop + 1, find("STG.E.128")[-1])]


if __name__ == "__main__":
    with open("live.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("variant kernel ptx_qk ptx_pv ptx_half hmma_qk hmma_pv half bar imad ldg local "
                         "qk_pc v_load_pc p_convert_pc v_store_pc pv_pc out_pc live_qk_end score_live output_live "
                         "v_live qk_peak qk_at score_regs pv_regs lds_regs ldg_regs other_regs softmax_peak softmax_at pack_peak pack_at pv_peak pv_at "
                         "loop_back epilogue_peak epilogue_at").split())
        for variant in Path("variants").read_text().split():
            for entry in ("full", "mixed_full"):
                writer.writerow(analyze(variant, entry))
