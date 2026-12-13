"""Check the current CLI LCM files against all decoded Phase 7 frame and PCM hashes."""
import json
from pathlib import Path
import sys

previous = Path(__file__).resolve().parent.parent / "phase-3b.3-7"
sys.path.insert(0, str(previous))
from compare import decode, fields


def main():
    reference = json.loads((previous / "media.json").read_text())["native"]
    text = json.loads((previous / "toy-media.json").read_text())
    results = {}
    for label, old in (("lcm-full", reference), ("toy", text)):
        data = decode(Path("run", label + ".mp4"), label)[0]
        for field in fields:
            if data[field] != old[field]:
                raise ValueError(f"{label} mismatch in {field}")
        results[label] = {k: data[k] for k in fields if k != "frame_sha256"}
        results[label]["matching_frame_hashes"] = len(data["frame_sha256"])
        print(label, "all fields match", fields)
    Path("logs/lcm-compare.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
