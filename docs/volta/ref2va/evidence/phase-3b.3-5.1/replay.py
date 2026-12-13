"""Verify the two normalization implementations against every observed invocation."""
import json
import math

import numpy as np
import torch

from common import digest, external, prior, save, tela, tmp


@torch.inference_mode()
def main():
    shapes = json.loads((prior.parent / "phase-3b.3-4/shapes.json").read_text())["per_conv"]
    keys = [f"encoder.down.{i}.block.{j}.conv{k}" for i in range(6) for j in range(2) for k in (1, 2)]
    keys.append("encoder.conv_out")
    rows = {}
    for tile in range(2):
        for i, key in enumerate(keys):
            norm = key.replace("conv", "norm")
            h = math.isqrt(shapes[key]["m_per_tile"] * 3 // 4)
            w = h * 4 // 3
            c = shapes[key]["kctrs"][1]
            name = key if tile else key + ".left"
            stats = np.fromfile(tmp / (name + ".stats"), np.float32).reshape(32, 2)
            x = np.fromfile(tmp / (name + ".input"), np.float16).reshape(h, w, c)
            a = np.fromfile(tmp / (name + ".prepared"), np.float16).reshape(h+2, w+2, c)
            a = a[1:-1, 1:-1].transpose(2, 0, 1)[:, None]
            s, _, u, host = tela(torch.from_numpy(x.transpose(2, 0, 1)[:, None]), norm)
            u = u.cuda()
            y = (u / (1 + torch.exp(-u))).half().cpu().numpy()
            idx = 25 * tile + i
            cx, cy = (np.fromfile(tmp / f"comfy.{idx}.{tag}", np.float16).reshape(a.shape) for tag in ("x", "act"))
            _, ey = external(torch.from_numpy(cx), norm)
            checks = dict(elements=a.size, stats_diff=int((s.numpy() != stats).sum()), activation_diff=int((y != a).sum()),
                          host_activation_diff=int((host.half().numpy() != a).sum()),
                          external_diff=int((ey.numpy() != cy).sum()), sha256=[digest(a), digest(cy)])
            rows[f"tile{tile}.{norm}"] = checks
    save("replay.json", rows)
    print({k: sum(row[k] for row in rows.values()) for k in checks if k != "sha256"})


if __name__ == "__main__":
    main()
