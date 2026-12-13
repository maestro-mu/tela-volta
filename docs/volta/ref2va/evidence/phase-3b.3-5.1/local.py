"""Isolate one operation at a time on the observed right-hand Native operands."""
import numpy as np
import torch
import torch.nn.functional as F

from common import correlate, digest, external, metrics, params, read, run, save, tela, tmp


def score(a, b):
    x, y = (v.cpu().numpy() for v in (a, b))
    m = metrics(x, y)
    assert m["nonfinite"] == 0
    return dict(m, different=int(np.count_nonzero(x != y)))


def compare(a, b, exact):
    return dict(native_vs_fp64=score(a, exact), external_vs_fp64=score(b, exact),
                native_vs_external=score(a, b))


def silu(u):
    t = u.cuda()
    return (t / (1 + torch.exp(-t))).cpu()


def norm_probe(x, norm, key, prepared):
    g, b = params(norm)
    c, _, h, w = x.shape
    var, mu = torch.var_mean(x.double().reshape(32, -1), dim=1, unbiased=False)
    r = torch.rsqrt(var + 1e-6)
    z = ((x.double().view(32, -1) - mu[:, None]) * r[:, None]).view_as(x)
    affine = z * g.double()[:, None, None, None] + b.double()[:, None, None, None]
    exact = F.silu(affine)
    stats = torch.from_numpy(np.fromfile(tmp / (key + ".stats"), np.float32).reshape(32, 2))
    replay, v, a, host = tela(x, norm)
    u = silu(a)
    assert torch.equal(stats, replay) and torch.equal(u.half(), prepared)
    e, f = external(x, norm)
    t = x[:, 0][None].contiguous().cuda()
    out, m, s = torch.native_group_norm(t, g.cuda(), b.cuda(), 1, c, h * w, 32, 1e-6)
    assert torch.equal(out[0, :, None].cpu(), e)
    # The half API exposes rounded statistics. A separate float call is a diagnostic proxy.
    f32, m32, s32 = torch.native_group_norm(t.float(), g.float().cuda(), b.float().cuda(), 1, c, h*w, 32, 1e-6)
    m, s, m32, s32 = (q.cpu()[0] for q in (m, s, m32, s32))
    half_stats = torch.stack((m.float(), s.float()), dim=1)
    rounded = tela(x, norm, half_stats)[2].half()
    return dict(affine_replay_with_external_stats=score(rounded, e),
                stats_to_half=score(stats.half(), half_stats.half()),
                mean=compare(stats[:, 0], m, mu), rstd=compare(stats[:, 1], s, r),
                variance_replay_vs_fp64=score(v, var),
                variance_from_returned_rstd=compare(stats[:, 1].double() ** -2 - 1e-6, s.double() ** -2 - 1e-6, var),
                fp32_control=dict(mean=score(m32, mu), rstd=score(s32, r),
                                  variance_from_rstd=score(s32.double() ** -2 - 1e-6, var),
                                  affine_vs_fp64=score(f32.cpu()[0, :, None], affine),
                                  affine_rounded=score(f32.cpu()[0, :, None].half(), e),
                                  mean_rounded=score(m32.half(), m), rstd_rounded=score(s32.half(), s)),
                affine=compare(a, e, affine), rounded_affine=score(a.half(), e),
                silu_before_store_vs_fp64=score(u, exact), activation=compare(prepared, f, exact),
                silu_same_half=compare(silu(e.float()).half(), f, F.silu(e.double())),
                round_affine_only=score(silu(a.half().float()).half(), prepared),
                host_expf_vs_actual=score(host.half(), prepared),
                replay_stats_exact=True, replay_prepared_exact=True)


def focused(key, tap, norm=None, skip=False):
    weight, bias = params(key)
    k, c, _, r, _ = weight.shape
    h, w = (192, 256) if key == "encoder.conv_in" else (12, 16)
    pad = r // 2

    def load(name, channels, border=0, dtype=np.float16, rows=h):
        data = np.fromfile(tmp / f"{key}.{name}", dtype)
        x = data.reshape(rows + 2*border, w + 2*border, channels)
        return torch.from_numpy(x.transpose(2, 0, 1)[:, None].copy())

    status, = np.fromfile(tmp / f"{key}.status", np.uint32)
    assert not status
    x = load("input", c)
    padded = load("prepared", max(8, c), pad)
    assert not torch.count_nonzero(padded[c:])
    p = padded[:c, :, pad:pad+h, pad:pad+w].contiguous()
    assert torch.equal(F.pad(p[None].float(), (pad, pad, pad, pad, 0, 0), mode="reflect")[0], padded[:c].float())
    out = load("output", k)
    assert digest(out.numpy()) == digest(read(run, "tile1." + tap, out.shape))
    info = dict(input_sha256=digest(x.numpy()), prepared_sha256=digest(p.numpy()),
                output_sha256=digest(out.numpy()), status=int(status))
    if norm:
        info["norm"] = norm_probe(x, norm, key, p)
    else:
        assert torch.equal(x, p)
    # Only the last chunk remains in workspace. conv_in full-output results are in rounding.json.
    rows = min(h * w, 1024) // w
    info["rows_y"] = [h - rows, h]
    s = load("sum", k, dtype=np.float32, rows=rows)
    full = correlate(p, weight)
    exact = full[:, :, -rows:]
    inp = padded[:c][None].cuda().contiguous(memory_format=torch.channels_last_3d)
    filt = weight.cuda().contiguous(memory_format=torch.channels_last_3d)[:, :, -1:]
    raw = torch.cudnn_convolution(inp, filt, [0]*3, [1]*3, [1]*3, 1, False, False, True)
    plain = raw[0, :, :, -rows:].cpu()
    info["sum"] = compare(s, plain, exact)
    info["sum_rounded"] = score(s.half(), plain)
    b = bias[:, None, None, None]
    a, e, y = s + b.float(), plain + b, exact + b.double()
    info["bias"] = compare(a, e, y)
    if skip:
        res = load("residual", k)
        a, e, y = a + res.float(), e + res, y + res.double()
        info["residual"] = compare(a, e, y)
    actual = out[:, :, -rows:]
    assert torch.equal(a.half(), actual)
    info["store"] = compare(actual, e, y)
    floor = min(score(y.half(), y)["rel_l2"], score(y.float().half(), y)["rel_l2"])
    info["floor"] = floor
    info["ratio"] = info["store"]["native_vs_fp64"]["rel_l2"] / floor
    info["epilogue_rebuilt"] = True
    return info


@torch.inference_mode()
def main():
    result = {"encoder.conv_in": focused("encoder.conv_in", "conv_in")}
    for j in range(2):
        k = f"encoder.down.5.block.{j}."
        result[k+"conv1"] = focused(k+"conv1", k+"conv1", k+"norm1")
        if j == 0:
            result[k+"nin_shortcut"] = focused(k+"nin_shortcut", k+"nin_shortcut")
        result[k+"conv2"] = focused(k+"conv2", f"down5.block{j}", k+"norm2", True)
    result["encoder.conv_out"] = focused("encoder.conv_out", "conv_out", "encoder.norm_out")
    result["quant_conv"] = focused("quant_conv", "quant_conv")
    for k, v in result.items():
        print(k, v["ratio"], v["store"]["native_vs_external"]["rel_l2"])
    save("local.json", result)


if __name__ == "__main__":
    main()
