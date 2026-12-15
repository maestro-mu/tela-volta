"""Private full-frame, full-track checks. Only JSON/CSV leave the evaluation directory."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.home() / "tela-phase4a/source/docs/volta/ref2va/evidence/phase-3b.3-7"))
from compare import compare_rgb, decode, digest


def bounds(x):
    return [round(float(v), 7) for v in (np.min(x), np.mean(x), np.max(x))]


def frame_metrics(label, rgb):
    previous = None
    first_mask = None
    frames = []
    for i, frame in enumerate(rgb):
        pixels = frame.astype(np.int16)
        r, g, b = pixels.transpose(2, 0, 1)
        # Fixed color proxy, not a semantic segmentation or a quality threshold.
        mask = (r >= 90) & (r - g > 50) & (r - b > 50)
        y, x = np.where(mask)
        gray = (r * 0.299 + g * 0.587 + b * 0.114).mean()
        if not x.size:
            raise ValueError((label, i, "red proxy empty"))
        if first_mask is None:
            first_mask = mask
        iou = np.sum(mask & first_mask) / np.sum(mask | first_mask)
        diff = np.abs(pixels - previous) if i else np.zeros_like(pixels)
        frames.append([label, i, round(gray, 4), len(x), round(x.mean(), 3), round(y.mean(), 3),
                       *[round(float(c[mask].mean()), 3) for c in (r, g, b)],
                       round(float(iou), 6), round(float(diff[:460].mean()), 5),
                       round(float(diff[460:].mean()), 5), round(float(diff.mean()), 5)])
        previous = pixels
    p = np.array([r[2:] for r in frames])
    return frames, dict(luma=bounds(p[:, 0]), red_pixels=bounds(p[:, 1]), red_x=bounds(p[:, 2]),
                        red_y=bounds(p[:, 3]), red_rgb=[bounds(c) for c in p[:, 4:7].T],
                        red_iou=bounds(p[:, 7]), upper_mad=bounds(p[1:, 8]), lower_mad=bounds(p[1:, 9]),
                        max_centroid_step_px=float(np.linalg.norm(np.diff(p[:, 2:4], axis=0), axis=1).max()),
                        max_luma_step=float(np.max(np.abs(np.diff(p[:, 0])))),
                        largest_mad_frame=int(p[:, -1].argmax()))


def audio_metrics(pcm):
    x = pcm[:376000].reshape(-1, 2)
    # Integrate 25 ms windows over the actual presentation interval, excluding AAC tail padding.
    windows = x.reshape(235, 800, 2)
    rms = np.mean(windows**2, axis=(1, 2)) ** .5
    power = np.abs(np.fft.rfft(windows * np.hanning(800)[None, :, None], axis=1))**2
    spectrum = np.sum(power, axis=(0, 2))
    frequencies = np.fft.rfftfreq(800, 1 / 32000)
    quiet = np.flatnonzero(rms >= .001)
    return dict(window_rms=bounds(rms), zero_windows=int(np.sum(rms == 0)),
                window_dbfs=[round(float(20*np.log10(v)), 2) if v else None for v in rms],
                first_above_minus60_s=float(quiet[0]/40) if len(quiet) else None,
                loudest_window_s=float(rms.argmax()/40),
                loudest_window_peak_hz=float(frequencies[power[rms.argmax()].sum(axis=1).argmax()]),
                rms_dbfs=float(10*np.log10(np.mean(x*x))), channel_rms=np.sqrt(np.mean(x*x, axis=0)).tolist(),
                max_sample_step=float(np.max(np.abs(np.diff(x, axis=0)))),
                high_power_fraction=float(spectrum[frequencies >= 8000].sum() / spectrum.sum()),
                dc=x.mean(axis=0).tolist(), channel_correlation=float(np.corrcoef(x.T)[0, 1]))


def main():
    output, images, sound, rows = {}, {}, {}, []
    for label in ("A1", "B1", "C1", "Aalt", "Calt"):
        record, rgb, pcm = decode(Path("run", label + ".mp4"), label)
        del record["path"], record["frame_sha256"]
        record["views"] = {suffix: digest(Path("run", f"{label}-{suffix}.png")) for suffix in ("strip", "crop")}
        stats, metrics = frame_metrics(label, rgb)
        rows.extend(stats)
        output[label] = {**record, **metrics, **audio_metrics(pcm)}
        images[label], sound[label] = rgb, pcm[:376000]
        print(label, metrics, flush=True)
    pairs = {}
    for a, b in (("A1", "B1"), ("A1", "C1"), ("B1", "C1"), ("Aalt", "Calt")):
        x, y = images[a], images[b]
        mad, upper, lower = [], [], []
        for r, s in zip(x, y):
            diff = np.abs(r.astype(np.int16) - s)
            mad.append(diff.mean())
            upper.append(diff[:460].mean())
            lower.append(diff[460:].mean())
        pair = compare_rgb(x, y) if max(mad) else dict(psnr_db=None, ssim=1)
        u, v = sound[a], sound[b]
        pair.update(frame_rgb_mad=bounds(mad), worst_mad_frame=int(np.argmax(mad)),
                    upper_mad=bounds(upper), lower_mad=bounds(lower),
                    pcm_rel_l2=float(np.linalg.norm(u-v)/np.linalg.norm(u)),
                    rms_envelope_correlation=float(np.corrcoef(*[np.mean(z.reshape(235, -1)**2, axis=1)**.5
                                                                for z in (u, v)])[0, 1]),
                    pcm_correlation=float(np.corrcoef(u, v)[0, 1]))
        pairs[a + "-" + b] = pair
        print(a, b, pair, flush=True)
    with Path("public/frames.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("run frame mean_y red_px red_x red_y red_r red_g red_b red_iou upper_mad lower_mad adjacent_mad".split())
        writer.writerows(rows)
    Path("public/media.json").write_text(json.dumps({"clips": output, "pairs": pairs},
                                                  indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
