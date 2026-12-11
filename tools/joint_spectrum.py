"""Power spectral density of generated joint motion, paired clip by clip against a reference.

Reads joints saved by ``eval_biomech.py --save-joints`` (``joints``, ``m_lens``, ``names``) and, for
every clip, computes Welch's PSD of the joint positions relative to the root (the frame jerk is
measured in): Hann window of --nperseg frames, half overlap, mean removed per segment, summed over
x, y, z and averaged over the 21 non-root joints. Clips are matched by name to the reference set.

Reports the mean PSD of each set, and its band power above --cut Hz as a ratio to the reference
(ratio of means over the paired clips, 95% bootstrap interval over clips), and the ratio of the
mean spectra frequency by frequency.

Generated motion only. Ground truth stays on the data server: a set whose label starts with "real" is
refused unless --allow-real is given, and then only its mean spectrum and band powers are written.

    python tools/joint_spectrum.py --ref FP32 \
        --set FP32=results/374932/w8a8/joints/FP32_rep0.npz \
        --set W8A8=results/374932/w8a8/joints/W8A8_step_rep0.npz \
        --out results/spectrum/cluster --max-clips 50
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

FPS = 20.0


def load_set(path: Path) -> tuple:
    """Read a joints file once: (list of (T, 21, 3) root-relative clips, names)."""
    z = np.load(path)
    joints, lens, names = z["joints"].astype(np.float64), z["m_lens"].astype(int), z["names"]
    ends = np.cumsum(lens)
    clips = []
    for e, n in zip(ends, lens):
        c = joints[e - n:e]
        clips.append(c[:, 1:] - c[:, :1])
    return clips, [str(n) for n in names]


def clip_psd(c: np.ndarray, nperseg: int) -> np.ndarray:
    """Welch PSD of one clip (T, J, 3) -> (nperseg // 2 + 1,), in m^2/Hz, summed over axes and
    averaged over joints. Clips shorter than one window are zero-padded to it."""
    if len(c) < nperseg:
        c = np.concatenate([c, np.zeros((nperseg - len(c),) + c.shape[1:])])
    step = nperseg // 2
    starts = range(0, len(c) - nperseg + 1, step)
    seg = np.stack([c[s:s + nperseg] for s in starts])                      # (S, n, J, 3)
    seg = seg - seg.mean(axis=1, keepdims=True)
    w = np.hanning(nperseg)
    spec = np.abs(np.fft.rfft(seg * w[None, :, None, None], axis=1)) ** 2  # (S, F, J, 3)
    spec /= FPS * np.sum(w ** 2)
    spec[:, 1:-1] *= 2.0                                                    # one-sided (nperseg even)
    return spec.sum(axis=-1).mean(axis=(0, 2))


def boot_ratio(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple:
    """Ratio of means sum(a)/sum(b) over paired clips, with a 95% percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].sum(1) / b[idx].sum(1)
    return float(a.sum() / b.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--ref", required=True, help="label of the reference set")
    ap.add_argument("--nperseg", type=int, default=32, help="Welch window in frames (32 = 1.6 s)")
    ap.add_argument("--cut", type=float, default=3.0, help="band edge in Hz")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--allow-real", action="store_true", help="allow ground-truth sets (run on the data server only)")
    ap.add_argument("--plot", action="store_true", help="also write psd.pdf")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    sets = dict(s.split("=", 1) for s in args.set)
    if args.ref not in sets:
        raise SystemExit(f"--ref {args.ref} is not among the sets")
    for label in sets:
        if label.lower().startswith("real") and not args.allow_real:
            raise SystemExit("ground-truth joints stay on the data server; pass --allow-real only there")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = {label: load_set(Path(p)) for label, p in sets.items()}
    ref_names = data[args.ref][1]
    common = [n for n in ref_names if all(n in set(d[1]) for d in data.values())]
    if args.max_clips:
        common = common[:args.max_clips]
    print(f"{len(common)} paired clips, loaded in {time.time() - t0:.1f}s", flush=True)

    freqs = np.fft.rfftfreq(args.nperseg, 1.0 / FPS)
    hi = freqs >= args.cut
    df = freqs[1] - freqs[0]
    psd = {}
    for label, (clips, names) in data.items():
        pos = {n: i for i, n in enumerate(names)}
        t1 = time.time()
        rows = []
        for k, n in enumerate(common):
            rows.append(clip_psd(clips[pos[n]], args.nperseg))
            if (k + 1) % 1000 == 0:
                rate = (time.time() - t1) / (k + 1)
                print(f"  {label}: {k + 1}/{len(common)} clips, about {rate * (len(common) - k - 1):.0f}s left", flush=True)
        psd[label] = np.stack(rows)                                         # (clips, F)
        print(f"{label}: {(time.time() - t1) / len(common) * 1e3:.2f} ms per clip", flush=True)

    ref = psd[args.ref]
    summary = {"clips": len(common), "nperseg": args.nperseg, "fps": FPS, "cut_hz": args.cut,
               "ref": args.ref, "freqs_hz": freqs.tolist(), "sets": {}}
    for label, p in psd.items():
        band_hi, band_all = p[:, hi].sum(1) * df, p.sum(1) * df
        entry = {"mean_psd": p.mean(0).tolist(),
                 "band_power_above_cut": float(band_hi.mean()),
                 "total_power": float(band_all.mean())}
        if label != args.ref:
            entry["ratio_above_cut"] = boot_ratio(band_hi, ref[:, hi].sum(1) * df)
            entry["ratio_below_cut"] = boot_ratio(p[:, ~hi].sum(1) * df, ref[:, ~hi].sum(1) * df)
            entry["ratio_by_freq"] = (p.mean(0) / ref.mean(0)).tolist()
        summary["sets"][label] = entry
    (args.out / "spectrum.json").write_text(json.dumps(summary, indent=1))
    for label, e in summary["sets"].items():
        r = e.get("ratio_above_cut")
        tail = f"  vs {args.ref} above {args.cut:g} Hz: x{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}], " \
               f"below: x{e['ratio_below_cut'][0]:.3f}" if r else ""
        print(f"{label}: power above {args.cut:g} Hz {e['band_power_above_cut']:.3e} m^2{tail}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        for label, e in summary["sets"].items():
            ax.semilogy(freqs[1:], np.array(e["mean_psd"])[1:], label=label, lw=1)
        ax.axvline(args.cut, color="0.6", lw=0.6, ls="--")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (m$^2$/Hz)")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(args.out / "psd.pdf")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
