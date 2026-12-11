"""Check the padding mask of the calibration collectors (``haarq.padding_rows``) on the real
Light-T2M denoiser, by autograd.

One TRAIN batch (captions and lengths; the motion is noise, as in sampling) goes through the
denoiser at the first, a middle and the last sampler timestep, conditional and unconditional
batched as in ``sample_motion``, on Mamba's module path. The valid frames of the output get
a random cotangent, and every called masked layer (m_input_proj, final_fc, m_output_proj,
each Mamba x_proj and out_proj) reports, per row, whether its output receives a gradient.
A row the mask drops must receive none; the share of kept rows that do is printed.
Exits with an error if a dropped row reaches a valid output.

    python tools/check_padding_rows.py --lt2m $LT2M --ckpt $LT2M/checkpoints/hml3d.ckpt --out $OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from calibrate import build_train, seed_all             # noqa: E402
from haarq.padding_rows import PaddingRows              # noqa: E402
from haarq.ptq_calib import slow_path                   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="hml3d", choices=["hml3d", "kit"])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    dataset, model, cfg = build_train(args.lt2m.resolve(), out, args.batch_size, dataset=args.dataset)
    if not getattr(dataset, "is_train", False):
        sys.exit("the dataset built is not the train set")
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    for k in list(state):
        if "orig_mod." in k:
            state[k.replace("_orig_mod.", "")] = state.pop(k)
    model.load_state_dict(state, strict=False)
    model.to("cuda").eval()
    net = model.ema_denoiser.model if getattr(model, "ema_denoiser", None) is not None else model.denoiser

    from src.data.utils import gcn_collate
    seed_all(args.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                                         collate_fn=gcn_collate,
                                         generator=torch.Generator().manual_seed(args.seed))
    batch = next(iter(loader))
    length = batch["motion_len"].cuda()
    L = int(length.max())
    B = len(length)
    mask = (torch.arange(L, device="cuda")[None] < length[:, None]).repeat(2, 1)
    with torch.no_grad():
        text = model.text_encoder(list(batch["text"]) + [""] * B, model.device)

    pad = PaddingRows(net, prefix="denoiser.")
    pad.lengths = mask.sum(1)
    mods = dict(net.named_modules())
    names = [n for n in mods if f"denoiser.{n}.weight" in pad.kinds
             and n.rsplit(".", 1)[-1] in ("m_input_proj", "final_fc", "m_output_proj", "x_proj", "out_proj")]
    steps = [int(t) for t in model.sample_scheduler.timesteps]
    report, bad = {}, []
    for t in (steps[0], steps[len(steps) // 2], steps[-1]):
        outs = {}

        def grab(name):
            def hook(module, inputs, output):
                output.retain_grad()
                outs[name] = output
            return hook
        hs = [mods[n].register_forward_hook(grab(n)) for n in names]
        try:
            with torch.enable_grad(), slow_path(net):
                x = torch.randn(2 * B, L, state["denoiser.m_input_proj.weight"].shape[1], device="cuda",
                                requires_grad=True)           # a graph even if the weights are frozen
                y = net(x, mask, torch.full((2 * B,), t, device="cuda", dtype=torch.long), text)
                g = torch.randn_like(y)
                (y * g * mask[..., None]).sum().backward()
        finally:
            for h in hs:
                h.remove()
        for n in names:
            o = outs[n]
            gr = o.grad.reshape(-1, o.shape[-1]).abs().sum(-1)
            keep = pad.keep(f"denoiser.{n}.weight", gr.shape[0])
            dropped_max = float(gr[~keep].max()) if (~keep).any() else 0.0
            row = {"rows": int(gr.shape[0]), "kept": int(keep.sum()),
                   "max_grad_dropped": dropped_max,
                   "kept_with_grad": float((gr[keep] > 0).float().mean())}
            report[f"t={t} {n}"] = row
            if dropped_max != 0.0:
                bad.append(f"t={t} {n}")
        net.zero_grad(set_to_none=True)
    for k, v in report.items():
        print(f"{k}: kept {v['kept']}/{v['rows']}, max |grad| of dropped rows {v['max_grad_dropped']:.1e}, "
              f"kept rows with a gradient {100 * v['kept_with_grad']:.1f}%")
    (out / "check_padding_rows.json").write_text(json.dumps(
        {"batch": B, "max_len": L, "rows": report, "kept_share": pad.summary(), "failed": bad}, indent=1))
    if bad:
        sys.exit(f"dropped rows reach valid outputs in: {bad}")
    print(f"padding mask confirmed on {len(names)} layers x 3 timesteps; wrote {out / 'check_padding_rows.json'}")


if __name__ == "__main__":
    main()
