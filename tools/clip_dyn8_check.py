"""Check the PyTorch simulation of the Pi 5's dynamic 8-bit CLIP text encoder (haarq.text_quant ``dyn8``) against
the board (UPDATES 2026-11-25c/g). No dataset data: the 20 written prompts of ``e2e_tokens.npz`` and their FP32
PyTorch embeddings.

The board's ONNX Runtime (1.31.1, aarch64) gave, against FP32, relative embedding error 0.520 for clip_dyn and 0.063
for clip_dyn_b0 (empty prompt 0.385 / 0.033). The simulation should land on those numbers if it reproduces the
graph; it also checks that batching does not change the result (ranges are per caption) and that the encoder is
restored on exit.

    python tools/clip_dyn8_check.py --tokens results/onnx/e2e_tokens.npz --lt2m vendor/light-t2m
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

BOARD = {"dyn8": (0.520, 0.385), "dyn8:skipb0": (0.063, 0.033)}


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokens", required=True, type=Path)
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(a.lt2m.resolve()))
    from src.models.nets.text_encoder import CLIP
    from haarq.text_quant import text_variant

    z = np.load(a.tokens)
    tk = {k: z[k] for k in z.files}
    prompts = [str(p) for p in tk["prompts"]]

    class M:                                            # the attribute text_variant uses
        pass
    model = M()
    model.text_encoder = CLIP().eval()
    dev = torch.device("cpu")
    enc = lambda texts: model.text_encoder(texts, dev)["text_emb"].float().numpy()

    with torch.no_grad():
        fp = enc(prompts)
        fp_empty = enc([""])
        res = {"fp32_vs_reference": rel(fp, tk["ref_emb"]), "fp32_empty_vs_reference": rel(fp_empty, tk["ref_empty"])}
        print(f"FP32 wrapper vs the stored PyTorch reference: {res['fp32_vs_reference']:.2e} "
              f"(empty {res['fp32_empty_vs_reference']:.2e})")
        for spec, (b_rel, b_empty) in BOARD.items():
            with text_variant(model, spec) as info:
                batched = enc(prompts + [""] * len(prompts))          # as Light-T2M calls it
                single = np.concatenate([enc([p]) for p in prompts])
                empty = enc([""])
            r = {"rel_error": rel(batched[:len(prompts)], fp), "empty_rel_error": rel(empty, fp_empty),
                 "batched_vs_single": rel(batched[:len(prompts)], single),
                 "batched_empty_vs_single": rel(batched[len(prompts):len(prompts) + 1], empty),
                 "board_rel_error": b_rel, "board_empty_rel_error": b_empty,
                 "matmuls_quantized": info.get("matmuls_quantized"), "params_quantized": info.get("params_quantized")}
            res[spec] = r
            print(f"{spec:<12s} {info.get('matmuls_quantized')} matmuls: relative error {r['rel_error']:.3f} "
                  f"(board {b_rel:.3f}), empty {r['empty_rel_error']:.3f} (board {b_empty:.3f}); "
                  f"batched vs one at a time {r['batched_vs_single']:.1e}")
        after = enc(prompts)
        res["restored"] = rel(after, fp)
        print(f"after the variants, FP32 again: {res['restored']:.1e}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
