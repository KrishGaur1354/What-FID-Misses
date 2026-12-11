"""CLIP ViT-B/32 text encoder (as Light-T2M uses it) to ONNX, checked against PyTorch, plus token IDs for the board.

Light-T2M's denoiser takes only CLIP's 512-d text embedding (``text_encoder.CLIP.forward`` -> ``text_emb``), so the
graph maps token IDs [B, 77] (int64) to text_emb [B, 512]. Tokenising stays on the laptop: the board receives token
IDs, so the timed path is the encoder forward pass. The prompts are written for this timing test, not taken from any
dataset; the encoder's cost does not depend on the words (every prompt is padded to 77 tokens).

    python tools/clip_export.py --out-dir results/onnx            # laptop
writes clip_text.onnx, e2e_tokens.npz (tokens, the empty-prompt tokens, PyTorch reference embeddings) and prints
the ONNX-vs-PyTorch check, including the empty prompt against the edge pack's unconditional embedding.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROMPTS = [
    "a person walks forward slowly and then stops",
    "someone jumps up twice with both feet",
    "a person waves with the right hand",
    "a man turns around and walks back",
    "a person squats down and stands up again",
    "someone runs in a small circle",
    "a person kicks with the left leg",
    "a woman raises both arms above her head",
    "a person steps to the side and back",
    "someone sits down on a chair",
    "a person bows forward and straightens up",
    "a man throws a ball with his right arm",
    "a person walks up a few stairs",
    "someone dances by swaying side to side",
    "a person crouches and looks around",
    "a man stretches his arms out to the sides",
    "a person hops on one foot",
    "someone walks backwards carefully",
    "a person claps their hands three times",
    "a man picks something up from the floor",
]


class TextTower:
    """Wraps text_encoder.CLIP's forward up to text_emb, with token IDs as input."""

    @staticmethod
    def build():
        import torch
        import clip

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                m, _ = clip.load("ViT-B/32", device=torch.device("cpu"), jit=False)
                m.visual = None
                self.m = m.float().eval()

            def forward(self, tokens):
                m = self.m
                x = m.token_embedding(tokens) + m.positional_embedding
                x = m.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
                x = m.ln_final(x)
                idx = tokens.to(torch.float32).argmax(dim=-1)   # exact (IDs < 2^24); ORT has no int64 ArgMax
                return x[torch.arange(x.shape[0]), idx] @ m.text_projection

        return M()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--pack", type=Path, default=Path("results/onnx/edge_pack_n20.npz"),
                    help="edge pack, for checking the empty prompt against its unconditional embedding")
    a = ap.parse_args()
    import clip
    import torch
    import onnxruntime as ort

    torch.set_grad_enabled(False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    model = TextTower.build()
    tokens = clip.tokenize(PROMPTS, truncate=True).long()
    empty = clip.tokenize([""], truncate=True).long()
    ref = model(tokens).numpy().astype(np.float32)
    ref_empty = model(empty).numpy().astype(np.float32)

    # the same path through Light-T2M's own wrapper, to confirm the tower reproduces it
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "vendor" / "light-t2m")]
    from src.models.nets.text_encoder import CLIP as LT2MCLIP
    lt = LT2MCLIP().eval()
    via_lt = lt(PROMPTS, torch.device("cpu"))["text_emb"].float().numpy()
    print(f"tower vs Light-T2M CLIP wrapper: max abs {np.abs(ref - via_lt).max():.2e}")

    onnx_path = a.out_dir / "clip_text.onnx"
    torch.onnx.export(model, (tokens[:1],), str(onnx_path), input_names=["tokens"], output_names=["text_emb"],
                      dynamic_axes={"tokens": {0: "batch"}, "text_emb": {0: "batch"}}, opset_version=17)
    so = ort.SessionOptions()
    s = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    out = np.concatenate([s.run(None, {"tokens": tokens[i:i + 1].numpy()})[0] for i in range(len(PROMPTS))])
    rel = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    print(f"ONNX vs PyTorch, {len(PROMPTS)} prompts one at a time: relative {rel:.2e}, max abs {np.abs(out - ref).max():.2e}")
    oe = s.run(None, {"tokens": empty.numpy()})[0]
    print(f"empty prompt, ONNX vs PyTorch: max abs {np.abs(oe - ref_empty).max():.2e}")
    if a.pack.exists():
        un = np.load(a.pack)["uncond"].astype(np.float32)
        print(f"empty prompt vs edge pack's uncond: max abs {np.abs(oe[0] - un).max():.2e} "
              "(the pipeline's unconditional embedding is CLIP of the empty prompt if this is ~1e-5 or less)")
    np.savez(a.out_dir / "e2e_tokens.npz", tokens=tokens.numpy(), empty_tokens=empty.numpy(), ref_emb=ref,
             ref_empty=ref_empty, prompts=np.asarray(PROMPTS))
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) and {a.out_dir / 'e2e_tokens.npz'}")


if __name__ == "__main__":
    main()
