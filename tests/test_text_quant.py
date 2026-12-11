"""Text-side variants (haarq.text_quant): weights restored, conditional / unconditional rows."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
clip_model_mod = pytest.importorskip("clip.model")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq.text_quant import parse_text_spec, text_bytes, text_param_counts, text_variant  # noqa: E402


class FakeEncoder(torch.nn.Module):
    """Light-T2M's CLIP wrapper in miniature: captions -> token ids -> CLIP text path."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.clip_model = clip_model_mod.CLIP(embed_dim=8, image_resolution=32, vision_layers=1, vision_width=64,
                                              vision_patch_size=16, context_length=6, vocab_size=50,
                                              transformer_width=16, transformer_heads=2, transformer_layers=2)
        self.clip_model.visual = None

    def forward(self, text, device):
        m = self.clip_model
        tok = torch.zeros(len(text), 6, dtype=torch.long)
        for i, t in enumerate(text):
            ids = [1 + (ord(c) % 40) for c in t][:4]
            tok[i, :len(ids) + 1] = torch.tensor(ids + [49])               # end-of-text = highest id
        x = m.token_embedding(tok) + m.positional_embedding
        x = m.ln_final(m.transformer(x.permute(1, 0, 2)).permute(1, 0, 2))
        return {"text_emb": x[torch.arange(len(text)), tok.argmax(-1)] @ m.text_projection}


class FakeModel:
    def __init__(self):
        self.text_encoder = FakeEncoder()


TEXTS = ["walk", "jump up", "", ""]


def test_spec_parsing():
    assert parse_text_spec("rtn:4:noemb:cond") == {"kind": "rtn", "bits": 4, "embedding": False, "cond_only": True}
    assert parse_text_spec("noise:0.1:both") == {"kind": "noise", "rel": 0.1, "both": True}


def test_rtn_changes_embedding_and_restores_weights():
    model = FakeModel()
    before = {n: p.clone() for n, p in model.text_encoder.named_parameters()}
    with torch.no_grad():
        ref = model.text_encoder(TEXTS, "cpu")["text_emb"]
        with text_variant(model, "rtn:3") as info:
            q = model.text_encoder(TEXTS, "cpu")["text_emb"]
        assert info["params_quantized"] > 0
        assert not torch.allclose(q, ref)
        assert torch.equal(model.text_encoder(TEXTS, "cpu")["text_emb"], ref)
    assert all(torch.equal(before[n], p) for n, p in model.text_encoder.named_parameters())


def test_cond_only_keeps_unconditional_rows():
    model = FakeModel()
    with torch.no_grad():
        ref = model.text_encoder(TEXTS, "cpu")["text_emb"]
        with text_variant(model, "rtn:3:cond"):
            q = model.text_encoder(TEXTS, "cpu")["text_emb"]
    assert torch.allclose(q[2:], ref[2:], atol=1e-6)
    assert not torch.allclose(q[:2], ref[:2])


@pytest.mark.parametrize("spec,uncond_changed", [("noise:0.05", False), ("noise:0.05:both", True)])
def test_noise_has_the_requested_size(spec, uncond_changed):
    model = FakeModel()
    with torch.no_grad():
        ref = model.text_encoder(TEXTS, "cpu")["text_emb"]
        with text_variant(model, spec):
            e = model.text_encoder(TEXTS, "cpu")["text_emb"]
    d = (e - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert torch.allclose(d[:2], torch.full((2,), 0.05), atol=1e-4)
    assert bool((d[2:] > 1e-3).all()) == uncond_changed


def test_byte_count_shrinks_with_bits():
    cm = FakeEncoder().clip_model
    assert text_bytes(cm, 4) < text_bytes(cm, 8) < 4 * text_param_counts(cm)["text_total"]


def test_dynamic_quantize_uint8_matches_onnx():
    """dyn8's activation quantizer equals ONNX DynamicQuantizeLinear followed by dequantization (UPDATES 2026-11-25g)."""
    import numpy as np
    import pytest
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from haarq.text_quant import dynamic_quantize_uint8
    g = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
         helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"])], "dq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 33])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 33])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8                                     # loadable by older onnxruntime builds
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    for x in (rng.normal(size=(4, 33)) * 3, rng.uniform(0.5, 2.0, size=(4, 33)), -rng.uniform(0.5, 2.0, size=(4, 33))):
        x = x.astype(np.float32)
        ref = sess.run(None, {"x": x})[0]
        got = dynamic_quantize_uint8(torch.from_numpy(x)[None], 0)[0].numpy()     # one range for the whole tensor
        assert np.allclose(got, ref, atol=1e-6), np.abs(got - ref).max()
    # per-index ranges: each row of a batch quantized as its own call
    x = (rng.normal(size=(3, 5, 8)) * np.array([1.0, 10.0, 100.0, 0.1, 3.0])[None, :, None]).astype(np.float32)
    got = dynamic_quantize_uint8(torch.from_numpy(x), 1).numpy()
    for i in range(5):
        one = dynamic_quantize_uint8(torch.from_numpy(x[:, i:i + 1]), 1).numpy()
        assert np.array_equal(got[:, i:i + 1], one)
