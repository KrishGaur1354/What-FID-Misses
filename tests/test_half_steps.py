import types

import torch

from haarq.half_steps import half_copy, half_precision_steps, run_half


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 3)
        self.seen = []

    def forward(self, motion, mask, timestep, text):
        out = self.lin(motion + text["text_emb"])
        self.seen.append(out.dtype)
        return out


def _model():
    return types.SimpleNamespace(sample_scheduler=types.SimpleNamespace(timesteps=torch.tensor([999, 500, 100])))


def test_half_copy_runs_in_fp16_and_leaves_the_original_alone():
    net = _Net()
    h = half_copy(net)
    out = run_half(net, "half", h, torch.randn(2, 3), None, torch.tensor([100, 100]), {"text_emb": torch.randn(2, 3)})
    assert out.dtype == torch.float32 and h.seen == [torch.float16]
    assert net.lin.weight.dtype == torch.float32 and net.seen == []


def test_only_the_chosen_steps_use_the_half_copy_and_forward_is_restored():
    net, model = _Net(), _model()
    x, te = torch.randn(2, 3), {"text_emb": torch.randn(2, 3)}
    ref = [net(x, None, t.repeat(2), te) for t in model.sample_scheduler.timesteps]
    with half_precision_steps(model, net, [2], "half"):
        outs = [net(x, None, t.repeat(2), te) for t in model.sample_scheduler.timesteps]
    assert all(o.dtype == torch.float32 for o in outs)
    assert torch.equal(outs[0], ref[0]) and torch.equal(outs[1], ref[1])
    assert not torch.equal(outs[2], ref[2]) and torch.allclose(outs[2], ref[2], atol=1e-2)
    assert "forward" not in net.__dict__
    assert torch.equal(net(x, None, torch.tensor([100, 100]), te), ref[2])
