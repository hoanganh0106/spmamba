"""Kiểm tra hợp đồng phản hồi kênh G/B (FeedbackState) dùng chung cho train và suy luận."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from k210_streaming.frontend import FrontendConfig, analyze  # noqa: E402
from k210_streaming.losses import sequence_pit  # noqa: E402
from k210_streaming.pipeline import (  # noqa: E402
    BlockSeparator,
    FeedbackState,
    ideal_ratio_masks,
    predict_masks_autoregressive,
    separate_blocks,
)

CFG = FrontendConfig()


class SpyCore:
    """Lõi giả: ghi lại ảnh đầu vào, trả mặt nạ phụ thuộc đầu vào để phản hồi có nội dung."""

    def __init__(self):
        self.inputs = []

    def __call__(self, x):
        self.inputs.append(x.detach().clone())
        mix = x[:, :1]
        return torch.cat([torch.sigmoid(mix - 0.5), torch.sigmoid(0.5 - mix), 0.3 * torch.ones_like(mix)], dim=1)


def _wav(seconds=2.0, batch=2, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return 0.1 * torch.randn(batch, int(seconds * 8000), generator=gen)


def test_right_half_is_zero_without_profile():
    core = SpyCore()
    separate_blocks(core, _wav(), CFG, autoregressive_rgb=True)
    for x in core.inputs:
        assert torch.count_nonzero(x[:, 1:, :, 16:]) == 0
    assert torch.count_nonzero(core.inputs[0][:, 1:]) == 0
    assert torch.count_nonzero(core.inputs[1][:, 1:, :, :16]) > 0


def test_profile_fills_right_half_and_is_constant_in_time():
    core = SpyCore()
    separate_blocks(core, _wav(), CFG, autoregressive_rgb=True, profile_feedback=True)
    assert torch.count_nonzero(core.inputs[0][:, 1:]) == 0
    right = core.inputs[2][:, 1:, :, 16:]
    assert torch.count_nonzero(right) > 0
    assert torch.equal(right, right[..., :1].expand_as(right))


def test_profile_freezes_when_channel_is_silent():
    like = torch.zeros(1)
    state = FeedbackState(1, CFG, like, profile_feedback=True)
    mix = torch.ones(1, 1, 128, 32)
    loud = torch.zeros(1, 3, 128, 16)
    loud[:, 0] = 0.9
    loud[:, 1] = 0.8
    state.update(mix, loud)
    kept = state.profile.clone()
    assert bool(state.ready.all())
    quiet = loud.clone()
    quiet[:, 1] = 0.01  # kênh 1 im lặng, kênh 0 vẫn nói
    state.update(mix, quiet)
    assert torch.equal(state.profile[:, 1], kept[:, 1])
    assert torch.allclose(state.profile[:, 0], kept[:, 0])
    louder = loud.clone()
    louder[:, 1] = 0.4
    state.update(mix, louder)
    expected = 0.875 * kept[:, 1] + 0.125 * 0.4
    assert torch.allclose(state.profile[:, 1], expected)


def test_oracle_feedback_replaces_prediction():
    wav = _wav()
    spec = analyze(wav, CFG)
    frames = spec.shape[-1]
    oracle = torch.rand(2, 3, 128, frames, generator=torch.Generator().manual_seed(1))
    core = SpyCore()
    predict_masks_autoregressive(core, spec, CFG, oracle_masks=oracle, oracle_prob=1.0)
    assert torch.equal(core.inputs[1][:, 1:, :, :16], oracle[:, :2, :, :16])
    assert torch.equal(core.inputs[2][:, 1:, :, :16], oracle[:, :2, :, 16:32])
    free = SpyCore()
    predict_masks_autoregressive(free, spec, CFG, oracle_masks=oracle, oracle_prob=0.0)
    plain = SpyCore()
    predict_masks_autoregressive(plain, spec, CFG)
    assert all(torch.equal(a, b) for a, b in zip(free.inputs, plain.inputs))


def test_oracle_first_forces_oracle_after_block0():
    wav = _wav()
    spec = analyze(wav, CFG)
    oracle = torch.rand(2, 3, 128, spec.shape[-1], generator=torch.Generator().manual_seed(3))
    core = SpyCore()
    predict_masks_autoregressive(core, spec, CFG, oracle_masks=oracle, oracle_prob=1e-9, oracle_first=True)
    assert torch.equal(core.inputs[1][:, 1:, :, :16], oracle[:, :2, :, :16])
    assert not torch.equal(core.inputs[2][:, 1:, :, :16], oracle[:, :2, :, 16:32])


def test_streaming_separator_matches_batch_path():
    wav = _wav(seconds=1.7, batch=1)
    for profile in (False, True):
        batch_core, stream_core = SpyCore(), SpyCore()
        est, _ = separate_blocks(batch_core, wav, CFG, autoregressive_rgb=True, profile_feedback=profile)
        sep = BlockSeparator(stream_core, CFG, autoregressive_rgb=True, profile_feedback=profile)
        pieces = [sep.push(chunk) for chunk in wav.split(1000, dim=-1)]
        stream = torch.cat(pieces + [sep.flush()], dim=-1)
        assert stream.shape == est.shape
        assert torch.allclose(stream, est, atol=1e-5)
        assert len(batch_core.inputs) == len(stream_core.inputs)
        assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(batch_core.inputs, stream_core.inputs))


def test_oracle_masks_follow_output_channel_order():
    """Cách xếp mặt nạ đúng theo kênh đầu ra dùng trong DistillLightningModule._sequence_objective."""
    gen = torch.Generator().manual_seed(2)
    target = 0.1 * torch.randn(2, 3, 8000, generator=gen)
    order = torch.tensor([[2, 0, 1], [1, 2, 0]])  # kênh đầu ra j chứa nguồn order[b, j]
    estimate = target.gather(1, order[:, :, None].expand_as(target))
    mixture = target.sum(dim=1)
    _, _, chosen = sequence_pit(estimate, target)
    ref_masks = ideal_ratio_masks(mixture, target, CFG)
    slot_to_ref = torch.argsort(chosen, dim=1)
    oracle = ref_masks.gather(1, slot_to_ref[:, :, None, None].expand_as(ref_masks))
    assert torch.equal(slot_to_ref, order)
    for b in range(2):
        for j in range(3):
            assert torch.equal(oracle[b, j], ref_masks[b, order[b, j]])
    assert float(ref_masks.min()) >= 0.0 and float(ref_masks.max()) <= 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
