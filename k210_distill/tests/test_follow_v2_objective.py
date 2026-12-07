"""Kiểm thử các sửa lỗi Follow v2: fixed_order_sequence_loss, tách batch 50/50 và metric val G/B."""
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from k210_streaming.losses import fixed_order_sequence_loss, sequence_pit  # noqa: E402
from look2hear.models.k210_u2net_stream import K210U2StreamNet  # noqa: E402
from look2hear.system.distill_litmodule import DistillLightningModule  # noqa: E402


def test_fixed_order_matches_sequence_pit_when_aligned():
    gen = torch.Generator().manual_seed(7)
    target = 0.1 * torch.randn(2, 3, 8192, generator=gen)
    est = target + 0.02 * torch.randn(2, 3, 8192, generator=gen)
    pit_loss, _, chosen = sequence_pit(est, target, block_samples=2048)
    fixed_loss = fixed_order_sequence_loss(est, target, block_samples=2048)
    assert torch.equal(chosen, torch.tensor([[0, 1, 2], [0, 1, 2]]))
    assert torch.allclose(pit_loss, fixed_loss, atol=1e-5)

    swapped = est[:, [1, 0, 2]]
    pit_swapped, _, _ = sequence_pit(swapped, target, block_samples=2048)
    fixed_swapped = fixed_order_sequence_loss(swapped, target, block_samples=2048)
    assert float(fixed_swapped) > float(pit_swapped) + 5.0


def test_split_follow_train_and_val_gb_metrics():
    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "distill-k210-u2net-ar-rgb-follow-v2-a100.yml",
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["datamodule"]["data_config"]["sample_rate"] = 8000

    model = K210U2StreamNet(**cfg["audionet"]["audionet_config"])
    lit = DistillLightningModule(audio_model=model, teacher_model=None, config=cfg)

    gen = torch.Generator().manual_seed(11)
    targets = 0.1 * torch.randn(4, 3, 8192, generator=gen)
    mixtures = targets.sum(dim=1) + 0.01 * torch.randn(4, 8192, generator=gen)
    batch = (mixtures, targets)

    # Train step với tách batch 50/50 + backward
    lit.train()
    lit.audio_model.set_qat(True)
    loss = lit._sequence_objective(batch, use_teacher=True)
    assert torch.isfinite(loss), f"Non-finite train loss: {loss}"
    loss.backward()
    grads = [p.grad for p in lit.audio_model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # Val step + metric đo trực tiếp G/B
    lit.eval()
    val_loss = lit._sequence_objective(batch, use_teacher=False)
    val_follow_loss, val_gb_swap_rate = lit._eval_gb_follow_metrics(batch)
    assert torch.isfinite(val_loss)
    assert torch.isfinite(val_follow_loss)
    assert 0.0 <= float(val_gb_swap_rate) <= 1.0


def test_rsan_v2_pit_warmup_and_ramp_schedule():
    from look2hear.models.k210_option_a import K210RSANStreamNet

    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "distill-k210-optA1-rsan-v2-a100.yml",
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["distill"]["enabled"] = False
    cfg["datamodule"]["data_config"]["sample_rate"] = 8000

    net_cfg = dict(cfg["audionet"]["audionet_config"])
    sr = int(net_cfg.pop("sample_rate", 8000))
    model = K210RSANStreamNet(sample_rate=sr, **net_cfg)
    lit = DistillLightningModule(audio_model=model, teacher_model=None, config=cfg)

    # 1. Kiểm tra lịch chính xác từng epoch: epochs 0..4 = 0.0, epochs 5..9 tăng tuyến tính 0.12 -> 0.60
    expected = {
        0: 0.0,
        1: 0.0,
        2: 0.0,
        3: 0.0,
        4: 0.0,
        5: 0.12,
        6: 0.24,
        7: 0.36,
        8: 0.48,
        9: 0.60,
        10: 0.60,
        50: 0.60,
    }
    for ep, exp_r in expected.items():
        got_r = lit._follow_batch_ratio(epoch=ep)
        assert abs(got_r - exp_r) < 1e-9, f"epoch={ep}: got {got_r}, expected {exp_r}"

    # 2. Kiểm tra luồng gọi thật vào K210RSANStreamNet:
    #    - Ở warm-up (epoch 0, 4): 1 lượt forward_with_details trên toàn batch với self_shuffle_order=None.
    #    - Ở sau warm-up (epoch 9): tách batch 2 lượt (1 lượt có self_shuffle_order != None, 1 lượt None).
    fast_rsan = K210RSANStreamNet(
        channels=(8, 16, 24),
        mid_channels=(6, 8, 12),
        bottleneck_ch=24,
        bottleneck_blocks=2,
        bptt_blocks=2,
        qat_enabled=False,
    )
    lit_fast = DistillLightningModule(audio_model=fast_rsan, teacher_model=None, config=cfg)
    gen = torch.Generator().manual_seed(29)
    targets = 0.08 * torch.randn(4, 3, 4096, generator=gen)
    mixtures = targets.sum(dim=1) + 0.005 * torch.randn(4, 4096, generator=gen)
    batch = (mixtures, targets)

    shuffle_calls = []
    orig_fwd = fast_rsan.forward_with_details

    def wrapped_fwd(*args, **kwargs):
        shuffle_calls.append(
            (args[0].shape[0], kwargs.get("self_shuffle_order") is not None)
        )
        return orig_fwd(*args, **kwargs)

    fast_rsan.forward_with_details = wrapped_fwd
    try:
        lit_fast.train()
        for warm_ep in (0, 4):
            shuffle_calls.clear()
            lit_fast.zero_grad()
            loss_w = lit_fast._sequence_objective(batch, use_teacher=True, epoch_override=warm_ep)
            assert torch.isfinite(loss_w)
            assert shuffle_calls == [(4, False)], f"Warm-up ep={warm_ep} unexpected calls: {shuffle_calls}"
            loss_w.backward()
            grads = [p.grad for p in fast_rsan.parameters() if p.grad is not None]
            assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

        shuffle_calls.clear()
        lit_fast.zero_grad()
        loss_f = lit_fast._sequence_objective(batch, use_teacher=True, epoch_override=9)
        assert torch.isfinite(loss_f)
        assert len(shuffle_calls) == 2
        assert shuffle_calls[0][1] is True and shuffle_calls[1][1] is False
        assert shuffle_calls[0][0] + shuffle_calls[1][0] == 4
        loss_f.backward()

        # Validation ở bất kỳ epoch nào cũng không dùng split-follow
        lit_fast.eval()
        shuffle_calls.clear()
        val_loss = lit_fast._sequence_objective(batch, use_teacher=False, epoch_override=9)
        assert torch.isfinite(val_loss)
        assert shuffle_calls == [(4, False)]
    finally:
        fast_rsan.forward_with_details = orig_fwd

    # 3. Kiểm tra biên: bsz=1, bsz=2 với tỉ lệ lẻ (0.12), step-only (ramp=0), và tham số âm không hợp lệ
    torch.manual_seed(1234)
    for bsz_edge in (1, 2):
        b_edge = (mixtures[:bsz_edge], targets[:bsz_edge])
        lit_fast.train()
        for _ in range(4):
            lit_fast.zero_grad()
            l_edge = lit_fast._sequence_objective(b_edge, use_teacher=False, epoch_override=5)
            assert torch.isfinite(l_edge)
            l_edge.backward()

    cfg_step = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_step["sequence"]["oracle_feedback"]["follow_ramp_epochs"] = 0
    lit_step = DistillLightningModule(audio_model=fast_rsan, teacher_model=None, config=cfg_step)
    assert lit_step._follow_batch_ratio(epoch=4) == 0.0
    assert abs(lit_step._follow_batch_ratio(epoch=5) - 0.6) < 1e-9

    cfg_null = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_null["sequence"]["oracle_feedback"]["follow_warmup_epochs"] = None
    cfg_null["sequence"]["oracle_feedback"]["follow_ramp_epochs"] = None
    lit_null = DistillLightningModule(audio_model=fast_rsan, teacher_model=None, config=cfg_null)
    assert lit_null.follow_warmup_epochs == 0 and lit_null.follow_ramp_epochs == 0

    cfg_full_follow = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_full_follow["sequence"]["oracle_feedback"]["follow_batch_ratio"] = 1.0
    cfg_full_follow["sequence"]["oracle_feedback"]["follow_warmup_epochs"] = 0
    cfg_full_follow["sequence"]["oracle_feedback"]["follow_ramp_epochs"] = 0
    lit_full = DistillLightningModule(audio_model=fast_rsan, teacher_model=None, config=cfg_full_follow)
    full_calls = []
    orig_fwd_full = fast_rsan.forward_with_details

    def spy_full_fwd(*args, **kwargs):
        full_calls.append((int(args[0].shape[0]), kwargs.get("self_shuffle_order") is not None))
        return orig_fwd_full(*args, **kwargs)

    fast_rsan.forward_with_details = spy_full_fwd
    try:
        lit_full.train()
        lit_full.zero_grad()
        l_full = lit_full._sequence_objective(batch, use_teacher=False, epoch_override=0)
        assert torch.isfinite(l_full)
        assert full_calls == [(4, True)], f"Expected 100% follow (4, True) at ratio=1.0, got {full_calls}"
    finally:
        fast_rsan.forward_with_details = orig_fwd_full

    for bad_patch in (
        {"follow_warmup_epochs": -1},
        {"follow_ramp_epochs": -2},
        {"follow_warmup_epochs": True},
        {"follow_ramp_epochs": 2.5},
        {"follow_batch_ratio": True},
        {"follow_batch_ratio": float("nan")},
        {"follow_batch_ratio": 1.5},
        {"follow_batch_ratio": -0.1},
    ):
        cfg_bad = yaml.safe_load(yaml.safe_dump(cfg))
        cfg_bad["sequence"]["oracle_feedback"].update(bad_patch)
        try:
            DistillLightningModule(audio_model=fast_rsan, teacher_model=None, config=cfg_bad)
            raise AssertionError(f"Expected ValueError for {bad_patch}")
        except ValueError:
            pass


def test_ar_rgb_pit_warmup_does_not_fall_back_to_irm_oracle():
    """Hồi quy lỗi đảo ngược warm-up trên `K210U2StreamNet` (`autoregressive_rgb=True`):
    khi `follow_batch_ratio > 0` kèm `follow_warmup_epochs > 0` và `prob_start = 1.0`,
    ở các epoch warm-up (`follow_ratio == 0.0`) KHÔNG được rơi sang nhánh legacy IRM 100%."""
    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "distill-k210-u2net-ar-rgb-selfshuffle-a100.yml",
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["distill"]["enabled"] = False
    cfg["datamodule"]["data_config"]["sample_rate"] = 8000
    cfg["sequence"]["oracle_feedback"]["follow_warmup_epochs"] = 5
    cfg["sequence"]["oracle_feedback"]["follow_ramp_epochs"] = 5

    net_cfg = dict(cfg["audionet"]["audionet_config"])
    sr = int(net_cfg.pop("sample_rate", 8000))
    net_cfg["channels"] = [4, 8, 12]
    net_cfg["mid_channels"] = [4, 6, 8]
    net_cfg["bottleneck_ch"] = 16
    model = K210U2StreamNet(sample_rate=sr, **net_cfg)
    lit = DistillLightningModule(audio_model=model, teacher_model=None, config=cfg)

    gen = torch.Generator().manual_seed(41)
    targets = 0.08 * torch.randn(4, 3, 4096, generator=gen)
    mixtures = targets.sum(dim=1) + 0.005 * torch.randn(4, 4096, generator=gen)
    batch = (mixtures, targets)

    calls = []
    orig_fwd = model.forward_with_details

    def spy_ar_fwd(*args, **kwargs):
        calls.append(
            (
                int(args[0].shape[0]),
                kwargs.get("oracle_masks") is not None,
                float(kwargs.get("oracle_prob", 0.0)),
                kwargs.get("self_shuffle_order") is not None,
            )
        )
        return orig_fwd(*args, **kwargs)

    model.forward_with_details = spy_ar_fwd
    try:
        lit.train()
        for warm_ep in (0, 4):
            calls.clear()
            lit.zero_grad()
            loss_w = lit._sequence_objective(batch, use_teacher=False, epoch_override=warm_ep)
            assert torch.isfinite(loss_w)
            # Trong warm-up, model(mixture) chạy tự do 100%: oracle_masks=None, oracle_prob=0.0, self_shuffle=False
            assert calls == [(4, False, 0.0, False)], (
                f"AR-RGB warm-up ep={warm_ep} leaked into legacy IRM oracle branch: {calls}"
            )
            loss_w.backward()

        calls.clear()
        lit.zero_grad()
        loss_r = lit._sequence_objective(batch, use_teacher=False, epoch_override=9)
        assert torch.isfinite(loss_r)
        # Sau ramp (ratio=0.7 trên bsz=4 -> n_follow=3 self-shuffle, n_free=1 free-running, không dùng IRM)
        assert calls == [(3, False, 1.0, True), (1, False, 0.0, False)], f"Unexpected ramp calls: {calls}"
        loss_r.backward()
    finally:
        model.forward_with_details = orig_fwd


def test_rsan_v2_lightning_trainer_multi_epoch_lifecycle():
    """Chạy thật `pl.Trainer.fit` qua 4 epoch (0..3) để chứng minh vòng đời Lightning tự chuyển từ
    PIT warm-up (epochs 0..1) sang ramp `self_mask_shuffle` (epochs 2..3) và bật QAT đúng mốc."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, TensorDataset
    from look2hear.models.k210_option_a import K210RSANStreamNet

    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "distill-k210-optA1-rsan-v2-a100.yml",
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["distill"]["enabled"] = False
    cfg["sequence"]["oracle_feedback"]["follow_warmup_epochs"] = 2
    cfg["sequence"]["oracle_feedback"]["follow_ramp_epochs"] = 2
    cfg["distill"]["qat_start_epoch"] = 3
    cfg["datamodule"]["data_config"]["sample_rate"] = 8000

    tiny_model = K210RSANStreamNet(
        channels=(4, 8, 12),
        mid_channels=(4, 6, 8),
        bottleneck_ch=16,
        bottleneck_blocks=1,
        bptt_blocks=2,
        qat_enabled=False,
    )
    gen = torch.Generator().manual_seed(73)
    # batch_size=10 nên ở epoch 2 (follow_ratio=0.30) có n_follow = 10 * 0.30 = 3 (tất định 100%)
    tgt_tr = 0.08 * torch.randn(10, 3, 4096, generator=gen)
    mix_tr = tgt_tr.sum(dim=1) + 0.005 * torch.randn(10, 4096, generator=gen)
    train_loader = DataLoader(TensorDataset(mix_tr, tgt_tr), batch_size=10, shuffle=False)
    val_loader = DataLoader(TensorDataset(mix_tr[:2], tgt_tr[:2]), batch_size=2, shuffle=False)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)

    lit = DistillLightningModule(
        audio_model=tiny_model,
        teacher_model=None,
        optimizer=opt,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=val_loader,
        config=cfg,
    )

    epoch_trace = {}
    orig_fwd = tiny_model.forward_with_details

    def spy_fwd(*args, **kwargs):
        if tiny_model.training:
            ep = int(lit.current_epoch)
            epoch_trace.setdefault(ep, []).append(
                (int(args[0].shape[0]), kwargs.get("self_shuffle_order") is not None)
            )
        return orig_fwd(*args, **kwargs)

    tiny_model.forward_with_details = spy_fwd

    qat_trace = {}
    orig_epoch_start = lit.on_train_epoch_start

    def spy_epoch_start():
        orig_epoch_start()
        qat_trace[int(lit.current_epoch)] = (bool(tiny_model.qat_enabled), lit._follow_batch_ratio())

    lit.on_train_epoch_start = spy_epoch_start

    trainer = pl.Trainer(
        max_epochs=4,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(lit)

    for ep in (0, 1):
        assert epoch_trace[ep] == [(10, False)], f"Epoch {ep} should be pure PIT warm-up, got {epoch_trace[ep]}"
        assert qat_trace[ep] == (False, 0.0), f"Unexpected qat/ratio at epoch {ep}: {qat_trace[ep]}"
    assert epoch_trace[2] == [(3, True), (7, False)], f"Unexpected split at epoch 2: {epoch_trace[2]}"
    assert qat_trace[2][0] is False and abs(qat_trace[2][1] - 0.30) < 1e-9
    assert epoch_trace[3] == [(6, True), (4, False)], f"Unexpected split at epoch 3: {epoch_trace[3]}"
    assert qat_trace[3][0] is True and abs(qat_trace[3][1] - 0.60) < 1e-9
    assert "val_rsan_score/dataloader_idx_0" in trainer.callback_metrics
    assert torch.isfinite(trainer.callback_metrics["val_rsan_score/dataloader_idx_0"])


if __name__ == "__main__":
    test_fixed_order_matches_sequence_pit_when_aligned()
    print("PASS test_fixed_order_matches_sequence_pit_when_aligned")
    test_split_follow_train_and_val_gb_metrics()
    print("PASS test_split_follow_train_and_val_gb_metrics")
    test_rsan_v2_pit_warmup_and_ramp_schedule()
    print("PASS test_rsan_v2_pit_warmup_and_ramp_schedule")
    test_ar_rgb_pit_warmup_does_not_fall_back_to_irm_oracle()
    print("PASS test_ar_rgb_pit_warmup_does_not_fall_back_to_irm_oracle")
    test_rsan_v2_lightning_trainer_multi_epoch_lifecycle()
    print("PASS test_rsan_v2_lightning_trainer_multi_epoch_lifecycle")
