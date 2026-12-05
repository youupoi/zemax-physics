"""S1 有监督训练、验证、断点续训和最佳权重测试入口。"""

import json
import hashlib
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import FoucaultGroupDataset, group_format, load_index_batch
from experiment_common.data import (
    load_source_data_contract as _load_source_data_contract,
    save_split_manifest as _save_split_manifest,
)
from experiment_common.state import (
    _atomic_torch_save,
    _capture_rng_state,
    _load_training_history,
    _restore_rng_state,
    _write_training_log,
)
from models import WavefrontUNet
from physics import DifferentiableFoucaultPropagator
from .config import (
    BATCH,
    CHECKPOINT_INTERVAL_STEPS,
    EPOCHS,
    FEATURES,
    LAMBDA_WAVE_MSE,
    LAMBDA_PHY_MSE,
    LAMBDA_TV,
    LR,
    MIN_DELTA,
    PATIENCE,
    WORKERS,
)
from .losses import supervised_losses
from .reporting import evaluate_test_set


LOG_FIELDS = (
    "epoch", "train_total", "train_wavefront_mse", "train_physics_mse", "train_tv",
    "val_total", "val_wavefront_mse", "val_physics_mse", "val_tv", "epoch_seconds",
)


def _evaluate_losses(model, loader, propagator, mask, device):
    model.eval()
    sums = {"total": 0.0, "wavefront_mse": 0.0, "physics_mse": 0.0, "tv": 0.0}
    count = 0
    with torch.no_grad():
        for norm, raw, pos, dirs, _names, gt in loader:
            norm = norm.to(device, non_blocking=device.type == "cuda")
            raw = raw.to(device, non_blocking=device.type == "cuda")
            pos = pos.to(device, non_blocking=device.type == "cuda")
            dirs = dirs.to(device, non_blocking=device.type == "cuda")
            gt = gt.to(device, non_blocking=device.type == "cuda")
            pred = model(norm)  # 训练、验证、测试均使用原始网络输出，不去 piston。
            total, loss_wave_mse, loss_phy_mse, loss_tv = supervised_losses(
                pred, gt, dirs, pos, raw, mask, propagator
            )
            batch_size = norm.shape[0]
            for key, value in zip(
                ("total", "wavefront_mse", "physics_mse", "tv"),
                (total, loss_wave_mse, loss_phy_mse, loss_tv),
            ):
                sums[key] += float(value.item()) * batch_size
            count += batch_size
    if count == 0:
        raise RuntimeError("验证数据集为空，无法计算监督验证损失。")
    return {key: value / count for key, value in sums.items()}


def train_supervised(
    output_dir,
    source_output_dir,
    groups,
    epochs=None,
    checkpoint_interval=CHECKPOINT_INTERVAL_STEPS,
    allow_resume=True,
):
    """执行未去 piston 的波前 MSE + 物理 MSE + TV 有监督训练。"""
    output_dir = Path(output_dir)
    source_output_dir = Path(source_output_dir)
    source_audit = source_output_dir / "forward_audit" / "forward_summary.json"
    audit_path = output_dir / "forward_audit" / "forward_summary.json"
    if not audit_path.is_file():
        raise FileNotFoundError(
            f"未找到 S1 的前向审计记录：{audit_path}。"
            f"先运行 `python run_supervised_experiment.py --phase all`，"
            "或通过主控脚本复用 U1 的审计结果。"
        )
    audit_summary = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit_summary.get("audit_pass", False):
        raise RuntimeError("物理前向模型审计未通过，已停止 S1 训练。")

    split, mean, std, groups_map = _load_source_data_contract(
        source_output_dir, groups
    )
    _save_split_manifest(output_dir, split)
    split_contract = json.dumps(
        {key: split[key] for key in ("train", "validation", "test")},
        sort_keys=True,
        separators=(",", ":"),
    )
    split_fingerprint = hashlib.sha256(split_contract.encode("utf-8")).hexdigest()
    train_groups = [groups_map[name] for name in split["train"]]
    val_groups = [groups_map[name] for name in split["validation"]]
    test_groups = [groups_map[name] for name in split["test"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前训练设备：{device}", flush=True)
    propagator = DifferentiableFoucaultPropagator().to(device).eval()
    mask = propagator.mask[None, None].float().to(device)
    train_dataset = FoucaultGroupDataset(
        train_groups, mean, std, include_gt=True
    )
    input_channels = train_dataset.input_channels
    pin_memory = device.type == "cuda"
    val_loader = DataLoader(
        FoucaultGroupDataset(val_groups, mean, std, include_gt=True),
        batch_size=BATCH, shuffle=False, num_workers=WORKERS,
        pin_memory=pin_memory,
    )
    n_epochs = int(epochs if epochs is not None else EPOCHS)
    if n_epochs < 1:
        raise ValueError("训练轮数必须大于或等于 1。")
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval 必须大于或等于 1。")

    train_dir = output_dir / "training"
    train_dir.mkdir(parents=True, exist_ok=True)
    best_path = train_dir / "best_model.pth"
    checkpoint_path = train_dir / "last_checkpoint.pth"
    log_path = train_dir / "training_log.csv"
    run_settings = {
        "experiment": "S1_supervised_wavefront_reconstruction",
        "objective": "raw wavefront MSE + intensity MSE + total variation",
        "loss_mode": "wavefront_mse_physics_mse_tv_v1",
        "wavefront_loss": "pupil-masked raw-wavefront MSE",
        "physics_loss": "pupil-masked intensity MSE",
        "lambda_wavefront_mse": LAMBDA_WAVE_MSE,
        "lambda_physics_mse": LAMBDA_PHY_MSE,
        "lambda_tv": LAMBDA_TV,
        "epochs_requested": n_epochs,
        "early_stop_patience": PATIENCE,
        "early_stop_min_delta": MIN_DELTA,
        "batch_size": BATCH,
        "checkpoint_interval_steps": int(checkpoint_interval),
        "learning_rate": LR,
        "model_features": FEATURES,
        "input_channels": input_channels,
        "dataset_format": group_format(train_groups[0]),
        "data_root": str(train_groups[0].resolve().parent),
        "device": str(device),
        "resume_supported": True,
        "resume_behavior": "resume from the latest batch checkpoint in this S1 output directory",
        "knife_boundary_mode": "strict comparison of float64 coordinate grids and original float64 knife positions",
        "physics_input_dtype_contract": "stored intensity float64; network-normalized intensity float32; knife position float64",
        "input_mean_train_only": mean,
        "input_std_train_only": std,
        "split_source": str(source_output_dir),
        "split_fingerprint": split_fingerprint,
        "forward_audit_source": str(source_audit if source_audit.is_file() else audit_path),
        "training_uses_gt": True,
        "training_gt_use": "pupil-masked raw-wavefront MSE term",
        "piston_removal_in_training": False,
        "piston_removal_in_validation": False,
        "piston_removal_in_testing": False,
        "checkpoint_selection": "minimum weighted validation total loss",
    }

    model = WavefrontUNet(
        in_channels=input_channels, init_features=FEATURES
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    global_step = 0
    history = []
    start_epoch = 1
    next_batch_idx = 0
    epoch_order = None
    epoch_sums = {
        key: 0.0 for key in ("total", "wavefront_mse", "physics_mse", "tv")
    }
    epoch_n_seen = 0
    epoch_elapsed_before_resume = 0.0

    if checkpoint_path.is_file() and allow_resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        old_settings = checkpoint.get("run_config", {})
        if old_settings.get("loss_mode") != run_settings["loss_mode"]:
            raise ValueError(
                "该检查点不是当前 MSE 目标的 S1 实验，不能续训；"
                "请使用新的输出目录从头训练。"
            )
        immutable_keys = (
            "lambda_wavefront_mse", "lambda_physics_mse", "lambda_tv", "batch_size",
            "learning_rate", "model_features", "input_channels", "dataset_format",
            "data_root", "input_mean_train_only", "input_std_train_only",
        )
        for key in immutable_keys:
            if key in old_settings and old_settings[key] != run_settings[key]:
                raise ValueError(
                    f"无法续训：参数 {key} 从 {old_settings[key]} 变为 {run_settings[key]}。"
                )
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if old_settings.get("split_source") and old_settings.get("split_source") != run_settings["split_source"]:
            raise ValueError("检查点对应的 U1 划分来源已改变，不能在不同数据划分上续训。")
        if old_settings.get("split_fingerprint") and old_settings["split_fingerprint"] != split_fingerprint:
            raise ValueError("S1 检查点的数据组划分与当前 U1 划分不同，不能续训。")
        start_epoch = int(checkpoint["epoch"])
        next_batch_idx = int(checkpoint.get("next_batch_idx", 0))
        epoch_order = checkpoint.get("epoch_order")
        if epoch_order is not None:
            epoch_order = torch.as_tensor(epoch_order, dtype=torch.long).cpu()
        global_step = int(checkpoint.get("global_step", 0))
        best_val = float(checkpoint.get("best_val", float("inf")))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        stale = int(checkpoint.get("stale", 0))
        history = checkpoint.get("history", [])
        epoch_sums = checkpoint.get("epoch_sums", epoch_sums)
        epoch_n_seen = int(checkpoint.get("epoch_n_seen", 0))
        epoch_elapsed_before_resume = float(
            checkpoint.get("epoch_elapsed_seconds", 0.0)
        )
        _restore_rng_state(checkpoint.get("rng_state"))
        print(
            f"从第 {start_epoch} 轮、第 {next_batch_idx + 1} 个批次继续 S1；"
            f"全局步数 {global_step}，设备 {device}。", flush=True,
        )
    elif checkpoint_path.is_file() and not allow_resume:
        raise FileExistsError(
            f"S1 检查点已存在：{checkpoint_path}。请使用 --resume 或新的输出目录。"
        )

    _write_training_log(log_path, history, fields=LOG_FIELDS)
    (train_dir / "run_config.json").write_text(
        json.dumps(run_settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def save_latest(epoch_number, batch_number, order, elapsed_before):
        _atomic_torch_save({
            "format_version": 1,
            "epoch": int(epoch_number),
            "next_batch_idx": int(batch_number),
            "epoch_order": None if order is None else order.cpu(),
            "global_step": int(global_step),
            "epoch_sums": dict(epoch_sums),
            "epoch_n_seen": int(epoch_n_seen),
            "epoch_elapsed_seconds": float(elapsed_before),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val": float(best_val),
            "best_epoch": int(best_epoch),
            "stale": int(stale),
            "history": history,
            "rng_state": _capture_rng_state(),
            "run_config": run_settings,
        }, checkpoint_path)

    batches_per_epoch = math.ceil(len(train_dataset) / BATCH)
    interrupted = False
    try:
        epoch = start_epoch
        while epoch <= n_epochs and stale < PATIENCE:
            if epoch_order is None:
                epoch_order = torch.randperm(len(train_dataset), device="cpu")
                next_batch_idx = 0
                epoch_sums = {key: 0.0 for key in epoch_sums}
                epoch_n_seen = 0
                epoch_elapsed_before_resume = 0.0
            elif len(epoch_order) != len(train_dataset):
                raise ValueError("检查点中的样本顺序与当前训练划分不一致。")

            save_latest(epoch, next_batch_idx, epoch_order, epoch_elapsed_before_resume)
            epoch_start = time.perf_counter()
            model.train()
            for batch_idx in range(next_batch_idx, batches_per_epoch):
                lo = batch_idx * BATCH
                hi = min(lo + BATCH, len(train_dataset))
                norm, raw, pos, dirs, gt = load_index_batch(
                    train_dataset, epoch_order[lo:hi]
                )
                tensors = (norm, raw, pos, dirs, gt)
                if pin_memory:
                    tensors = tuple(tensor.pin_memory() for tensor in tensors)
                norm, raw, pos, dirs, gt = (
                    tensor.to(device, non_blocking=pin_memory) for tensor in tensors
                )

                optimizer.zero_grad(set_to_none=True)
                pred = model(norm)  # 保留网络原始输出及其 piston。
                total, loss_wave_mse, loss_phy_mse, loss_tv = supervised_losses(
                    pred, gt, dirs, pos, raw, mask, propagator
                )
                if not torch.isfinite(total):
                    raise FloatingPointError(
                        f"第 {epoch} 轮、第 {batch_idx + 1} 批的总损失不是有限值。"
                    )
                total.backward()
                optimizer.step()

                batch_size = norm.shape[0]
                for key, value in zip(
                    ("total", "wavefront_mse", "physics_mse", "tv"),
                    (total, loss_wave_mse, loss_phy_mse, loss_tv),
                ):
                    epoch_sums[key] += float(value.detach().item()) * batch_size
                epoch_n_seen += batch_size
                global_step += 1
                next_batch_idx = batch_idx + 1
                if global_step % checkpoint_interval == 0:
                    elapsed = epoch_elapsed_before_resume + time.perf_counter() - epoch_start
                    save_latest(epoch, next_batch_idx, epoch_order, elapsed)
                    print(
                        f"已保存 S1 检查点：第 {epoch} 轮、第 {next_batch_idx}/"
                        f"{batches_per_epoch} 批，全局步数 {global_step}。", flush=True,
                    )

            denominator = max(epoch_n_seen, 1)
            train_means = {key: value / denominator for key, value in epoch_sums.items()}
            val_means = _evaluate_losses(model, val_loader, propagator, mask, device)
            elapsed = epoch_elapsed_before_resume + time.perf_counter() - epoch_start
            record = {
                "epoch": epoch,
                "train_total": train_means["total"],
                "train_wavefront_mse": train_means["wavefront_mse"],
                "train_physics_mse": train_means["physics_mse"],
                "train_tv": train_means["tv"],
                "val_total": val_means["total"],
                "val_wavefront_mse": val_means["wavefront_mse"],
                "val_physics_mse": val_means["physics_mse"],
                "val_tv": val_means["tv"],
                "epoch_seconds": elapsed,
            }
            history.append(record)

            if val_means["total"] < best_val - MIN_DELTA:
                best_val = val_means["total"]
                best_epoch = epoch
                stale = 0
                _atomic_torch_save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_total": best_val,
                    "val_wavefront_mse": val_means["wavefront_mse"],
                    "val_physics_mse": val_means["physics_mse"],
                    "val_tv": val_means["tv"],
                    "run_config": run_settings,
                }, best_path)
            else:
                stale += 1

            _write_training_log(log_path, history, fields=LOG_FIELDS)
            print(
                f"第 {epoch}/{n_epochs} 轮 | train wave-MSE/physics-MSE/TV/total="
                f"{train_means['wavefront_mse']:.6g}/{train_means['physics_mse']:.6g}/"
                f"{train_means['tv']:.6g}/{train_means['total']:.6g} | "
                f"val wave-MSE/physics-MSE/TV/total={val_means['wavefront_mse']:.6g}/"
                f"{val_means['physics_mse']:.6g}/{val_means['tv']:.6g}/"
                f"{val_means['total']:.6g} | 用时 {elapsed:.1f} 秒",
                flush=True,
            )

            next_epoch = epoch + 1
            epoch_order = None
            next_batch_idx = 0
            epoch_sums = {key: 0.0 for key in epoch_sums}
            epoch_n_seen = 0
            epoch_elapsed_before_resume = 0.0
            save_latest(next_epoch, 0, None, 0.0)
            epoch = next_epoch
            if stale >= PATIENCE:
                print(
                    f"S1 在第 {epoch - 1} 轮提前停止；最佳轮次为第 {best_epoch} 轮。",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        print(
            f"S1 训练已中断。最新检查点保存在 {checkpoint_path}；"
            "重新运行同一命令即可续训。", flush=True,
        )

    if interrupted:
        return {"interrupted": True, "checkpoint": str(checkpoint_path)}

    if not best_path.is_file():
        raise RuntimeError("训练尚未产生最佳权重，请检查训练轮数和检查点。")
    return evaluate_test_set(
        output_dir=output_dir,
        best_path=best_path,
        groups=groups,
        split=split,
        mean=mean,
        std=std,
        history=history,
        best_val=best_val,
        best_epoch=best_epoch,
    )


def evaluate_saved_model(output_dir, groups):
    """只评估 S1 已训练出的最佳模型，不修改 checkpoint。"""
    output_dir = Path(output_dir)
    train_dir = output_dir / "training"
    config_path = train_dir / "run_config.json"
    split_path = output_dir / "split_manifest.json"
    best_path = train_dir / "best_model.pth"
    for path in (config_path, split_path, best_path):
        if not path.is_file():
            raise FileNotFoundError(f"S1 测试所需文件不存在：{path}")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    history = _load_training_history(train_dir / "training_log.csv")
    if not history:
        raise RuntimeError("S1 训练日志为空，无法读取最佳轮次信息。")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    best_epoch = int(best_checkpoint.get("epoch", min(history, key=lambda row: row["val_total"])["epoch"]))
    best_val = float(best_checkpoint.get("val_total", min(history, key=lambda row: row["val_total"])["val_total"]))
    return evaluate_test_set(
        output_dir=output_dir,
        best_path=best_path,
        groups=groups,
        split=split,
        mean=float(run_config["input_mean_train_only"]),
        std=float(run_config["input_std_train_only"]),
        history=history,
        best_val=best_val,
        best_epoch=best_epoch,
    )
