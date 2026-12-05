"""MSE-only baseline 的训练、验证、断点续训和测试流程。"""

import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import WavefrontOnlyDataset, group_format
from experiment_common.data import (
    load_source_data_contract,
    save_split_manifest,
)
from experiment_common.losses import masked_mse
from experiment_common.masks import pupil_mask_numpy
from experiment_common.state import (
    _atomic_torch_save,
    _capture_rng_state,
    _load_training_history,
    _restore_rng_state,
    _write_training_log,
)
from models import WavefrontUNet
from supervised_experiment.reporting import evaluate_test_set
from .config import (
    BATCH_SIZE,
    CHECKPOINT_INTERVAL_STEPS,
    EPOCHS,
    EARLY_STOP_MIN_DELTA,
    EARLY_STOP_PATIENCE,
    LAMBDA_MSE,
    LEARNING_RATE,
    MODEL_FEATURES,
    NUM_WORKERS,
)


LOG_FIELDS = ("epoch", "train_mse", "val_mse", "epoch_seconds")


def _split_fingerprint(split):
    payload = json.dumps(
        {key: split[key] for key in ("train", "validation", "test")},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _evaluate_mse(model, loader, mask, device):
    """按原始预测值计算验证集光瞳内 MSE，不移除 piston。"""
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for norm, gt, _names in loader:
            norm = norm.to(device, non_blocking=device.type == "cuda")
            gt = gt.to(device, non_blocking=device.type == "cuda")
            loss = masked_mse(model(norm), gt, mask)
            batch_size = norm.shape[0]
            total += float(loss.item()) * batch_size
            count += batch_size
    if not count:
        raise RuntimeError("验证集为空，无法计算验证 MSE。")
    return total / count


def train_mse_baseline(
    output_dir,
    source_output_dir,
    groups,
    epochs=None,
    checkpoint_interval=CHECKPOINT_INTERVAL_STEPS,
    allow_resume=True,
):
    """仅使用原始波前监督 MSE 训练；物理损失和 TV 均不参与。"""
    output_dir = Path(output_dir)
    source_output_dir = Path(source_output_dir)
    split, mean, std, groups_map = load_source_data_contract(
        source_output_dir, groups
    )
    save_split_manifest(output_dir, split)
    fingerprint = _split_fingerprint(split)
    train_groups = [groups_map[name] for name in split["train"]]
    val_groups = [groups_map[name] for name in split["validation"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前 MSE-only baseline 训练设备：{device}", flush=True)
    mask = torch.from_numpy(pupil_mask_numpy())[None, None].float().to(device)
    train_dataset = WavefrontOnlyDataset(train_groups, mean, std)
    input_channels = train_dataset.input_channels
    val_loader = DataLoader(
        WavefrontOnlyDataset(val_groups, mean, std),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    requested_epochs = int(epochs if epochs is not None else EPOCHS)
    if requested_epochs < 1:
        raise ValueError("训练轮数必须大于或等于 1。")
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval 必须大于或等于 1。")

    train_dir = output_dir / "training"
    train_dir.mkdir(parents=True, exist_ok=True)
    best_path = train_dir / "best_model.pth"
    checkpoint_path = train_dir / "last_checkpoint.pth"
    log_path = train_dir / "training_log.csv"
    run_settings = {
        "experiment": "B1_supervised_wavefront_mse_only",
        "objective": "pupil-masked raw-wavefront MSE only",
        "loss_mode": "wavefront_mse_only_v1",
        "wavefront_loss": "pupil-masked raw-wavefront MSE",
        "lambda_mse": LAMBDA_MSE,
        "lambda_phy": 0.0,
        "lambda_tv": 0.0,
        "epochs_requested": requested_epochs,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "early_stop_min_delta": EARLY_STOP_MIN_DELTA,
        "batch_size": BATCH_SIZE,
        "checkpoint_interval_steps": int(checkpoint_interval),
        "learning_rate": LEARNING_RATE,
        "model_features": MODEL_FEATURES,
        "input_channels": input_channels,
        "dataset_format": group_format(train_groups[0]),
        "data_root": str(train_groups[0].resolve().parent),
        "device": str(device),
        "resume_supported": True,
        "input_mean_train_only": mean,
        "input_std_train_only": std,
        "split_source": str(source_output_dir),
        "split_fingerprint": fingerprint,
        "training_uses_gt": True,
        "training_gt_use": "pupil-masked raw-wavefront MSE only",
        "training_loss_definition": "mean squared raw-wavefront residual over pupil pixels, in squared waves",
        "piston_removal_in_training": False,
        "piston_removal_in_validation": False,
        "piston_removal_in_testing": False,
        "physics_loss_used": False,
        "tv_loss_used": False,
        "checkpoint_selection": "minimum validation raw-wavefront MSE",
    }

    model = WavefrontUNet(
        in_channels=input_channels, init_features=MODEL_FEATURES
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    global_step = 0
    history = []
    start_epoch = 1
    next_batch_idx = 0
    epoch_order = None
    epoch_mse_sum = 0.0
    epoch_n_seen = 0
    epoch_elapsed_before_resume = 0.0

    if checkpoint_path.is_file() and allow_resume:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        old_settings = checkpoint.get("run_config", {})
        if old_settings.get("loss_mode") != run_settings["loss_mode"]:
            raise ValueError(
                "该检查点不是当前 MSE baseline，不能续训；"
                "请使用新的输出目录从头训练。"
            )
        immutable_keys = (
            "lambda_mse", "lambda_phy", "lambda_tv", "batch_size",
            "learning_rate", "model_features", "input_mean_train_only",
            "input_std_train_only", "split_fingerprint", "input_channels",
            "dataset_format", "data_root",
        )
        for key in immutable_keys:
            if key in old_settings and old_settings[key] != run_settings[key]:
                raise ValueError(
                    f"无法续训：参数 {key} 从 {old_settings[key]} 变为 {run_settings[key]}。"
                )
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if old_settings.get("split_source") and old_settings["split_source"] != run_settings["split_source"]:
            raise ValueError("检查点的数据划分来源已改变，不能在不同数据契约上续训。")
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
        epoch_mse_sum = float(checkpoint.get("epoch_mse_sum", 0.0))
        epoch_n_seen = int(checkpoint.get("epoch_n_seen", 0))
        epoch_elapsed_before_resume = float(
            checkpoint.get("epoch_elapsed_seconds", 0.0)
        )
        _restore_rng_state(checkpoint.get("rng_state"))
        print(
            f"从第 {start_epoch} 轮、第 {next_batch_idx + 1} 个批次继续 B1；"
            f"全局步数 {global_step}，设备 {device}。",
            flush=True,
        )
    elif checkpoint_path.is_file() and not allow_resume:
        raise FileExistsError(
            f"B1 检查点已存在：{checkpoint_path}。请使用 --resume 或新的输出目录。"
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
            "epoch_mse_sum": float(epoch_mse_sum),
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

    batches_per_epoch = math.ceil(len(train_dataset) / BATCH_SIZE)
    interrupted = False
    epoch_start = None
    try:
        epoch = start_epoch
        while epoch <= requested_epochs and stale < EARLY_STOP_PATIENCE:
            if epoch_order is None:
                epoch_order = torch.randperm(len(train_dataset), device="cpu")
                next_batch_idx = 0
                epoch_mse_sum = 0.0
                epoch_n_seen = 0
                epoch_elapsed_before_resume = 0.0
            elif len(epoch_order) != len(train_dataset):
                raise ValueError("检查点中的样本顺序与当前训练集不一致。")

            save_latest(epoch, next_batch_idx, epoch_order, epoch_elapsed_before_resume)
            epoch_start = time.perf_counter()
            model.train()
            for batch_idx in range(next_batch_idx, batches_per_epoch):
                lo = batch_idx * BATCH_SIZE
                hi = min(lo + BATCH_SIZE, len(train_dataset))
                items = [train_dataset[int(index)] for index in epoch_order[lo:hi]]
                norm = torch.stack([item[0] for item in items])
                gt = torch.stack([item[1] for item in items])
                if device.type == "cuda":
                    norm, gt = norm.pin_memory(), gt.pin_memory()
                norm = norm.to(device, non_blocking=device.type == "cuda")
                gt = gt.to(device, non_blocking=device.type == "cuda")

                optimizer.zero_grad(set_to_none=True)
                pred = model(norm)  # 直接使用原始网络输出，不移除 piston。
                loss_mse = masked_mse(pred, gt, mask)
                if not torch.isfinite(loss_mse):
                    raise FloatingPointError(
                        f"第 {epoch} 轮、第 {batch_idx + 1} 批的 MSE 损失不是有限值。"
                    )
                loss_mse.backward()
                optimizer.step()

                batch_size = norm.shape[0]
                epoch_mse_sum += float(loss_mse.detach().item()) * batch_size
                epoch_n_seen += batch_size
                global_step += 1
                next_batch_idx = batch_idx + 1
                if global_step % checkpoint_interval == 0:
                    elapsed = epoch_elapsed_before_resume + time.perf_counter() - epoch_start
                    save_latest(epoch, next_batch_idx, epoch_order, elapsed)
                    print(
                        f"已保存 B1 检查点：第 {epoch} 轮、第 {next_batch_idx}/"
                        f"{batches_per_epoch} 批，全局步数 {global_step}。",
                        flush=True,
                    )

            train_mse = epoch_mse_sum / max(epoch_n_seen, 1)
            val_mse = _evaluate_mse(model, val_loader, mask, device)
            elapsed = epoch_elapsed_before_resume + time.perf_counter() - epoch_start
            history.append({
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "epoch_seconds": elapsed,
            })

            if val_mse < best_val - EARLY_STOP_MIN_DELTA:
                best_val = val_mse
                best_epoch = epoch
                stale = 0
                _atomic_torch_save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_mse": best_val,
                    "run_config": run_settings,
                }, best_path)
            else:
                stale += 1

            _write_training_log(log_path, history, fields=LOG_FIELDS)
            print(
                f"第 {epoch}/{requested_epochs} 轮 | train MSE={train_mse:.6g} | "
                f"val MSE={val_mse:.6g} | 用时 {elapsed:.1f} 秒",
                flush=True,
            )

            epoch += 1
            epoch_order = None
            next_batch_idx = 0
            epoch_mse_sum = 0.0
            epoch_n_seen = 0
            epoch_elapsed_before_resume = 0.0
            save_latest(epoch, 0, None, 0.0)
            if stale >= EARLY_STOP_PATIENCE:
                print(
                    f"B1 在第 {epoch - 1} 轮提前停止；最佳轮次为第 {best_epoch} 轮。",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        if epoch_order is not None:
            epoch_already_recorded = bool(
                history
                and int(history[-1]["epoch"]) == int(epoch)
                and next_batch_idx >= batches_per_epoch
            )
            if epoch_already_recorded:
                # 该轮验证与日志已提交，续训应从下一轮开始，避免重复记账。
                epoch += 1
                epoch_order = None
                next_batch_idx = 0
                epoch_mse_sum = 0.0
                epoch_n_seen = 0
                save_latest(epoch, 0, None, 0.0)
            else:
                elapsed = epoch_elapsed_before_resume
                if epoch_start is not None:
                    elapsed += time.perf_counter() - epoch_start
                save_latest(epoch, next_batch_idx, epoch_order, elapsed)
        print(
            f"B1 训练已中断。最新检查点保存在 {checkpoint_path}；"
            "重新运行相同命令并添加 --resume 即可续训。",
            flush=True,
        )

    if interrupted:
        return {"interrupted": True, "checkpoint": str(checkpoint_path)}
    if not best_path.is_file():
        raise RuntimeError("训练尚未生成最佳权重，请检查训练轮数和日志。")
    return _evaluate_saved_model(
        output_dir, groups, split=split, mean=mean, std=std, history=history,
        best_path=best_path, best_epoch=best_epoch, best_val=best_val,
    )


def _evaluate_saved_model(
    output_dir, groups, split=None, mean=None, std=None, history=None,
    best_path=None, best_epoch=None, best_val=None,
):
    """只加载最佳模型，按原始 piston 直接计算测试指标。"""
    output_dir = Path(output_dir)
    train_dir = output_dir / "training"
    config_path = train_dir / "run_config.json"
    split_path = output_dir / "split_manifest.json"
    best_path = Path(best_path) if best_path else train_dir / "best_model.pth"
    for path in (config_path, split_path, best_path):
        if not path.is_file():
            raise FileNotFoundError(f"B1 测试所需文件不存在：{path}")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    split = split or json.loads(split_path.read_text(encoding="utf-8"))
    history = history if history is not None else _load_training_history(
        train_dir / "training_log.csv"
    )
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    if best_epoch is None:
        best_epoch = int(checkpoint.get("epoch", 0))
    if best_val is None:
        best_val = float(checkpoint.get("val_mse", checkpoint.get("val_l1", float("nan"))))
    return evaluate_test_set(
        output_dir=output_dir,
        best_path=best_path,
        groups=groups,
        split=split,
        mean=float(mean if mean is not None else run_config["input_mean_train_only"]),
        std=float(std if std is not None else run_config["input_std_train_only"]),
        history=history,
        best_val=float(best_val),
        best_epoch=int(best_epoch),
        experiment_name=run_config.get(
            "experiment", "B1_supervised_wavefront_l1_only"
        ),
        title=(
            "MSE-Only Wavefront Baseline (Raw Piston Preserved)"
            if run_config.get("loss_mode") == "wavefront_mse_only_v1"
            else "L1-Only Wavefront Baseline (Raw Piston Preserved)"
        ),
        best_validation_metric=(
            "val_mse" if run_config.get("loss_mode") == "wavefront_mse_only_v1"
            else "val_l1"
        ),
    )


def evaluate_saved_model(output_dir, groups):
    """只评估 B1 已训练出的最佳模型。"""
    return _evaluate_saved_model(output_dir, groups)


# 保留旧 Python 导入名，避免外部脚本因函数重命名而失效；实际训练目标为 MSE。
train_l1_baseline = train_mse_baseline
