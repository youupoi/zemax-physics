"""当前实验的训练、验证、测试评估及实验结果保存流程。"""

import json
import math
import time

import torch
from torch.utils.data import DataLoader

from config import RANDOM_SEED
from models import WavefrontUNet
from physics import DifferentiableFoucaultPropagator
from .config import (
    BATCH_SIZE, CONFIG_EPOCHS, EARLY_STOP_MIN_DELTA, EARLY_STOP_PATIENCE,
    LAMBDA_PHY, LAMBDA_TV, LEARNING_RATE, MODEL_FEATURES, NUM_WORKERS,
)
from .data import (
    ShadowDataset, _load_index_batch, make_split, training_input_stats,
)
from dataset import group_format
from experiment_common.data import load_split_manifest
from .losses import masked_tv, physics_mse_loss, zero_mean_pupil
from .reporting import evaluate_test_set
from .state import (
    _atomic_torch_save, _capture_rng_state, _load_training_history,
    _restore_rng_state, _write_training_log,
)


def evaluate_unsupervised(
    model, loader, propagator, mask, device, lambda_phy=LAMBDA_PHY,
    lambda_tv=LAMBDA_TV,
):
    """计算物理损失和可选 TV 项，不读取波前 GT。"""
    model.eval()
    sum_phy = 0.0
    sum_tv = 0.0
    count = 0
    with torch.no_grad():
        for norm, raw, pos, dirs, _names in loader:
            norm, raw = norm.to(device), raw.to(device)
            pos, dirs = pos.to(device), dirs.to(device)
            pred = zero_mean_pupil(model(norm), mask)
            phy = physics_mse_loss(pred, dirs, pos, raw, mask, propagator)
            batch = norm.shape[0]
            sum_phy += phy.item() * batch
            if lambda_tv != 0:
                sum_tv += masked_tv(pred, mask).item() * batch
            count += batch
    mean_phy = sum_phy / max(count, 1)
    mean_tv = sum_tv / max(count, 1)
    return mean_phy, mean_tv, lambda_phy * mean_phy + lambda_tv * mean_tv


def evaluate_saved_model(output_dir, groups):
    """用已有最佳权重单独重算测试集，不进入训练或续训。"""
    train_dir = output_dir / "training"
    best_path = train_dir / "best_model.pth"
    run_config_path = train_dir / "run_config.json"
    split_path = output_dir / "split_manifest.json"
    log_path = train_dir / "training_log.csv"
    for path in (best_path, run_config_path, split_path, log_path):
        if not path.is_file():
            raise FileNotFoundError(f"测试评估所需文件不存在：{path}")

    run_settings = json.loads(run_config_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    history = _load_training_history(log_path)
    if not history:
        raise RuntimeError(f"训练日志为空，无法确定最佳轮次：{log_path}")
    best_record = min(history, key=lambda row: row["val_total"])

    groups_by_name = {group.name: group for group in groups}
    missing = [name for name in split.get("test", []) if name not in groups_by_name]
    if missing:
        raise FileNotFoundError(
            f"测试划分中的数据组缺失，共 {len(missing)} 组；例如：{missing[:5]}"
        )
    test_groups = [groups_by_name[name] for name in split["test"]]
    if not test_groups:
        raise RuntimeError("保存的测试集划分为空。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前测试设备：{device}", flush=True)
    propagator = DifferentiableFoucaultPropagator().to(device).eval()
    mask = propagator.mask[None, None].float().to(device)
    test_dataset = ShadowDataset(
        test_groups,
        float(run_settings["input_mean_train_only"]),
        float(run_settings["input_std_train_only"]),
        include_gt=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
    )
    model = WavefrontUNet(
        in_channels=int(run_settings.get("input_channels", 4)),
        init_features=int(run_settings.get("model_features", MODEL_FEATURES))
    ).to(device)
    old_loss_mode = run_settings.get("loss_mode")
    return evaluate_test_set(
        model=model,
        best_path=best_path,
        test_loader=test_loader,
        propagator=propagator,
        mask=mask,
        device=device,
        pin_memory=device.type == "cuda",
        train_dir=train_dir,
        history=history,
        best_val=float(best_record["val_total"]),
        best_epoch=int(best_record["epoch"]),
        physics_loss_label=(
            "MSE"
            if old_loss_mode in ("physics_mse_tv_v1", "physics_mse_only_v1")
            else "MAE (legacy)"
        ),
    )


def train_unsupervised(output_dir, groups, epochs=None, checkpoint_interval=25,
                       allow_resume=True, split_source=None, lambda_tv=LAMBDA_TV):
    """执行无监督训练；可将 TV 权重设为零进行物理损失消融。"""
    lambda_tv = float(lambda_tv)
    if lambda_tv < 0:
        raise ValueError("lambda_tv 不能小于零。")
    # 训练前要求物理前向审计通过，避免在生成模型与物理模型不一致时优化网络。
    forward_summary = json.loads(
        (output_dir / "forward_audit" / "forward_summary.json").read_text(encoding="utf-8")
    )
    if not forward_summary.get("audit_pass", False):
        raise RuntimeError("物理前向模型审计未通过，已停止训练以避免使用不匹配的物理模型。")

    # 测试组在训练和验证期间保持隔离，训练完成并选定权重后才用于评估。
    if split_source is None:
        train_groups, val_groups, test_groups = make_split(groups)
        split_source_record = "generated with configured seed"
    else:
        split, split_source_path = load_split_manifest(split_source, groups)
        groups_by_name = {group.name: group for group in groups}
        train_groups = [groups_by_name[name] for name in split["train"]]
        val_groups = [groups_by_name[name] for name in split["validation"]]
        test_groups = [groups_by_name[name] for name in split["test"]]
        split_source_record = str(split_source_path.resolve())
    split_path = output_dir / "split_manifest.json"
    split_path.write_text(json.dumps({
        "seed": RANDOM_SEED,
        "train": [p.name for p in train_groups],
        "validation": [p.name for p in val_groups],
        "test": [p.name for p in test_groups],
        "reused_from": split_source_record if split_source is not None else None,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # 根据当前机器自动选择计算设备；传播器使用 float64 刀口元数据。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前训练设备：{device}", flush=True)
    propagator = DifferentiableFoucaultPropagator().to(device).eval()
    mask = propagator.mask[None, None].float().to(device)
    # 输入归一化统计量仅由训练组计算，避免验证集和测试集信息泄漏。
    mean, std = training_input_stats(train_groups, propagator.mask)
    train_dataset = ShadowDataset(train_groups, mean, std)
    input_channels = train_dataset.input_channels
    pin_memory = device.type == "cuda"
    val_loader = DataLoader(
        ShadowDataset(val_groups, mean, std), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        ShadowDataset(test_groups, mean, std, include_gt=True), batch_size=1,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory,
    )

    # 网络输出连续波前；piston 在损失计算前按光瞳均值规范置零。
    model = WavefrontUNet(
        in_channels=input_channels, init_features=MODEL_FEATURES
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    n_epochs = int(epochs if epochs is not None else CONFIG_EPOCHS)
    train_dir = output_dir / "training"
    train_dir.mkdir(parents=True, exist_ok=True)
    best_path = train_dir / "best_model.pth"
    checkpoint_path = train_dir / "last_checkpoint.pth"
    log_path = train_dir / "training_log.csv"

    is_physics_only = lambda_tv == 0.0
    experiment_name = (
        "U2_unsupervised_physics_only" if is_physics_only
        else "U1_unsupervised_wavefront_shape"
    )
    loss_mode = "physics_mse_only_v1" if is_physics_only else "physics_mse_tv_v1"
    run_settings = {
        "experiment": experiment_name,
        "objective": (
            "unsupervised wavefront-shape reconstruction with intensity MSE only; "
            "piston removed by pupil-mean gauge"
            if is_physics_only else
            "unsupervised wavefront-shape reconstruction with intensity MSE and TV; "
            "piston removed by pupil-mean gauge"
        ),
        "loss_mode": loss_mode,
        "physics_loss": "pupil-masked intensity MSE",
        "lambda_wavefront_mse": 0.0,
        "lambda_phy": LAMBDA_PHY,
        "lambda_physics_mse": LAMBDA_PHY,
        "lambda_tv": lambda_tv,
        "epochs_requested": n_epochs,
        "batch_size": BATCH_SIZE,
        "checkpoint_interval_steps": int(checkpoint_interval),
        "learning_rate": LEARNING_RATE,
        "model_features": MODEL_FEATURES,
        "input_channels": input_channels,
        "dataset_format": group_format(train_groups[0]),
        "data_root": str(train_groups[0].resolve().parent),
        "split_source": split_source_record,
        "device": str(device),
        "resume_supported": True,
        "resume_behavior": "auto-resume from the latest atomic checkpoint in this output directory",
        "knife_boundary_mode": "strict comparison of float64 coordinate grids and original float64 knife positions",
        "physics_input_dtype_contract": "stored intensity float64; network-normalized intensity float32; knife position float64",
        "input_mean_train_only": mean,
        "input_std_train_only": std,
        "lambda_selection": "initial pilot values retained from project config; not tuned on test labels",
        "training_uses_gt": False,
        "test_gt_used_only_after_checkpoint_selection": True,
    }
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval 必须大于或等于 1。")

    best_val = float("inf")
    best_epoch = 0
    stale = 0
    global_step = 0
    history = []
    start_epoch = 1
    next_batch_idx = 0
    epoch_order = None
    epoch_phy_sum = 0.0
    epoch_tv_sum = 0.0
    epoch_n_seen = 0
    epoch_elapsed_before_resume = 0.0

    # 检查点记录模型、优化器、批次位置和随机数状态，用于中断后续训。
    if checkpoint_path.is_file() and allow_resume:
        # 先在 CPU 载入，避免把 RNG ByteTensor 也映射到 CUDA 后无法恢复。
        # load_state_dict 会将模型与优化器状态放到各自参数所在的设备。
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        old_settings = checkpoint.get("run_config", {})
        if old_settings.get("loss_mode") != run_settings["loss_mode"]:
            raise ValueError(
                "该检查点不是当前 physics-MSE 实验格式，不能续训；"
                "请使用新的输出目录从头训练。"
            )
        if old_settings.get("knife_boundary_mode") != run_settings["knife_boundary_mode"]:
            raise ValueError(
                "该检查点使用了不同的刀口边界精度设置，无法继续训练；请指定新的输出目录从头开始。"
            )
        for key in ("batch_size", "learning_rate", "model_features", "input_channels",
                    "dataset_format", "data_root", "lambda_phy", "lambda_tv",
                    "input_mean_train_only", "input_std_train_only"):
            if key in old_settings and old_settings[key] != run_settings[key]:
                raise ValueError(
                    f"无法继续训练：参数 {key} 已从 {old_settings[key]} 变为 {run_settings[key]}。"
                )

        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if checkpoint.get("format_version") == 2:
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
            epoch_phy_sum = float(checkpoint.get("epoch_phy_sum", 0.0))
            epoch_tv_sum = float(checkpoint.get("epoch_tv_sum", 0.0))
            epoch_n_seen = int(checkpoint.get("epoch_n_seen", 0))
            epoch_elapsed_before_resume = float(checkpoint.get("epoch_elapsed_seconds", 0.0))
            _restore_rng_state(checkpoint.get("rng_state"))
            print(
                f"从第 {start_epoch} 轮、第 {next_batch_idx + 1} 个批次继续训练；"
                f"全局步数为 {global_step}，设备为 {device}。", flush=True,
            )
        else:
            # 兼容旧版“每个 epoch 完成后保存”的检查点，从下一个 epoch 继续。
            completed_epoch = int(checkpoint["epoch"])
            start_epoch = completed_epoch + 1
            best_val = float(checkpoint.get("best_val_total", float("inf")))
            best_epoch = int(checkpoint.get("best_epoch", completed_epoch))
            stale = int(checkpoint.get("stale_epochs", 0))
            history = _load_training_history(log_path)
            global_step = completed_epoch * math.ceil(len(train_dataset) / BATCH_SIZE)
            print(
                f"从旧版已完成轮次的检查点继续训练：第 {completed_epoch} 轮已完成，"
                f"将从第 {start_epoch} 轮开始，设备为 {device}。", flush=True,
            )
    elif checkpoint_path.is_file() and not allow_resume:
        raise FileExistsError(
            f"检查点已存在：{checkpoint_path}。若要从头开始，请指定其他 --output-dir。"
        )

    _write_training_log(log_path, history)
    (train_dir / "run_config.json").write_text(
        json.dumps(run_settings, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def save_latest(epoch_number, batch_number, order, phy_sum, tv_sum, n_seen, elapsed_before):
        """保存可从当前批次继续的训练状态。"""
        _atomic_torch_save({
            "format_version": 2,
            "epoch": int(epoch_number),
            "next_batch_idx": int(batch_number),
            "epoch_order": None if order is None else order.cpu(),
            "global_step": int(global_step),
            "epoch_phy_sum": float(phy_sum),
            "epoch_tv_sum": float(tv_sum),
            "epoch_n_seen": int(n_seen),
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
    # 每个 epoch 开始先保存状态；训练中按步数定期保存，缩小异常中断的回退范围。
    try:
        epoch = start_epoch
        while epoch <= n_epochs and stale < EARLY_STOP_PATIENCE:
            if epoch_order is None:
                epoch_order = torch.randperm(len(train_dataset), device="cpu")
                next_batch_idx = 0
                epoch_phy_sum = epoch_tv_sum = 0.0
                epoch_n_seen = 0
                epoch_elapsed_before_resume = 0.0
            elif len(epoch_order) != len(train_dataset):
                raise ValueError("检查点中的轮次样本顺序与当前训练集划分不一致。")

            # epoch 开始处保存模型和优化器状态；若随后中断，可从有效状态恢复。
            save_latest(epoch, next_batch_idx, epoch_order, epoch_phy_sum,
                        epoch_tv_sum, epoch_n_seen, epoch_elapsed_before_resume)
            epoch_start = time.perf_counter()
            model.train()
            for batch_idx in range(next_batch_idx, batches_per_epoch):
                # 根据已保存的 epoch 顺序取批次，保证续训不会重新随机排列样本。
                lo = batch_idx * BATCH_SIZE
                hi = min(lo + BATCH_SIZE, len(train_dataset))
                norm, raw, pos, dirs = _load_index_batch(train_dataset, epoch_order[lo:hi])
                if pin_memory:
                    norm, raw, pos, dirs = (
                        tensor.pin_memory() for tensor in (norm, raw, pos, dirs)
                    )
                norm = norm.to(device, non_blocking=pin_memory)
                raw = raw.to(device, non_blocking=pin_memory)
                pos = pos.to(device, non_blocking=pin_memory)
                dirs = dirs.to(device, non_blocking=pin_memory)

                optimizer.zero_grad(set_to_none=True)
                # 每幅预测波前先投影到零光瞳均值规范，以固定不可观测的 piston 自由度。
                pred = zero_mean_pupil(model(norm), mask)
                phy = physics_mse_loss(pred, dirs, pos, raw, mask, propagator)
                tv = masked_tv(pred, mask) if lambda_tv != 0 else phy.new_zeros(())
                # 训练不使用 GT；lambda_tv=0 时目标严格退化为物理 MSE。
                loss = LAMBDA_PHY * phy + lambda_tv * tv
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"第 {epoch} 轮、第 {batch_idx + 1} 个批次的训练损失不是有限值。")
                loss.backward()
                optimizer.step()

                batch = norm.shape[0]
                epoch_phy_sum += phy.detach().item() * batch
                epoch_tv_sum += tv.detach().item() * batch
                epoch_n_seen += batch
                global_step += 1
                next_batch_idx = batch_idx + 1

                # 定期保存批次级检查点，降低远程任务中断时需重跑的步数。
                if global_step % checkpoint_interval == 0:
                    elapsed = epoch_elapsed_before_resume + time.perf_counter() - epoch_start
                    save_latest(epoch, next_batch_idx, epoch_order, epoch_phy_sum,
                                epoch_tv_sum, epoch_n_seen, elapsed)
                    print(
                        f"已保存检查点：第 {epoch} 轮，第 {next_batch_idx}/{batches_per_epoch} 个批次，"
                        f"全局步数 {global_step}。",
                        flush=True,
                    )

            train_phy = epoch_phy_sum / max(epoch_n_seen, 1)
            train_tv = epoch_tv_sum / max(epoch_n_seen, 1)
            train_total = LAMBDA_PHY * train_phy + lambda_tv * train_tv
            # 用验证集的无监督目标选择检查点；此处同样不读取 GT。
            val_phy, val_tv, val_total = evaluate_unsupervised(
                model, val_loader, propagator, mask, device,
                lambda_phy=LAMBDA_PHY, lambda_tv=lambda_tv,
            )
            elapsed = epoch_elapsed_before_resume + time.perf_counter() - epoch_start
            record = {
                "epoch": epoch, "train_total": train_total,
                "train_physics_mse": train_phy,
                "train_tv": train_tv, "val_total": val_total,
                "val_physics_mse": val_phy,
                "val_tv": val_tv, "epoch_seconds": elapsed,
            }
            history.append(record)

            # 仅根据验证总损失更新最佳模型和早停计数。
            if val_total < best_val - EARLY_STOP_MIN_DELTA:
                best_val = val_total
                best_epoch = epoch
                stale = 0
                _atomic_torch_save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_total": best_val,
                    "val_physics_mse": val_phy,
                    "val_tv": val_tv,
                    "run_config": run_settings,
                }, best_path)
            else:
                stale += 1

            print(
                f"第 {epoch}/{n_epochs} 轮 | 训练：物理 MSE={train_phy:.7g}，总变差={train_tv:.7g}，"
                f"总损失={train_total:.7g} | 验证：物理 MSE={val_phy:.7g}，总变差={val_tv:.7g}，"
                f"总损失={val_total:.7g} | 用时 {elapsed:.1f} 秒",
                flush=True,
            )

            # 当前 epoch 完成后保存下一个 epoch 的起点，续训时不会重复该轮。
            next_epoch = epoch + 1
            save_latest(next_epoch, 0, None, 0.0, 0.0, 0, 0.0)
            _write_training_log(log_path, history)
            epoch = next_epoch
            epoch_order = None
            next_batch_idx = 0
            epoch_phy_sum = epoch_tv_sum = 0.0
            epoch_n_seen = 0
            epoch_elapsed_before_resume = 0.0
            if stale >= EARLY_STOP_PATIENCE:
                print(f"在第 {epoch - 1} 轮提前停止；最佳轮次为第 {best_epoch} 轮。", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print(
            f"训练已中断。最新检查点保存在 {checkpoint_path}；"
            "重新运行相同命令即可从已保存的批次继续。",
            flush=True,
        )

    if interrupted:
        # 中断时只返回检查点位置，不提前评估测试集或生成最终报告。
        return {"interrupted": True, "checkpoint": str(checkpoint_path)}

    # 训练结束后加载验证集选出的最佳权重，再对隔离的测试集做一次评估。
    return evaluate_test_set(
        model=model,
        best_path=best_path,
        test_loader=test_loader,
        propagator=propagator,
        mask=mask,
        device=device,
        pin_memory=pin_memory,
        train_dir=train_dir,
        history=history,
        best_val=best_val,
        best_epoch=best_epoch,
    )
