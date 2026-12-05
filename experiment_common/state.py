"""多个实验共用的原子 checkpoint、随机状态与 CSV 日志工具。"""

import csv
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch


_DEFAULT_LOG_FIELDS = (
    "epoch", "train_total", "train_physics_mse", "train_tv",
    "val_total", "val_physics_mse", "val_tv", "epoch_seconds",
)


def _atomic_torch_save(value, path):
    """先写唯一临时文件，再重试原子替换，避免覆盖有效检查点。"""
    path = Path(path)
    temp_path = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    torch.save(value, temp_path)
    delays = (0.2, 0.5, 1.0, 2.0, 3.0)
    for delay in (*delays, None):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError:
            if delay is None:
                raise PermissionError(
                    f"Windows 多次拒绝替换检查点 {path}。新检查点仍保存在 {temp_path}；"
                    "请确认没有其他训练进程、文件预览器或同步/杀毒程序占用目标文件后重试。"
                )
            time.sleep(delay)


def _capture_rng_state():
    """保存 Python、NumPy、CPU 和可用 CUDA 的随机数状态。"""
    state = {
        "torch_cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    """恢复 checkpoint 中的随机状态，并将 RNG 张量规范为 CPU ByteTensor。"""
    if not state:
        return
    cpu_state = state["torch_cpu"].detach().to(
        device="cpu", dtype=torch.uint8
    ).contiguous()
    torch.set_rng_state(cpu_state)
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = [
            rng_state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            for rng_state in state["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def _write_training_log(path, history, fields=None):
    """按调用实验指定的列安全重写训练 CSV；默认保留 U1 原字段。"""
    columns = tuple(fields) if fields is not None else _DEFAULT_LOG_FIELDS
    temp_path = Path(path).with_name(Path(path).name + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in history)
    os.replace(temp_path, path)


def _load_training_history(path):
    """动态读取 CSV 中的数值列，兼容 U1 和带监督损失的 S1 日志。"""
    if not Path(path).is_file():
        return []
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    history = []
    for row in rows:
        if not row.get("epoch"):
            continue
        history.append({
            key: (int(value) if key == "epoch" else float(value))
            for key, value in row.items()
            if value not in (None, "")
        })
    return history
