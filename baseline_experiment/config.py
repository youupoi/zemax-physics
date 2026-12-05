"""MSE-only baseline 配置；网络与优化器设置沿用 S1。"""

from pathlib import Path

from supervised_experiment.config import (
    BATCH as BATCH_SIZE,
    CHECKPOINT_INTERVAL_STEPS,
    EPOCHS,
    FEATURES as MODEL_FEATURES,
    LR as LEARNING_RATE,
    MIN_DELTA as EARLY_STOP_MIN_DELTA,
    PATIENCE as EARLY_STOP_PATIENCE,
    WORKERS as NUM_WORKERS,
)


DEFAULT_OUTPUT = Path("experiments/B1_supervised_wavefront_mse_only_20261205")
DEFAULT_SOURCE_OUTPUT = Path("experiments/S1_supervised_wavefront_mse_phy_tv_20261205")

LAMBDA_MSE = 1.0
