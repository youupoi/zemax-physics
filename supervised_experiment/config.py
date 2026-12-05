"""S1 有监督实验的专属配置。"""

from pathlib import Path

from shape_experiment.config import (
    BATCH_SIZE,
    CONFIG_EPOCHS,
    EARLY_STOP_MIN_DELTA,
    EARLY_STOP_PATIENCE,
    LEARNING_RATE,
    NUM_WORKERS,
)
from config import MODEL_FEATURES


DEFAULT_OUTPUT = Path(
    "experiments/S1_supervised_wavefront_mse_phy_tv_20261205"
)
DEFAULT_SOURCE_OUTPUT = Path("experiments/U1_unsupervised_shape_mse_20261205")

# 损失权重按本轮实验计划固定；不是自动调参结果。
LAMBDA_WAVE_MSE = 1.0
LAMBDA_PHY_MSE = 0.3
LAMBDA_TV = 0.05

EPOCHS = CONFIG_EPOCHS
PATIENCE = EARLY_STOP_PATIENCE
MIN_DELTA = EARLY_STOP_MIN_DELTA
LR = LEARNING_RATE
FEATURES = MODEL_FEATURES
BATCH = BATCH_SIZE
WORKERS = NUM_WORKERS
CHECKPOINT_INTERVAL_STEPS = 25
