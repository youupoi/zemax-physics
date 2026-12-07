"""B：仅使用真实波前 MSE 监督的基线配置。"""

from pathlib import Path

from config import MODEL_FEATURES
from shape_experiment.config import DEFAULT_OUTPUT as DEFAULT_SOURCE_OUTPUT


EPOCHS = 200
BATCH_SIZE = 16
CHECKPOINT_INTERVAL_STEPS = 25
LEARNING_RATE = 1e-4
EARLY_STOP_PATIENCE = 15
EARLY_STOP_MIN_DELTA = 1e-6
NUM_WORKERS = 0


DEFAULT_OUTPUT = Path("experiments/B1_wavefront_mse_only_batch16_20261207")

LAMBDA_MSE = 1.0
