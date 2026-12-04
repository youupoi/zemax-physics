"""仅供当前波前形状实验使用的训练参数和输出目录。"""

from pathlib import Path

from config import DATA_ROOT, D, MODEL_FEATURES, N, RANDOM_SEED, TRAIN_RATIO, VAL_RATIO, WAVELENGTH

DEFAULT_OUTPUT = Path("experiments/U1_unsupervised_shape_pilot_float64_boundary_20261106")
# 以下参数控制当前 pilot 实验，不属于可复用的光学系统基础参数。
CONFIG_EPOCHS = 100
EARLY_STOP_PATIENCE = 15
EARLY_STOP_MIN_DELTA = 1e-6
LEARNING_RATE = 1e-4
LAMBDA_PHY = 1.0
LAMBDA_TV = 0.2
BATCH_SIZE = 4
NUM_WORKERS = 0
FORWARD_MAE_TOL = 1e-5
