"""项目中物理模型、数据读取和网络结构共用的基础参数。

实验专用的训练参数和输出目录应放在对应实验的配置文件中，避免不同实验互相覆盖。
"""

# 光学系统和采样参数；单位约定见各自使用位置的说明。
D = 400.0                # 孔径直径（毫米）
R = 4000.0               # 曲率半径（毫米）
WAVELENGTH = 6.328e-4    # 波长（毫米）
N = 256                  # 图像边长像素数

# 默认数据集路径及可复现的数据划分参数。
DATA_ROOT = "./dataset_unfixed"
RANDOM_SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# U-Net 的输入/输出通道数和基础特征宽度。
INPUT_CHANNELS = 4       # 四个方向的阴影图通道
OUTPUT_CHANNELS = 1      # 单通道波前图
MODEL_FEATURES = 32      # U-Net 首层特征通道数
