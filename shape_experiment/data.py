"""当前实验的数据划分，并转用根目录下可复用的数据集加载器。"""

from experiment_common.splits import make_split
from dataset import (
    FoucaultGroupDataset as ShadowDataset,
    discover_groups,
    load_array,
    load_index_batch as _load_index_batch,
    training_input_stats,
)
