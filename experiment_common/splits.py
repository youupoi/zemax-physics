"""多个实验共用的、可复现的数据组划分。"""

import numpy as np

from config import RANDOM_SEED, TRAIN_RATIO, VAL_RATIO


def make_split(groups, seed=RANDOM_SEED):
    """按固定随机种子切分数据组，避免同组样本跨集合泄漏。"""
    permutation = np.random.default_rng(seed).permutation(len(groups))
    n_train = int(TRAIN_RATIO * len(groups))
    n_val = int(VAL_RATIO * len(groups))
    train = [groups[i] for i in permutation[:n_train]]
    val = [groups[i] for i in permutation[n_train:n_train + n_val]]
    test = [groups[i] for i in permutation[n_train + n_val:]]
    return train, val, test
