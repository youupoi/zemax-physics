"""固定零刀口位置下的方向组合筛选配置。"""

from itertools import combinations

from dataset import DIRECTION_NAMES


ALL_DIRECTION_CODES = (0, 1, 2, 3)

# 方向筛选各配置共用同一个不带重启的余弦退火方案。
LR_SCHEDULER_CONFIG = {
    "name": "cosine_annealing",
    "eta_min": 1e-6,
}


def _configuration_name(codes):
    """用稳定的方向代码及英文短名生成安全的目录名。"""
    return "_".join(f"{code}_{DIRECTION_NAMES[code]}" for code in codes)


def build_direction_configurations():
    """返回 4 方向 1 组、全部 2 方向组合 6 组、单方向 4 组。"""
    configs = {
        f"four_{_configuration_name(ALL_DIRECTION_CODES)}": ALL_DIRECTION_CODES,
    }
    for codes in combinations(ALL_DIRECTION_CODES, 2):
        configs[f"pair_{_configuration_name(codes)}"] = codes
    for codes in combinations(ALL_DIRECTION_CODES, 1):
        configs[f"single_{_configuration_name(codes)}"] = codes
    return configs


DIRECTION_CONFIGURATIONS = build_direction_configurations()


def configurations_for_selection(selection):
    """按 CLI 的 all/four/pairs/singles/具体配置名筛选实验矩阵。"""
    if selection == "all":
        return DIRECTION_CONFIGURATIONS.copy()
    prefixes = {
        "four": ("four_",),
        "pairs": ("pair_",),
        "singles": ("single_",),
    }
    if selection in prefixes:
        prefix = prefixes[selection][0]
        return {
            name: codes for name, codes in DIRECTION_CONFIGURATIONS.items()
            if name.startswith(prefix)
        }
    if selection not in DIRECTION_CONFIGURATIONS:
        raise ValueError(f"未知方向配置：{selection}。")
    return {selection: DIRECTION_CONFIGURATIONS[selection]}


CONFIG_SELECTIONS = ("all", "four", "pairs", "singles", *DIRECTION_CONFIGURATIONS)
