"""读取和校验本机及云端配置。"""
from pathlib import Path

from .afss import AFSSConfig
from .experiment import yaml_file

SIZES = ("n", "s", "m")
ARMS = ("control", "A", "B", "AB")
ORDER = (*SIZES, "tile", *ARMS)


def validate_run(run):
    if not isinstance(run, str) or not run or Path(run).name != run or run in (".", ".."):
        raise ValueError("run 必须是单个目录名")


def resolve_profile(profile="auto", device=None):
    if profile == "auto":
        if device is None:
            import torch
            profile = "cloud" if torch.cuda.is_available() else "local"
        else:
            profile = "local" if str(device) == "cpu" else "cloud"
    if profile not in ("local", "cloud"):
        raise ValueError("请选择 auto、cloud 或 local")
    data = yaml_file(f"config/{profile}.yaml")
    target = str(data["device"]) if device is None else str(device)
    if not (target == "cpu" if profile == "local" else target.isdecimal()):
        raise ValueError("local 仅支持 cpu，cloud 使用单个 GPU 编号")
    data["device"] = target
    validate_run(data["run"])
    if "reuse_from" in data:
        validate_run(data["reuse_from"])
        if data["reuse_from"] == data["run"]:
            raise ValueError("复用时必须更换 run")
    if set(data) - {"reuse_from", "tile_finetune_sizes"} != {"run", "device", "subset", "tiling", "common", "baseline", "finetune", "afss", "evaluation"}:
        raise ValueError("配置分区名称有误")
    common, sampling = data["common"], data["afss"]
    if common["cache"] not in (False, True, "ram"):
        raise ValueError("共享图片只支持 cache: false 或 ram，不能向源目录写入磁盘缓存")
    ft = data["finetune"]
    if set(data["baseline"]) != {"epochs", "nbs", "lr0"} or set(ft) - {"warmup_epochs", "warmup_bias_lr"} != {"epochs", "lr0"}:
        raise ValueError("请检查 baseline 和 finetune 的字段")
    if not 0 <= ft.get("warmup_bias_lr", 0) <= 1:
        raise ValueError("微调偏置预热学习率超出范围")
    if set(common) & {"epochs", "nbs", "lr0", "device", "data", "project", "model", "name", "exist_ok", "resume"}:
        raise ValueError("common 中包含重复的阶段参数或保留的路径参数")
    for key in ("batch", "imgsz", "max_det"):
        if type(common[key]) is not int or common[key] < 1:
            raise ValueError(f"common.{key} 须为正整数")
    if common["imgsz"] % 32:
        raise ValueError("imgsz 请填写 32 的倍数，避免训练时自动取整")
    validate_tile_sizes(data.get("tile_finetune_sizes", []), ft["epochs"], common["imgsz"])
    for key in ("baseline", "finetune"):
        if type(data[key]["epochs"]) is not int or data[key]["epochs"] < 1 or data[key]["lr0"] <= 0:
            raise ValueError(f"请检查 {key} 的 epochs 和 lr0")
    if common["workers"] != 0 or any(common[k] for k in
            ("mosaic", "mixup", "cutmix", "copy_paste", "close_mosaic", "rect", "compile")) or common["fraction"] != 1:
        raise ValueError("AFSS 要求 workers=0、fraction=1，关闭跨图增强、矩形训练和编译")
    if common["patience"] != 0 or not all(common[k] for k in ("val", "save", "plots")):
        raise ValueError("完整对照实验要求 patience=0 且 val、save、plots 均启用")
    if target == "cpu" and common["amp"]:
        raise ValueError("CPU 配置请关闭 AMP")
    if set(sampling) != set(AFSSConfig.__dataclass_fields__) - {"seed"}:
        raise ValueError("AFSS 配置字段不完整或名称有误，seed 由 common 统一设置")
    AFSSConfig(**sampling, seed=common["seed"])
    if not 0 <= ft.get("warmup_epochs", common["warmup_epochs"]) <= sampling["warmup_epochs"] < ft["epochs"]:
        raise ValueError("需满足学习率预热轮数 ≤ AFSS 全量轮数 < 微调轮数，否则无法正常筛样")
    ev = data["evaluation"]
    if (set(ev) != {"candidate_confidence", "nms_iou", "previews"} or not 0 < ev["candidate_confidence"] <= .01
            or not 0 < ev["nms_iou"] <= 1 or type(ev["previews"]) is not int or ev["previews"] < 1):
        raise ValueError("请检查 evaluation，候选框下限不得高于校准起点 0.01")
    return profile, data


def validate_tile_sizes(stages, epochs, base):
    if not isinstance(stages, list):
        raise ValueError("tile_finetune_sizes 必须是列表")
    last, previous = 0, float("inf")
    for stage in stages:
        if not isinstance(stage, list) or len(stage) != 2 or not all(type(x) is int for x in stage):
            raise ValueError("每阶段需要 [结束轮次, 训练边长]")
        end, size = stage
        if not (last < end < epochs and base < size < previous and size % 32 == 0):
            raise ValueError("切片微调需按轮次递增、尺寸递减，最后保留原尺寸训练")
        last, previous = end, size


def tile_sizes(group, data):
    return data.get("tile_finetune_sizes", []) if group in ("A", "AB") else []


def training_size(stages, epoch, base):
    """训练周期从 1 计数，结束周期计入当前阶段。"""
    return next((size for end, size in stages if epoch <= end), base)


def parameters(group, data):
    if group not in ORDER:
        raise ValueError(group)
    paired = group in ARMS
    options = {**data["common"], **data["finetune" if paired else "baseline"],
               "device": data["device"], "exist_ok": False}
    policy = None
    if paired:
        options["nbs"] = options["batch"]
        policy = {**data["afss"], "seed": options["seed"]}
        if group in ("control", "A"):
            policy.update(easy_fraction=1.0, moderate_fraction=1.0)
    return options, policy


def settings(group, device):
    return parameters(group, resolve_profile(device=device)[1])
