"""适配 Ultralytics 8.4.213 的单卡 AFSS 训练器。
调度按全量批次数计算。采样前完成学习率预热，采样后每批更新一次，避免残留梯度。
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import numpy as np
import ultralytics
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.torch_utils import unwrap_model
from torch.utils.data import DataLoader, Sampler
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy

from .afss import AFSSConfig, AFSSSchedule
from .common import dataset_root, digest, read_json, write_json
from .metrics import precision_recall
from .inference import valid_box
from .profiles import training_size


class SelectedSampler(Sampler):
    def __init__(self, size):
        self.indices = list(range(size))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class EpochLoader(DataLoader):
    """每个训练周期独立迭代，避免混入上一周期预取的样本。"""
    def reset(self):
        pass  # workers 为 0 时重新创建迭代器

    def close(self):
        pass


class SharedDataset(YOLODataset):
    """直接读取已校验的标注，避免写入额外缓存。"""
    def get_labels(self):
        manifest = read_json(Path(self.data["path"]) / "manifest.json")
        records = {r["key"]: r for r in manifest["images"]}
        labels = []
        for image, label in zip(self.im_files, self.get_label_files()):
            record = records[Path(image).name]
            values = np.fromstring(Path(label).read_text(encoding="utf8"), dtype=np.float32, sep=" ").reshape(-1, 5)
            if len(values) != record["boxes"]:
                raise ValueError(f"Label count changed: {image}")
            labels.append(dict(im_file=image, shape=(record["height"], record["width"]),
                               cls=values[:, :1], bboxes=values[:, 1:], segments=[], keypoints=None,
                               normalized=True, bbox_format="xywh"))
        return labels


class CitDetTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        if not str(img_path).endswith(".txt"):
            return super().build_dataset(img_path, mode, batch)
        cfg = self.args
        size = getattr(self, "train_imgsz", cfg.imgsz) if mode == "train" else cfg.imgsz
        return SharedDataset(img_path=img_path, imgsz=size, batch_size=batch,
            augment=mode == "train", hyp=cfg, rect=mode != "train", cache=cfg.cache or None,
            single_cls=False, stride=max(int(unwrap_model(self.model).stride.max()), 32),
            pad=0.0 if mode == "train" else 0.5, prefix=f"{mode}: ", task="detect",
            classes=cfg.classes, data=self.data, fraction=1.0, tile=False)

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            self.args.save_dir = str(Path(self.args.resume).resolve().parents[1])

    def save_model(self):
        # 先写临时文件，避免中断损坏可用断点。
        last, best = self.last, self.best
        self.last, self.best = last.with_suffix(".pending"), best.with_suffix(".pending")
        try:
            saved = super().save_model()
            if saved:
                if hasattr(self, "checkpoint_metadata"):
                    self.checkpoint_metadata(self, self.last)
                self.last.replace(last)
                if self.best_fitness == self.fitness:
                    self.best.replace(best)
            return saved
        finally:
            self.last, self.best = last, best


class AFSSDetectionTrainer(CitDetTrainer):
    def __init__(self, *args, **kwargs):
        if ultralytics.__version__ != "8.4.213":
            raise RuntimeError("AFSS adapter requires ultralytics==8.4.213; use the pinned requirements")
        super().__init__(*args, **kwargs)
        if self.world_size > 1 or self.args.workers != 0 or self.args.batch < 1:
            raise ValueError("AFSS supports one device, workers=0 and explicit positive batch only")
        if self.args.nbs != self.args.batch or self.args.compile or self.args.time:
            raise ValueError("AFSS requires nbs=batch, compile=False, no time-based epoch rescheduling")
        if self.args.fraction != 1 or self.args.rect or self.args.close_mosaic:
            raise ValueError("AFSS requires fraction=1, rect=False and close_mosaic=0")
        if any(getattr(self.args, k, 0) for k in ("mosaic", "mixup", "cutmix", "copy_paste")):
            raise ValueError("Cross-image augmentation must be disabled to respect AFSS sampling")
        root = dataset_root(self.args.data)
        sizes = root / "sizes.json"
        self.stages = read_json(sizes) if sizes.exists() else []
        self.train_imgsz = training_size(self.stages, 1, self.args.imgsz)
        settings = root / "afss_config.json"
        self.afss_config = AFSSConfig(**read_json(settings)) if settings.exists() else AFSSConfig(seed=self.args.seed)
        if self.args.warmup_epochs > self.afss_config.warmup_epochs:
            raise ValueError("LR warmup must finish before AFSS sampling starts")
        self.afss_fingerprint = digest(root / "manifest.json")
        self.afss_dir = Path(self.save_dir) / "afss"
        self.add_callback("on_train_start", self._afss_start)
        self.add_callback("on_train_epoch_start", self._afss_epoch_start)
        self.add_callback("on_train_epoch_end", self._afss_epoch_end)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, mode="train", batch=batch_size)
        keys = [str(Path(p).resolve()) for p in dataset.im_files]
        if hasattr(self, "afss_schedule"):
            if self.afss_schedule.keys != keys:
                raise ValueError("Training data changed during AFSS")
        else:
            self.afss_schedule = AFSSSchedule(keys, self.afss_config)
        self.afss_sampler = SelectedSampler(len(dataset))
        return EpochLoader(dataset, batch_size=batch_size, sampler=self.afss_sampler,
                           num_workers=0, collate_fn=dataset.collate_fn, drop_last=False)

    def _afss_start(self, trainer):
        if self.start_epoch:
            filename = self.afss_dir / f"state_epoch_{self.start_epoch:04}.json"
            state = read_json(filename)
            if state["manifest_sha256"] != self.afss_fingerprint:
                raise ValueError("Cannot resume AFSS: dataset manifest changed")
            self.afss_schedule.load_state_dict(state["schedule"])
            if self.afss_schedule.last_completed != self.start_epoch-1:
                raise ValueError("AFSS state/checkpoint epoch mismatch")
        scoring = self.build_dataset(self.data["train"], mode="val", batch=self.batch_size)
        scoring_files = {str(Path(p).resolve()) for p in scoring.im_files}
        if scoring_files != set(self.afss_schedule.keys):
            raise ValueError("AFSS scoring must use exactly the training set")
        self.afss_score_loader = EpochLoader(scoring, batch_size=self.batch_size, num_workers=0,
                                             collate_fn=scoring.collate_fn)
        write_json(self.afss_dir / "protocol.json", dict(manifest_sha256=self.afss_fingerprint,
            tile_finetune_sizes=self.stages, score_imgsz=self.args.imgsz,
            config=self.afss_schedule.state_dict()["config"],
            adaptations=["ceil sampling budgets; minimum one easy sample when nonempty",
                         "easy forced quota=max(1,floor(budget/2)); singleton exceeds paper's 50% cap",
                         "moderate forced coverage overrides 40% budget; gap follows equation 7",
                         "background-only images: P=R=1 iff no predictions, otherwise 0",
                         "nominal full-data nb for stock epoch LR schedule/progress; actual batches logged",
                         "single device/workers=0; nbs=batch; no cross-image augmentation"]))

    def _afss_epoch_start(self, trainer):
        size = training_size(self.stages, self.epoch + 1, self.args.imgsz)
        if self.train_loader.dataset.imgsz != size:
            # 切换尺寸后重新解码原图，保留优化器、EMA 和采样状态。
            # 重建加载器时核对样本顺序。
            self.train_imgsz = size
            self.train_loader = self.get_dataloader(self.data["train"], batch_size=self.batch_size)
        self.observed_size = None
        print(f"Epoch {self.epoch+1}: train={size}, score/val={self.args.imgsz}", flush=True)
        self.afss_selected = self.afss_schedule.select(self.epoch)
        self.afss_sampler.indices = self.afss_selected
        self.accumulate = 1
        self._oom_retries = 3  # 批量不匹配时直接报错
        self.afss_epoch_started = time.perf_counter()

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        height, width = batch["img"].shape[-2:]
        if (height, width) != (self.train_imgsz, self.train_imgsz):
            raise RuntimeError(f"Unexpected training batch shape: {height} x {width}")
        self.observed_size = width
        return batch

    @torch.inference_mode()
    def _score_training_images(self):
        model = self.ema.ema
        was_training = model.training
        model.eval()
        scores = {}
        try:
            for batch in self.afss_score_loader:
                image = batch["img"].to(self.device).float()/255
                outputs = non_max_suppression(model(image), conf_thres=self.afss_config.score_confidence,
                    iou_thres=.7, nc=2, max_det=self.args.max_det, max_time_img=10.)
                height, width = image.shape[2:]
                for i, detections in enumerate(outputs):
                    mask = batch["batch_idx"] == i
                    boxes = xywh2xyxy(batch["bboxes"][mask]).cpu()
                    boxes *= torch.tensor([width, height, width, height])
                    cls = batch["cls"][mask].reshape(-1, 1).cpu()
                    targets = torch.cat([cls, boxes], dim=1).tolist()
                    predictions = detections[:, [5, 4, 0, 1, 2, 3]].cpu().tolist()
                    predictions = [p for p in predictions if valid_box(*p[1:])]
                    key = str(Path(batch["im_file"][i]).resolve())
                    scores[key] = precision_recall(predictions, targets, self.afss_config.score_iou)
        finally:
            model.train(was_training)
        self.afss_schedule.update([scores[key] for key in self.afss_schedule.keys])

    def _afss_epoch_end(self, trainer):
        self.afss_schedule.complete(self.epoch, self.afss_selected)
        started = time.perf_counter()
        if self.afss_schedule.needs_update(self.epoch):
            self._score_training_images()
        scoring_seconds = time.perf_counter()-started
        log = dict(epoch=self.epoch+1, selected_images=len(self.afss_selected),
                   train_imgsz=self.observed_size, score_imgsz=self.afss_score_loader.dataset.imgsz,
                   actual_batches=math.ceil(len(self.afss_selected)/self.batch_size),
                   nominal_images=len(self.afss_schedule.keys), indices=self.afss_selected,
                   groups={k: len(v) for k, v in self.afss_schedule.groups().items()},
                   scoring_seconds=scoring_seconds, train_and_score_seconds=time.perf_counter()-self.afss_epoch_started)
        write_json(self.afss_dir / f"epoch_{self.epoch+1:04}.json", log)

    def save_model(self):
        # 保存 last.pt 时同步保存采样状态。
        write_json(self.afss_dir / f"state_epoch_{self.epoch+1:04}.json",
                   dict(manifest_sha256=self.afss_fingerprint, schedule=self.afss_schedule.state_dict()))
        return super().save_model()
