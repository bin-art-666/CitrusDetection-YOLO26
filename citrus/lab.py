"""六组实验共用的训练、验证和测试流程。"""
import gc
import os
import uuid
from pathlib import Path

from PIL import Image, ImageDraw

import verified_rerun as pipeline
from .charts import dashboard, rows_from
from .common import ROOT, digest, label_path, read_json, read_labels, write_csv, write_json
from .experiment import check_dataset


def choose(out, group, device):
    if group in pipeline.SIZES:
        return group, "baseline"
    if all((out / g / "val/metrics.json").is_file() for g in pipeline.SIZES):
        return pipeline.winner(out, device), "current_validation"
    return "m", "historical_validation"


def prerequisite(group, scale):
    if group in ("A", "AB"):
        return "tile"
    if group in ("B", "control"):
        return scale
    return None


def show_table(rows):
    from IPython.display import HTML, display
    columns = ("precision", "recall", "f1", "map50", "map50_95")
    labels = {0: "Tree", 1: "Ground", "all": "All"}
    table = "<table><thead><tr><th>类别</th><th>标注数</th><th>P</th><th>R</th><th>F1</th><th>mAP50</th><th>mAP50–95</th></tr></thead><tbody>"
    for r in rows:
        table += f'<tr><th>{labels[r["class_id"]]}</th><td>{r["targets"]}</td>'
        table += "".join(f"<td>{r[k]:.4f}</td>" if r[k] is not None else "<td>—</td>" for k in columns)
        table += "</tr>"
    display(HTML(table + "</tbody></table>"))


def show_images(folder, names, width=800):
    from IPython.display import Image as InlineImage, display
    for name in names:
        file = folder / name
        if file.is_file():
            display(InlineImage(filename=str(file), width=width))
        else:
            print("未生成图片", file)


class EpochView:
    """每个阶段更新一张实时曲线并保存 HTML 快照。"""
    def __init__(self):
        self.last = 0
        self.panel = None

    def __call__(self, trainer):
        from IPython.display import HTML, display
        csv_path = Path(trainer.csv)
        rows = rows_from(csv_path)
        if not rows or rows[-1][0] <= self.last:
            return  # 最终评估可能重复触发回调
        self.last = int(rows[-1][0])
        page = dashboard(csv_path, rows)
        (csv_path.parent / "live.html").write_text('<meta charset="utf-8">' + page, encoding="utf-8")
        if self.panel is None:
            self.panel = display(HTML(page), display_id=True)
        else:
            self.panel.update(HTML(page))


class Experiment:
    def __init__(self, group, run=None, device=None, profile="auto"):
        if group not in (*pipeline.SIZES, *pipeline.ARMS):
            raise ValueError(group)
        self.profile, self.config = pipeline.resolve_profile(profile, device)
        run = self.config["run"] if run is None else run
        pipeline.validate_run(run)
        self.out = ROOT / "runs/reruns" / run
        self.group = group
        self.folder = self.out / group
        self.device = self.config["device"]
        self.ready = False

    def setup(self):
        self.ready = False
        os.environ.setdefault("YOLO_OFFLINE", "true")
        import torch
        import ultralytics
        print("PyTorch", torch.__version__, "Ultralytics", ultralytics.__version__)
        print("使用配置", f"config/{self.profile}.yaml", "输出目录", self.out, flush=True)
        if self.config["subset"] is not None:
            print("仅用于小样本调试，不能作为正式结果", self.config["subset"], flush=True)
        pipeline.require(ultralytics.__version__ == "8.4.213", "请按 requirements.txt 安装指定版本")
        if self.device != "cpu":
            pipeline.require(self.device.isdecimal() and torch.cuda.is_available()
                             and int(self.device) < torch.cuda.device_count(), "找不到指定 GPU，请检查内核和 CUDA 版 PyTorch")
            print(torch.cuda.get_device_name(int(self.device)))
        pipeline.check_sources()
        if not self.out.exists():
            print("首次准备数据，生成共享数据清单并核对图片和标签。", flush=True)
            pipeline.prepare(self.out, self.device)
        elif not (self.out / "ready.json").is_file():
            raise RuntimeError("数据准备不完整，请检查磁盘空间，改用新 RUN 后重试。")
        else:
            pipeline.check_run(self.out, self.device)
            for key in (("full", "tile") if self.group in ("A", "AB") else ("full",)):
                print(check_dataset(self.out / "data" / key / "dataset.yaml")["splits"], flush=True)
        self.scale, self.source = choose(self.out, self.group, self.device)
        self.parent = prerequisite(self.group, self.scale)
        print("输出目录", self.folder)
        print("模型", "YOLO26" + self.scale,
              {"baseline": "尺寸基线", "historical_validation": "基线尚未跑全，沿用历史验证最好的 m",
               "current_validation": "本轮三组验证集 mAP50–95 最优"}[self.source])
        for g in filter(None, (self.parent, self.group)):
            state = "校验后复用" if (self.out / g / "complete.json").exists() else (
                "检查断点续训" if (self.out / g).exists() else "待训练")
            print(g, state)
            pipeline.print_plan(g, self.config)
        self.ready = True

    def preview_data(self):
        from IPython.display import display
        root = self.out / "data/full"
        manifest = read_json(root / "manifest.json")
        record = next(r for r in manifest["images"]
                      if r["split"] == "train" and r["boxes"])
        file = Path(manifest.get("shared_root", root)) / record["image"]
        with Image.open(file) as original:
            image = original.convert("RGB")
        draw = ImageDraw.Draw(image)
        for c, *box in read_labels(label_path(file), *image.size):
            draw.rectangle(box, outline=("magenta", "yellow")[c], width=5)
        image.thumbnail((640, 720))
        print("训练标注示例　紫色为树上果，黄色为地面果", record["key"])
        display(image)

    def inspect_model(self):
        from ultralytics import YOLO
        weights = pipeline.pretrained(self.scale)
        model = YOLO(str(weights))
        print("预训练模型结构，训练时检测头会适配为 2 类", weights.name)
        model.info()
        print(model.model.model)

    def _check(self):
        if not self.ready:
            raise RuntimeError("请先运行环境和数据准备单元格")
        pipeline.check_run(self.out, self.device)

    def _fit(self, group):
        run = self.out / group
        if (run / "complete.json").exists():
            weights = pipeline.best(self.out, group, self.device)
            meta = read_json(run / "complete.json")
            if meta["scale"] != self.scale:
                raise ValueError(f"{group} 使用了其他尺寸。请改用新的 RUN，避免混用权重。")
            parent = prerequisite(group, self.scale)
            initial = pipeline.best(self.out, parent, self.device) if parent else pipeline.pretrained(self.scale)
            pipeline.require(meta["initial_sha256"] == digest(initial), "起始权重已变化，请使用新 RUN")
            print("复用已校验的权重", weights)
            return
        print("检查断点并续训" if run.exists() else "开始训练", group, flush=True)
        pipeline.train(self.out, group, self.device, scale=self.scale, selection=self.source,
                       validate=False, on_epoch=EpochView(), resume=run.exists())
        gc.collect()

    def fit(self):
        self._check()
        if self.parent:
            self._fit(self.parent)
        self._fit(self.group)
        print("最优权重", pipeline.best(self.out, self.group, self.device))

    def show_train(self):
        root = self.folder / "train"
        print("训练曲线和逐轮指标", root / "results.csv")
        show_images(root, ["results.png", "confusion_matrix.png"])
        info = read_json(self.folder / "complete.json")
        if "selected_images" in info:
            print("各轮实际使用的训练图片数", info["selected_images"])

    def evaluate(self, split):
        from IPython.display import display
        self._check()
        if split not in ("val", "test"):
            raise ValueError(split)
        dest = self.folder / split
        if not dest.exists():
            # 指标和图片全部写完后再发布结果。
            stage = self.folder / f".{split}-{uuid.uuid4().hex}"
            preview = None
            def progress(done, total, name, image):
                nonlocal preview
                print(f"{split}  {done}/{total}  {name}", flush=True)
                if image is not None:
                    image.thumbnail((880, 570))
                    if preview is None:
                        preview = display(image, display_id=True)
                    else:
                        preview.update(image)

            pipeline.evaluate_group(self.out, self.group, split, self.device,
                                    progress=progress, destination=stage)
            stage.rename(dest)
            gc.collect()
        else:
            print("读取已有结果，核对阈值和权重", dest)
        report = pipeline.metrics(self.out, self.group, split, self.device)
        print("验证集锁定的置信度", round(report["confidence"], 4), "　结果", dest / "metrics.csv")
        show_table(report["rows"])
        if self.group in pipeline.SIZES and split == "val":
            if all((self.out / g / "val/metrics.json").exists() for g in pipeline.SIZES):
                pipeline.winner(self.out, self.device)
        self._summary(split)

    def _summary(self, split):
        rows = []
        for g in (*pipeline.SIZES, *pipeline.ARMS):
            if (self.out / g / split / "metrics.json").exists():
                report = pipeline.metrics(self.out, g, split, self.device)
                meta = read_json(self.out / g / "complete.json")
                rows.extend(dict(group=g, scale=meta["scale"], selection=meta.get("selection"),
                                 confidence=report["confidence"], **r) for r in report["rows"])
        write_csv(self.out / f"{split}.csv", rows)

    def show_test(self):
        folder = self.folder / "test"
        show_images(folder, ["PR_curve.png", "F1_curve.png", "confusion_matrix.png"], width=570)
        show_images(folder, ["comparison_00.jpg", "comparison_01.jpg"], width=960)
        print("测试汇总", self.out / "test.csv")
