"""离线汇总同一轮实验，按验证集指标选型。"""
from __future__ import annotations

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .charts import rows_from
from .common import digest, read_json, write_csv
from .profiles import ARMS, ORDER, SIZES

SIX = (*SIZES, "A", "B", "AB")
NAMES = dict(n="01 · YOLO26n", s="02 · YOLO26s", m="03 · YOLO26m", A="04 · Tiling",
             B="05 · AFSS", AB="06 · Tiling + AFSS", control="全量微调对照", tile="切片预训练")
SCORES = ("precision", "recall", "f1", "map50", "map50_95")
CATEGORY = {0: "树上果", 1: "地面果", "all": "总体"}
HEAD = ["实验", "尺寸", "类别", "标注数", "阈值", "P", "R", "F1", "mAP50", "mAP50–95"]


def collect(out):
    from verified_rerun import best, metrics, require
    if not (out / "ready.json").exists():
        raise FileNotFoundError(f"找不到实验清单，请先运行基线或指定已有 RUN。{out}")
    ready = read_json(out / "ready.json")
    config, stages = ready["config"], {}
    scores = {"val": {}, "test": {}}
    for name in ("full", "tile"):
        require(digest(out / "data" / name / "manifest.json") == ready["manifests"][name], "数据清单发生变化")
    for g in ORDER:
        folder = out / g
        if not (folder / "complete.json").exists():
            continue
        meta = read_json(folder / "complete.json")
        best(out, g, config["device"], config=config)
        scale = meta["scale"]
        require(scale in SIZES and (g not in SIZES or g == scale), f"{g} 尺寸不符")
        if g in ARMS:
            parent = "tile" if g in ("A", "AB") else scale
            require(parent in stages and stages[parent]["scale"] == scale and
                    stages[parent]["best_sha256"] == meta["initial_sha256"], f"{g} 起始权重不符")
        else:
            require(meta["initial_sha256"] == ready["hashes"][scale], f"{g} 预训练权重不符")
        stages[g] = meta
        if g == "tile":
            continue
        for split in scores:
            if (folder / split / "metrics.json").exists():
                scores[split][g] = metrics(out, g, split, config["device"], config=config)
        require(g not in scores["test"] or g in scores["val"], f"{g} 缺少验证结果")
    validation = scores["val"]
    winner = None
    if all(g in validation and validation[g]["rows"][-1]["map50_95"] is not None for g in SIZES):
        winner = max(SIZES, key=lambda g: validation[g]["rows"][-1]["map50_95"])
        if (out / "selection.json").exists():
            saved = read_json(out / "selection.json")
            require(saved["scale"] == winner and saved["selected_on"] == "val"
                    and all(saved["weights"][g] == stages[g]["best_sha256"]
                            and saved["map50_95"][g] == validation[g]["rows"][-1]["map50_95"] for g in SIZES),
                    "验证结果与已保存的选型记录不一致")
    return ready, stages, scores, winner


def tables_for(out, stages, scores, winner):
    def detail(split, groups):
        return [[NAMES[g], stages[g]["scale"], CATEGORY[r["class_id"]], r["targets"], report["confidence"],
                 *(r[k] for k in SCORES)]
                for g in groups if (report := scores[split].get(g)) for r in reversed(report["rows"])]

    status, costs, resources = [], [], {}
    for g in (*SIX, "control", "tile"):
        if g not in SIX and g not in stages:
            continue
        state = "待训练"
        if (out / g / "plan.json").exists():
            state = "训练未完成"
        if g in stages:
            state = "已完成" if g == "tile" or g in scores["test"] else (
                "待测试" if g in scores["val"] else "待验证")
        note = ""
        if g == winner:
            note = "验证集 mAP50–95 最优"
        elif g in ARMS and g in stages:
            note = "尚未选定尺寸" if not winner else (
                "与本轮最优尺寸不同，排除改进对比" if stages[g]["scale"] != winner else "与本轮最优尺寸一致")
        status.append([NAMES[g], stages.get(g, {}).get("scale"), state, note])
    for g, meta in stages.items():
        stats = out / g / "resources.json"
        r = read_json(stats) if stats.is_file() else {}
        speed = scores["test"].get(g, {}).get("metadata", {})
        parent = ("tile" if g in ("A", "AB") else meta["scale"]) if g in ARMS else None
        total = meta["seconds"] + (stages[parent]["seconds"] if parent else 0)
        costs.append([NAMES[g], meta["scale"], " / ".join(r.get("devices", [])), meta["settings"]["epochs"],
                      r.get("images_seen"), r.get("scoring_seconds"), meta["seconds"], r.get("seconds_per_epoch"),
                      total, r.get("peak_vram_mib"), r.get("parameters"), r.get("imgsz"), r.get("gflops"),
                      speed.get("fps"), speed.get("steady_fps")])
        resources[g] = dict(seconds=total, vram=r.get("peak_vram_mib"), fps=speed.get("fps"))
    matched = [g for g in ARMS if winner and g in stages and stages[g]["scale"] == winner]
    return {
        "运行进度": (["实验", "尺寸", "状态", "选型说明"], status),
        "尺寸对比": (HEAD, detail("test", SIZES)),
        "改进对比": (HEAD, detail("test", [winner, *matched]) if winner else []),
        "验证指标": (HEAD, detail("val", ORDER)),
        "测试指标": (HEAD, detail("test", ORDER)),
        "资源统计": (["阶段", "尺寸", "训练设备", "轮数", "样本图次", "评分秒", "阶段秒", "平均秒/轮",
                      "含前置秒", "峰值 MiB", "参数量", "输入边长", "GFLOPs", "测试 FPS", "去首帧 FPS"], costs)
    }, resources


def workbook(file, title, tables):
    import xlsxwriter
    with xlsxwriter.Workbook(str(file), {"strings_to_formulas": False, "strings_to_urls": False}) as book:
        def fmt(**kw):
            return book.add_format({"font_name": "Helvetica Neue", "font_size": 10, "valign": "vcenter",
                                    "font_color": "#17324A", **kw})
        heading = fmt(bold=True, font_size=14)
        header = fmt(bold=True, bg_color="#165E63", font_color="#FFFFFF")
        note = fmt(font_color="#365B71", text_wrap=True)
        patterns = {(i, p): fmt(bg_color=("#FFFFFF", "#ECF5F5")[i], num_format=p)
                    for i in (0, 1) for p in ("General", "0.0000", "#,##0", "#,##0.00")}
        for name, (columns, rows) in tables.items():
            sheet = book.add_worksheet(name)
            sheet.hide_gridlines(2)
            sheet.set_tab_color("#16736F" if name in ("尺寸对比", "改进对比") else "#49759D")
            sheet.freeze_panes(4, 2)
            sheet.set_landscape()
            sheet.fit_to_pages(1, 1)
            sheet.set_row(1, 28)
            sheet.set_row(3, 22)
            sheet.merge_range(1, 0, 1, len(columns)-1, f"{name}   /   {title}", heading)
            sheet.write_row(3, 0, columns, header)
            for j, column in enumerate(columns):
                width = {"实验": 24, "阶段": 24, "选型说明": 48, "训练设备": 34, "状态": 18}.get(column, 15)
                sheet.set_column(j, j, width)
            for i, row in enumerate(rows, 4):
                sheet.set_row(i, 20)
                for j, value in enumerate(row):
                    pattern = "General"
                    if isinstance(value, float):
                        pattern = "0.0000" if columns == HEAD else "#,##0.00"
                    elif isinstance(value, int):
                        pattern = "#,##0"
                    sheet.write(i, j, value, patterns[i % 2, pattern])
            if rows:
                sheet.autofilter(3, 0, 3 + len(rows), len(columns)-1)
            else:
                sheet.write(4, 0, "等待对应实验完成", note)
            text = {
                "运行进度": "先跑 01–03，用验证集选尺寸，再跑 04–06。全量微调对照可在 05 末尾单独运行。",
                "资源统计": "样本图次按实际选入的训练图逐轮累加。含前置秒含一次基线或切片训练，跨行相加会重复。峰值为本阶段 PyTorch 分配显存。测试 FPS 含首帧、预处理及后处理。空白表示不适用或尚无数据。",
                "改进对比": "仅纳入与验证最优基线同尺寸的测试结果。全量微调对照可用于区分额外训练和采样带来的变化。"
            }.get(name, "总体采用有标注类别的宏平均。阈值仅在验证集上确定。空白表示相应类别无标注或指标不可用。")
            idx = 6 + len(rows)
            sheet.merge_range(idx, 0, idx, len(columns)-1, text, note)
            sheet.set_row(idx, 42)


def charts(out, dest, stages, scores, resources, smoke):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    def save(fig, name, title):
        fig.suptitle(title + ("    |    Subset check" if smoke else ""), fontsize=14, color="#143B55")
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
        fig.savefig(dest / name, dpi=145)
        fig.clear()

    for groups, name in ((SIZES, "baselines"), (ARMS, "finetuning")):
        series = {g: rows_from(out / g / "train/results.csv") for g in groups if g in stages}
        if not series:
            continue
        fig = Figure(figsize=(11, 6), layout="constrained")
        axes = fig.subplots(2, 2)
        for ax, index, label in zip(axes.flat, [1, 3, 7, 8],
                                    ["Train box loss", "Train class loss", "Validation mAP50", "Validation mAP50-95"]):
            for g, rows in series.items():
                ax.plot([r[0] for r in rows], [r[index] for r in rows], label=g,
                        marker="o" if len(rows) <= 8 else None)
            ax.set(xlabel="Epoch", title=label)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(frameon=False, ncols=2)
        save(fig, name + ".png", name.capitalize() + " / trainer metrics")

    if scores["test"]:
        fig = Figure(figsize=(10, 4), layout="constrained")
        ax = fig.subplots()
        xs = np.arange(len(scores["test"]))
        for i, (key, color) in enumerate(zip(SCORES[:3], ("#146D71", "#4286B6", "#DF8A45"))):
            values = [r["rows"][-1][key] for r in scores["test"].values()]
            ax.bar(xs + (i-1)*.25, [np.nan if v is None else v for v in values], .24,
                   label=key.upper() if key == "f1" else key.title(), color=color)
        ax.set_xticks(xs, list(scores["test"]))
        ax.legend(frameon=False, ncols=3, loc="upper center")
        ax.set_ylim(0, max(.01, ax.get_ylim()[1]) * 1.2)
        save(fig, "test_scores.png", "Test / macro average at validation thresholds")
    if resources:
        fig = Figure(figsize=(12, 4), layout="constrained")
        for ax, (k, label) in zip(fig.subplots(1, 3), (("seconds", "Training incl. prerequisite (min)"),
                                   ("vram", "Stage peak VRAM (MiB)"), ("fps", "Test FPS incl. first image"))):
            items = {g: v[k]/(60 if k == "seconds" else 1) for g, v in resources.items() if v[k] is not None}
            ax.set_title(label, fontsize=11)
            if items:
                bars = ax.barh(list(items), list(items.values()), color="#198079")
                ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
                ax.margins(x=.29)
                ax.invert_yaxis()
            else:
                ax.text(.5, .5, "N/A", transform=ax.transAxes, ha="center")
                ax.set_axis_off()
        save(fig, "resources.png", "Compute and throughput")


def photo_grid(out, dest, tests):
    """对比同一张原图的已保存预测。"""
    from PIL import Image, ImageDraw, ImageFont
    if not tests:
        return
    sheet = Image.new("RGB", (3*456, 2*442), "#EEF4F7")
    draw = ImageDraw.Draw(sheet)
    first = None
    for i, g in enumerate(SIX):
        x, y = i % 3 * 456, i // 3 * 442
        draw.rectangle((x+5, y+5, x+450, y+436), fill="white")
        draw.text((x+18, y+12), NAMES[g], font=ImageFont.load_default(size=21), fill="#145E64")
        folder = out / g / "test"
        if g not in tests or not (folder / "comparison_00.jpg").is_file():
            draw.text((x+160, y+200), "Pending", fill="#698093", font=ImageFont.load_default(size=22))
            continue
        record = read_json(folder / "predictions.json")[0]
        key = record["image"].replace("\\", "/").split("/")[-1]
        if first is not None and key != first:
            raise ValueError(f"测试预览图不同，拒绝拼图。{first} / {key}")
        first = key
        with Image.open(folder / "comparison_00.jpg") as pair:
            image = pair.crop((pair.width//2, 0, pair.width, pair.height))
            image.thumbnail((432, 384))
            sheet.paste(image, (x+(456-image.width)//2, y+43+(384-image.height)//2))
    if first:
        sheet.save(dest / "same_image.jpg", quality=95)


def archive_run(out, dest, stages, scores, filename):
    files = [out / "ready.json", out / "selection.json"]
    for key in ("full", "tile"):
        files.extend(out / "data" / key / name for name in
                     ("manifest.json", "dataset.yaml", "train.txt", "val.txt", "test.txt"))
    for g in stages:
        folder = out / g
        files.extend(folder / name for name in ("plan.json", "config_snapshot.yaml", "complete.json", "resources.json",
                     "train/results.csv", "train/args.yaml", "train/live.html", "train/weights/best.pt",
                     "train/weights/last.pt"))
        for pattern in ("train/*.png", "train/*.jpg", "train/afss/*.json", "train/progress/*.json"):
            files.extend(folder.glob(pattern))
        for split in scores:
            if g in scores[split]:
                files.extend((folder / split).glob("*"))
    with ZipFile(filename, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for file in sorted(files):
            if file.is_file() and file.suffix in (".json", ".yaml", ".csv", ".pt", ".jpg", ".png", ".html", ".txt"):
                relative = file.relative_to(out)
                if not file.resolve().is_relative_to(out):
                    raise ValueError(f"拒绝打包外部文件 {relative}")
                method = ZIP_STORED if file.suffix in (".pt", ".jpg", ".png") else ZIP_DEFLATED
                bundle.write(file, relative.as_posix(), compress_type=method)
        for file in sorted(dest.iterdir()):
            bundle.write(file, "report/" + file.name)


def build_report(out):
    """生成结果快照，缺失组标为待完成。"""
    out = Path(out).resolve()
    ready, stages, scores, winner = collect(out)
    tables, resources = tables_for(out, stages, scores, winner)
    smoke = ready["config"]["subset"] is not None
    title = f"{out.name} · {ready['profile']} · " + ("小样本调试，禁止用于正式对比" if smoke else "全量实验")
    print(title)
    print("验证集选定尺寸", winner or "等待三组基线验证完成")
    print("测试尚未完成", ", ".join(g for g in SIX if g not in scores["test"]) or "无")
    dest = out / "report"
    dest.mkdir(exist_ok=True)
    archive = out / f"{out.name}_results.zip"
    with TemporaryDirectory(dir=out, prefix=".report-") as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        for name, (cols, rows) in tables.items():
            write_csv(stage / (name + ".csv"), [dict(zip(cols, r)) for r in rows], fields=cols)
        workbook(stage / "comparison.xlsx", title, tables)
        charts(out, stage, stages, scores, resources, smoke)
        photo_grid(out, stage, scores["test"])
        pending = Path(tmp) / archive.name
        archive_run(out, stage, stages, scores, pending)
        images = []
        for item in sorted(stage.iterdir()):
            if item.suffix in (".png", ".jpg"):
                images.append(dest / item.name)
            item.replace(dest / item.name)
        pending.replace(archive)
    return dict(title=title, tables=tables, images=images, workbook=dest / "comparison.xlsx", archive=archive)


def display_report(report):
    from IPython.display import FileLink, HTML, Image, display
    for name, (columns, rows) in report["tables"].items():
        if not rows:
            continue
        def cell(v):
            return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else escape(str(v))
        head = "".join(f"<th>{c}</th>" for c in columns)
        body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in rows)
        display(HTML(f"<h3>{name}</h3><div style='overflow:auto'><table><tr>{head}</tr>{body}</table></div>"))
    for file in report["images"]:
        display(Image(filename=str(file), width=1050))
    for file in (report["workbook"], report["archive"]):
        display(FileLink(str(file.relative_to(Path.cwd())).replace("\\", "/")))
