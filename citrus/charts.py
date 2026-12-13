"""从训练日志生成 Notebook 实时曲线。"""
import csv
import math
import html

cols = ["epoch", "train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss",
        "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]

def rows_from(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        if reader.fieldnames is None:
            return rows
        reader.fieldnames = [k.strip() for k in reader.fieldnames]
        if not set(cols).issubset(reader.fieldnames):
            raise ValueError("CSV 列名与当前 YOLO 检测格式不匹配")
        for row in reader:
            if None in row.values():
                continue
            try:
                vals = [float(row[k]) for k in cols]
            except (ValueError, TypeError):
                continue
            if not all(math.isfinite(x) for x in vals):
                raise ValueError("检测到非有限指标，请检查训练终端")
            rows.append(vals)
    return rows

def chart(rows, title, series, fixed=False):
    colors = ["#087d74","#c15a18"]
    ymax = 1.0 if fixed else max(0.01, max(r[k] for r in rows for k,_ in series)*1.07)
    xmax = max(2, rows[-1][0])
    out = [f'<div style="flex:1 1 275px"><b>{title}</b>']
    for i, (_,label) in enumerate(series):
        out.append(f'<span style="margin-left:14px;color:{colors[i]}">● {label}</span>')
    out.append('<svg viewBox="0 0 340 196" style="display:block;width:100%;font:11px sans-serif" fill="#54687e">')
    for j in range(5):
        y = 12 + j*38
        out.append(f'<path d="M42 {y}H326" stroke="#dfe7ed"/><text x="37" y="{y+4}" text-anchor="end">{ymax*(4-j)/4:.2f}</text>')
    for i,(k,_) in enumerate(series):
        points = [(42 + (r[0]-1)*284/(xmax-1), 164 - r[k]*152/ymax) for r in rows]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x,y in points)
        x,y = points[-1]
        out.append(f'<polyline points="{pts}" stroke="{colors[i]}" stroke-width="2" fill="none"/><circle cx="{x}" cy="{y}" r="3" fill="{colors[i]}"/>')
    out.append(f'<text x="42" y="183">1</text><text x="174" y="183">Epoch</text><text x="326" y="183" text-anchor="end">{int(xmax)}</text></svg></div>')
    return "".join(out)

def dashboard(path, rows):
    group = path.parents[1].name
    tile = group == "tile" or "tiled" in group
    status = ("已完成训练" if (path.parents[1]/"complete.json").exists() else "最新记录")
    title = f"{status} · {html.escape(group)} · {'切片' if tile else '整图'}验证集"
    latest = rows[-1]
    best = max(rows, key=lambda x: x[8])
    out = ['<section style="font:14px system-ui;color:#203750;background:#fff;border:1px solid #dfe7ed;border-radius:12px;padding:18px">']
    out.append(f'<b style="font-size:17px">{title}</b><p>第 {int(latest[0])} 轮　验证 mAP50–95 最高 {best[8]:.4f}（第 {int(best[0])} 轮）</p>')
    out.append('<div style="display:flex;gap:16px;flex-wrap:wrap">')
    for label,k in [("Precision",5),("Recall",6),("mAP50",7),("mAP50–95",8),("训练框损失",1),("训练分类损失",3)]:
        out.append(f'<div>{label}<br><b style="font-size:20px">{latest[k]:.4f}</b></div>')
    out.append('</div><br><div style="display:flex;gap:16px;flex-wrap:wrap">')
    out.append(chart(rows,"验证 mAP",[(7,"50"),(8,"50–95")],True))
    out.append(chart(rows,"框损失",[(1,"训练"),(2,"验证")]))
    out.append(chart(rows,"分类损失",[(3,"训练"),(4,"验证")]))
    out.append('</div><small>仅显示已写入的轮次。最高值来自训练日志，正式结果以独立评估表为准。</small></section>')
    return "".join(out)
