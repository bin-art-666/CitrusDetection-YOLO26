"""在原图坐标系中融合整图和切片预测。"""
import numpy as np

from .data import grid_windows
from .metrics import box_iou


def suppress(rows, cfg):
    import torch
    from torchvision.ops import batched_nms
    if not len(rows):
        return []
    p = torch.as_tensor(np.asarray(rows, dtype=np.float64))
    keep = batched_nms(p[:, 2:].contiguous(), p[:, 1], p[:, 0].long(), cfg["nms_iou"])
    return p[keep[:cfg["max_det"]]].tolist()


def project(rows, window, size, border):
    left, top, right, bottom = window
    width, height = size
    boxes = []
    for x1, y1, x2, y2, conf, cls in rows:
        if not np.isfinite([x1, y1, x2, y2, conf]).all():
            continue
        a, b = max(left, x1 + left), max(top, y1 + top)
        c, d = min(right, x2 + left), min(bottom, y2 + top)
        # 只剔除内部切边处的截断框，保留原图边缘目标。
        if (a >= c or b >= d or (left and a-left <= border) or (top and b-top <= border)
                or (right < width and right-c <= border) or (bottom < height and bottom-d <= border)):
            continue
        boxes.append([int(cls), conf, a, b, c, d])
    return boxes


def sliced(detector, image, cfg):
    windows = grid_windows(*image.size, cfg["grid"], cfg["overlap"])
    results = detector.model.predict(source=[image.crop(w) for w in windows], **detector.options)
    if len(results) != len(windows):
        raise ValueError("Missing tile results")
    boxes = []
    for w, result in zip(windows, results):
        boxes.extend(project(result.boxes.data.cpu().tolist(), w, image.size, cfg["border_px"]))
    return suppress(boxes, cfg)


def fuse(full, tiles, weight, cfg):
    """同类框一对一匹配，缺失分支的置信度按零计。"""
    if not 0 < weight < 1:
        raise ValueError("Expected a tile weight between 0 and 1")
    a, b = [np.asarray(x, dtype=float).reshape(-1, 6).copy() for x in (full, tiles)]
    a[:, 1] *= 1 - weight
    b[:, 1] *= weight
    seen = np.zeros(len(b), dtype=bool)
    if len(a) and len(b):
        overlap = box_iou(a[:, 2:], b[:, 2:])
        overlap[a[:, 0, None] != b[None, :, 0]] = 0
        for i in np.argsort(-a[:, 1], kind="stable"):
            k = overlap[i].argmax()
            if overlap[i, k] < cfg["pair_iou"]:
                continue
            x, y = a[i, 1], b[k, 1]
            a[i, 2:] = (x*a[i, 2:] + y*b[k, 2:]) / (x+y)
            a[i, 1] = x+y
            seen[k] = True
            overlap[:, k] = 0
    merged = np.concatenate((a, b[~seen]))
    return suppress(merged[merged[:, 1] >= cfg["candidate_confidence"]], cfg)
