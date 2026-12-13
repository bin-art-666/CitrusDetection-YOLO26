"""统计数据集中的类别和标注数量。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from citrus.cli import entry

if __name__ == "__main__":
    raise SystemExit(entry(["stats", *sys.argv[1:]]))
