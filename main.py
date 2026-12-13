"""柑橘目标检测命令行入口。"""
import sys
from citrus.cli import entry
from verified_rerun import main

if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in {"import-data", "stats", "tile", "fetch-weights", "predict", "evaluate", "collect"}:
        raise SystemExit(entry())
    main()
