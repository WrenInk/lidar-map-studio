"""Entry point for the minimal 2D Occupancy Grid pixel brush editor."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from PyQt5.QtWidgets import QApplication

from .main_window import MainWindow


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="2D 栅格地图画笔微调工具 (ROS 2 / Nav2 兼容)")
    parser.add_argument(
        "map_file",
        nargs="?",
        default=None,
        help="可选：启动时直接加载的 map.yaml 或 map.pgm 路径",
    )
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    app.setApplicationName("2D Map Pixel Editor")
    win = MainWindow(initial_path=args.map_file)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
