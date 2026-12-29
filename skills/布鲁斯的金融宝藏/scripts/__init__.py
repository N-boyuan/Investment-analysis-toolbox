"""布鲁斯三层复盘。所有专用数据口径与展示逻辑仅在本包中使用。"""

from pathlib import Path

# 从当前脚本定位随包资源，不依赖启动目录或固定的中文文件夹名。
SKILL_DIR = Path(__file__).resolve().parents[1]
