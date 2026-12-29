"""日线策略契约与动态加载。策略文件只负责在定长窗口上计算一个交易意图。"""
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
from pathlib import Path
from typing import Callable, Literal

from src.contracts import StockDay

LABELS = {"buy": "买入", "sell": "卖出", "hold": "不动"}


@dataclass(frozen=True)
class Signal:
    action: Literal["buy", "sell", "hold"]
    reason: str

    def __post_init__(self):
        if self.action not in LABELS or not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("策略应返回 buy、sell、hold 之一，并给出原因")


@dataclass(frozen=True)
class Strategy:
    name: str
    min_days: int
    decide: Callable[[tuple[StockDay, ...], int], Signal]

    def evaluate(self, window, held_days: int = 0) -> tuple[Signal | None, str]:
        """无结论与不动分开统计。窗口含信号日，持仓天数从真实买入当天算起。"""
        if held_days < 0:
            raise ValueError("持仓天数不能为负")
        bars = window[-self.min_days:]
        if len(bars) < self.min_days or None in bars:
            return None, f"历史不足或缺行，需 {self.min_days} 日"
        if not bars[-1].trading or not bars[-1].volume:
            return None, "当日停牌或无成交"
        # 已有持仓仍允许按规则退出。入场时不把停牌、除权缺口当成量价形态。
        if not held_days:
            if any(b.st for b in bars):
                return None, "窗口含风险警示股交易日"
            if any(not b.trading or not b.volume or b.preclose <= 0 for b in bars):
                return None, "窗口含停牌或无有效量价"
            if any(a.close_raw != b.preclose for a, b in zip(bars, bars[1:])):
                return None, "参考前收变动，跳过跨除权等缺口"
        signal = self.decide(bars, held_days)
        if not isinstance(signal, Signal):
            raise ValueError(f"{self.name} 的 decide 必须返回 Signal")
        return signal, signal.reason


def load_strategy(value: str | Path) -> Strategy:
    """只加载调用方指定的可信文件。相对路径以当前工作目录为准，不搜索其他目录。"""
    path = Path(value).expanduser().resolve()
    if not path.is_file() or path.suffix != ".py":
        raise ValueError(f"请指定存在的策略 .py 文件路径，收到 {value}")
    spec = spec_from_file_location(f"_strategy_{path.stem}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    name, n, func = (getattr(module, key, None) for key in ("NAME", "MIN_DAYS", "decide"))
    if not isinstance(name, str) or not name.strip() or type(n) is not int or n < 1 or not callable(func):
        raise ValueError(f"{path} 须定义 NAME、正整数 MIN_DAYS 和 decide(bars, held_days)")
    try:
        signature(func).bind((), 0)
    except TypeError as exc:
        raise ValueError(f"{path} 应支持 decide(bars, held_days)") from exc
    return Strategy(name, n, func)
