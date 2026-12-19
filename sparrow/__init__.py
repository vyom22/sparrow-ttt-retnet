"""Sparrow 154M: a TTT-RetNet hybrid language model (Multi-Scale Retention + TTT-Linear)."""
from .config import TTTRetNetConfig
from .model import TTTRetNet

__all__ = ["TTTRetNetConfig", "TTTRetNet"]
__version__ = "1.0.0"
