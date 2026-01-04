"""
Модуль анализа данных
"""

from .peak_fitting import PeakFitter
from .mode_extractor import ModeExtractor
from .coupling_extractor import CouplingExtractor

__all__ = [
    'PeakFitter',
    'ModeExtractor',
    'CouplingExtractor',
]
