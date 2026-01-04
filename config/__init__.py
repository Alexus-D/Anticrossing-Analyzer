"""
Модуль конфигурации
"""

from .settings import AppConfig, DataConfig, VisualizationConfig
from .physics_config import PhysicsConfig
from .interactive_config import InteractiveConfig

__all__ = [
    'AppConfig',
    'PhysicsConfig',
    'DataConfig',
    'VisualizationConfig',
    'InteractiveConfig',
]
