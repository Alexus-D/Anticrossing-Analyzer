"""
Конфигурация приложения
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, List, Optional


@dataclass
class DataConfig:
    """Конфигурация данных"""
    data_dir: Path = field(default_factory=lambda: Path("../data"))
    filename: str = "Sphere in Al_Cu hybrid resonator 2nd harm S21.txt"
    delimiter: str = '\t'
    complex_format: str = 'db_amplitude'
    skip_rows: int = 0
    
    @property
    def filepath(self) -> Path:
        """Полный путь к файлу данных"""
        return self.data_dir / self.filename


@dataclass
class VisualizationConfig:
    """Настройки визуализации"""
    save_plots: bool = True
    plot_format: str = 'png'
    plot_dpi: int = 300
    figure_size: Tuple[int, int] = (12, 8)


@dataclass
class AppConfig:
    """Главная конфигурация приложения"""
    data: DataConfig = field(default_factory=DataConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    # Пути к директориям
    results_dir: Path = field(default_factory=lambda: Path("../results"))
    buffer_file: Path = field(default_factory=lambda: Path("buffer_data.pkl"))
    
    @classmethod
    def default(cls) -> 'AppConfig':
        """Создать конфигурацию по умолчанию"""
        return cls()
