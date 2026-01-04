"""
Калибровка магнонов
"""

from typing import Dict
import numpy as np
import logging

from utils import click_funcs, interactive, useful_funcs
from .processing_stage import ProcessingStage

logger = logging.getLogger(__name__)


class MagnonCalibrator(ProcessingStage):
    """Этап калибровки магнонов"""
    
    def __init__(self, state_manager=None):
        super().__init__("magnon_calibration", state_manager)
    
    def execute(self, data: Dict, **kwargs) -> Dict:
        """
        Калибровать частоту магнонов по гиромагнитному соотношению
        
        Returns
        -------
        Dict
            Параметры калибровки
        """
        # Интерактивный выбор точек калибровки
        buttons = [[
            "Select Magnon Frequencies", 
            ["magnon_points", 
             lambda click, params, mode, ax: click_funcs.choose_points(click, params, mode, ax, num_points=5)]
        ]]
        
        selector = interactive.plot_interactive_contour_map(
            data=data,
            title='Select Magnon Frequencies for Calibration',
            buttons=buttons
        )
        
        magnon_points = selector.get_params()['magnon_points']
        fields = np.array([point[0] for point in magnon_points])
        magnon_freqs_experimental = np.array([point[1] for point in magnon_points])
        
        # Калибровка
        magnon_freqs_calibrated, offset = useful_funcs.calibrate_magnon_frequency(
            fields, magnon_freqs_experimental
        )
        
        output_params = {
            'offset': offset,
            'magnon_freqs_calibrated': magnon_freqs_calibrated,
            'gamma_g': 2.8e-3  # Гиромагнитное отношение
        }
        
        return output_params
    
    def visualize_for_confirmation(self, result: Dict) -> Dict:
        """Для калибровки магнонов нет специальной визуализации"""
        # Возвращаем пустые данные, т.к. калибровка не требует визуализации
        return {'plot_type': 'contour', 'x': [0], 'y': [0], 'z': [[0]]}
    
    def run_with_confirmation(self, data: Dict, load_cached: bool = False, **kwargs):
        """
        Переопределяем метод, т.к. калибровка не требует визуализации результата
        Просто выполняем и сохраняем
        """
        if load_cached:
            cached = self.state.load(self.stage_name)
            if cached:
                logger.info(f"✓ [{self.stage_name}] Loaded from cache")
                return cached
        
        logger.info(f"⚙ [{self.stage_name}] Executing...")
        result = self.execute(data, **kwargs)
        self.state.save(self.stage_name, result)
        logger.info(f"✓ [{self.stage_name}] Completed")
        return result
