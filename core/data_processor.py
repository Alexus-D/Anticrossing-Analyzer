"""
Предобработка данных
"""

from typing import Dict
import logging

from utils import click_funcs, interactive
from .processing_stage import ProcessingStage
from io.data_loader import filter_data_by_range

logger = logging.getLogger(__name__)


class DataProcessor(ProcessingStage):
    """Этап предобработки данных"""
    
    def __init__(self, state_manager=None):
        super().__init__("preprocessing", state_manager)
    
    def execute(self, data: Dict, **kwargs) -> Dict:
        """
        Выполнить предобработку: выбор диапазона и фильтрация
        
        Returns
        -------
        Dict
            Отфильтрованные данные с параметрами
        """
        # Интерактивный выбор диапазона
        buttons = [["Select Range", ["data_range", click_funcs.choose_range]]]
        selector = interactive.plot_interactive_contour_map(
            data=data,
            buttons=buttons,
            title='Select Data Range'
        )
        
        data_range = selector.get_params()["data_range"]
        
        # Фильтрация данных
        filtered_data = filter_data_by_range(
            data=data,
            x_range=data_range['x_range'],
            y_range=data_range['y_range']
        )
        
        # Добавляем параметры в отфильтрованные данные
        filtered_data['data_range'] = data_range
        
        return filtered_data
    
    def visualize_for_confirmation(self, result: Dict) -> Dict:
        """Показать отфильтрованные данные"""
        return result
