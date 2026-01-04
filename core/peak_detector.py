"""
Поиск и отслеживание пиков
"""

from typing import Dict, List
import numpy as np
import logging

from utils import click_funcs, interactive, useful_funcs
from config.physics_config import PhysicsConfig
from .processing_stage import ProcessingStage
from io.data_loader import filter_data_by_range

logger = logging.getLogger(__name__)


class PeakDetector(ProcessingStage):
    """Этап поиска и отслеживания пиков"""
    
    def __init__(self, state_manager=None):
        super().__init__("peak_detection", state_manager)
    
    def execute(self, data: Dict, **kwargs) -> Dict:
        """
        Найти и отследить пики во всем диапазоне полей
        
        Returns
        -------
        Dict
            Найденные пики с данными
        """
        # Выбор срезов для определения диапазона полей
        field_1 = self._choose_slice(data, num_slice=1)
        field_2 = self._choose_slice(data, num_slice=2)
        
        peaks_field_range = (min(field_1, field_2), max(field_1, field_2))
        
        data_filtered = filter_data_by_range(data=data, x_range=peaks_field_range)
        
        # Интерактивный выбор пиков и параметров поиска
        buttons = [
            ["Select Peaks", ["selected_peaks",
             lambda click, params, mode, ax: click_funcs.choose_points(click, params, mode, ax, num_points=2)]],
            ["Min Distance Between Peaks", ["min_distance",
             lambda click, params, mode, ax: click_funcs.choose_points(click, params, mode, ax, num_points=2)]]
        ]
        
        selector = interactive.plot_interactive_contour_map(
            data=data_filtered,
            title='Select Peaks',
            buttons=buttons
        )
        
        peaks = selector.get_params()['selected_peaks']
        min_distance = selector.get_params()['min_distance']
        min_distance = np.abs(min_distance[0][1] - min_distance[1][1])
        peaks = [{"field": peak[0], "freq": peak[1]} for peak in peaks]
        
        # Определение параметров поиска для каждого пика
        peak_search_params = []
        for i, peak in enumerate(peaks):
            freqs = data_filtered['y']
            field_idx = np.argmin(np.abs(data_filtered['x'] - peak['field']))
            s_values = np.abs(data_filtered['z'][field_idx, :])
            
            chosen_peak_params = self._choose_peak_params(
                freqs, s_values, peak['field'], peak_num=i+1
            )
            
            current_prominence = chosen_peak_params['prominence']
            current_width = chosen_peak_params['width']
            current_freq = chosen_peak_params['peak_freq']
            
            peak_search_params.append({
                'peak_freq': current_freq,
                'prominence': current_prominence,
                'width': current_width,
                'min_distance': min_distance
            })
        
        # Отслеживание пиков по всем полям
        fields = data_filtered['x']
        found_modes = [{'freqs': [], 'fields': [], 'magnitudes': [], 
                       'prominences': [], 'widths': []} 
                      for _ in range(len(peak_search_params))]
        
        for i, peak in enumerate(peak_search_params):
            for j, field in enumerate(fields):
                try:
                    found_peak = useful_funcs.find_peak_flexible(
                        freqs=data_filtered['y'],
                        s_values=np.abs(data_filtered['z'][j, :]),
                        expected_freq=peak['peak_freq'],
                        expected_width=peak['width'],
                        expected_prominence=peak['prominence'],
                        search_window=peak['min_distance']
                    )
                    
                    found_modes[i]['freqs'].append(found_peak['freq'])
                    found_modes[i]['fields'].append(field)
                    found_modes[i]['magnitudes'].append(found_peak['magnitude'])
                    found_modes[i]['prominences'].append(found_peak['prominence'])
                    found_modes[i]['widths'].append(found_peak['width'])
                    
                    # Обновляем параметры для следующей итерации
                    peak_search_params[i]['peak_freq'] = found_peak['freq']
                    peak_search_params[i]['width'] = found_peak['width']
                    peak_search_params[i]['prominence'] = found_peak['prominence'] * 0.8
                    
                except ValueError as e:
                    logger.warning(f"[Peak {i+1}, Field {field:.1f}] Error: {e}")
                    continue
        
        # Возвращаем результаты анализа и сохраняем данные для визуализации
        result = {
            'modes': found_modes,
            # Сохраняем данные для последующей визуализации
            'data_filtered': data_filtered
        }
        
        return result
    
    def _choose_slice(self, data: Dict, num_slice: int) -> float:
        """Выбрать срез данных и вернуть значение поля"""
        buttons = [["Select Slice", ["slice_point", click_funcs.choose_point]]]
        selector = interactive.plot_interactive_contour_map(
            data=data,
            title=f'Select Slice {num_slice}',
            buttons=buttons
        )
        
        slice_point = selector.get_params()['slice_point']
        field = slice_point[0]
        
        return field
    
    def _choose_peak_params(self, freqs: np.ndarray, s_values: np.ndarray, 
                           field: float, peak_num: int) -> Dict:
        """Выбрать параметры для поиска пика"""
        # Подготовка данных для визуализации
        data_line = {
            'line': {
                'x': freqs,
                'y': s_values,
                'label': f'S-parameter at Field {field}',
                'x_label': 'Frequency (GHz)',
                'y_label': 'S-parameter Magnitude'
            },
            'plot_type': 'one_line'
        }
        
        buttons = [
            ["Select Prominence", ["prominence",
             lambda click, params, mode, ax: click_funcs.choose_points(click, params, mode, ax, num_points=2)]],
            ["Select Width", ["width",
             lambda click, params, mode, ax: click_funcs.choose_points(click, params, mode, ax, num_points=2)]],
            ["Peak frequency", ["peak_freq", click_funcs.choose_point]]
        ]
        
        selector = interactive.plot_interactive_contour_map(
            data=data_line,
            title=f'Select Parameters for Peak {peak_num}',
            buttons=buttons
        )
        
        prominence_points = selector.get_params()['prominence']
        width_points = selector.get_params()['width']
        peak_freq = selector.get_params()['peak_freq'][0]
        
        prominence = np.abs(prominence_points[0][1] - prominence_points[1][1])
        width = np.abs(width_points[0][0] - width_points[1][0])
        
        return {
            'prominence': prominence,
            'width': width,
            'peak_freq': peak_freq
        }
    
    def visualize_for_confirmation(self, result: Dict) -> Dict:
        """Показать найденные пики на контурной карте"""
        data_filtered = result['data_filtered']
        modes = result['modes']
        
        # Подготовка данных для визуализации
        viz_data = data_filtered.copy()
        viz_data['found_peaks'] = {
            'modes': modes,
            'plot_type': 'peaks'
        }
        
        return viz_data
