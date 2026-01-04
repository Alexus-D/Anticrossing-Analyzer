"""
Анализ параметров резонатора
"""

from typing import Dict
import numpy as np
import logging

from utils import click_funcs, interactive, useful_funcs
from .processing_stage import ProcessingStage
from io.data_loader import filter_data_by_range

logger = logging.getLogger(__name__)


class ResonatorAnalyzer(ProcessingStage):
    """Этап анализа резонатора"""
    
    def __init__(self, state_manager=None):
        super().__init__("resonator_analysis", state_manager)
    
    def execute(self, data: Dict, **kwargs) -> Dict:
        """
        Извлечь параметры резонатора через интерактивный выбор и фиттинг
        
        Returns
        -------
        Dict
            Параметры резонатора и данные для визуализации
        """
        # Интерактивный выбор параметров
        buttons = [
            ["Select Cavity Fit Region", ["cavity_fit_region", click_funcs.choose_range]],
            ["Select Cavity Frequency", ["cavity_frequency", click_funcs.choose_point]],
            ["Select Cavity Width", ["cavity_width", 
             lambda click, params, mode, ax: click_funcs.choose_points(click, params, mode, ax, num_points=2)]]
        ]
        
        selector = interactive.plot_interactive_contour_map(
            data=data,
            buttons=buttons,
            title='Select Resonator Parameters'
        )
        
        selected_params = selector.get_params()
        
        resonator_fit_region = selected_params['cavity_fit_region']
        resonance_freq = selected_params['cavity_frequency'][1]
        cavity_width = np.abs(selected_params['cavity_width'][0][1] - selected_params['cavity_width'][1][1])
        
        # Фильтрация данных в области фиттинга
        filtered_data = filter_data_by_range(
            data=data,
            x_range=resonator_fit_region['x_range'],
            y_range=resonator_fit_region['y_range']
        )
        
        freqs = filtered_data['y']
        s_value = filtered_data['z']
        
        # Усреднение S-параметра
        s_average = np.mean(np.abs(s_value), axis=0)
        res_index = np.argmin(np.abs(freqs - resonance_freq))
        
        res_magnitude = s_average[res_index]
        resonance_freq = freqs[res_index]
        plato = np.max(s_average)
        
        # Оценка начальных параметров
        estimated_params = useful_funcs.estimate_cavity_params(
            res_magnitude, resonance_freq, cavity_width, plato
        )
        
        # Фиттинг
        fitted_params = useful_funcs.fit_cavity_response(freqs, s_average, estimated_params)
        kappa = fitted_params['kappa']
        beta = fitted_params['beta']
        resonance_freq = fitted_params['resonance_freq']
        res_magnitude = fitted_params['res_magnitude']
        plato = fitted_params['plato']
        
        # Возвращаем параметры резонатора и данные для визуализации
        output_params = {
            'kappa': np.abs(kappa),
            'beta': np.abs(beta),
            'resonance_freq': np.abs(resonance_freq),
            'res_magnitude': np.abs(res_magnitude),
            'cavity_width': np.abs(cavity_width),
            'plato': np.abs(plato),
            'resonator_fit_region': resonator_fit_region,
            # Сохраняем данные для визуализации
            'freqs': freqs,
            's_average': s_average
        }
        
        return output_params
    
    def visualize_for_confirmation(self, result: Dict) -> Dict:
        """Показать экспериментальную и подогнанную кривые"""
        resonator_params = result
        
        # Извлекаем параметры
        freqs = resonator_params['freqs']
        s_average = resonator_params['s_average']
        kappa = resonator_params['kappa']
        beta = resonator_params['beta']
        resonance_freq = resonator_params['resonance_freq']
        plato = resonator_params['plato']
        
        # Подготовка данных для визуализации
        output_data = {}
        experimental_line = {
            'x': freqs, 
            'y': s_average, 
            'label': 'experimental average',
            'x_label': 'Frequency (GHz)',
            'y_label': 'S-parameter Magnitude'
        }
        
        # Построение подогнанной кривой по полученным параметрам
        modeled_s_params = np.abs(useful_funcs.cavity_model(
            freqs, kappa, beta, resonance_freq, plato
        ))
        modeled_line = {
            'x': freqs, 
            'y': modeled_s_params, 
            'label': 'fitted model',
            'x_label': 'Frequency (GHz)',
            'y_label': 'S-parameter Magnitude'
        }
        
        output_data['line1'] = experimental_line
        output_data['line2'] = modeled_line
        output_data['plot_type'] = 'two_line'
        
        return output_data
