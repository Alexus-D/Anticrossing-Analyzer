"""
Фиттинг пиков моделью Фано
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import logging
from typing import Dict

from utils import useful_funcs
from config.physics_config import PhysicsConfig

logger = logging.getLogger(__name__)


class PeakFitter:
    """Фиттинг пиков с моделью Фано"""
    
    def __init__(self, config=None):
        self.config = config
    
    def fit_peaks(self, peaks_data: Dict, show_progress: bool = True) -> Dict:
        """
        Фитировать все пики моделью Фано
        
        Parameters
        ----------
        peaks_data : Dict
            Данные с найденными пиками
        show_progress : bool
            Показывать прогресс фиттинга
            
        Returns
        -------
        Dict
            Подогнанные параметры пиков
        """
        modes = peaks_data['modes']
        data_filtered = peaks_data['data_filtered']
        
        initial_params = [0, 0, 1.0, 0, 0]  # freq, width, q, a, offset
        
        if show_progress:
            plt.ion()
            fig = plt.figure(figsize=(10, 6))
            ax = fig.add_subplot(1, 1, 1)
            plt.show(block=False)
        
        for j, mode in enumerate(modes):
            fields = mode['fields']
            for i, field in enumerate(fields):
                freqs = data_filtered['y']
                field_idx = np.argmin(np.abs(data_filtered['x'] - field))
                s_values = np.abs(data_filtered['z'][field_idx, :])
                field_value = data_filtered['x'][field_idx]
                
                peak_freq = mode['freqs'][i]
                peak_width = mode['widths'][i]
                
                # Определение области фиттинга
                fit_region = (peak_freq - peak_width * 1.5, peak_freq + peak_width * 1.5)
                freq_indices = np.where((freqs >= fit_region[0]) & (freqs <= fit_region[1]))[0]
                
                local_freqs = freqs[freq_indices]
                local_s_values = s_values[freq_indices]
                
                # Начальные параметры
                amplitude_offset = (np.min(local_s_values) if PhysicsConfig.PEAK_TYPE == 'maximum' 
                                   else np.max(local_s_values))
                a = (np.max(local_s_values) - amplitude_offset if PhysicsConfig.PEAK_TYPE == 'maximum'
                    else amplitude_offset - np.min(local_s_values))
                
                initial_params[0] = peak_freq
                initial_params[1] = peak_width
                initial_params[3] = a
                initial_params[4] = amplitude_offset
                
                try:
                    popt, _ = sp.optimize.curve_fit(
                        useful_funcs.fano_model,
                        local_freqs,
                        local_s_values,
                        p0=[peak_freq, peak_width, 1.0, a, amplitude_offset],
                        maxfev=500000
                    )
                    
                    fitted_freq = popt[0]
                    fitted_width = popt[1]
                    fitted_q = popt[2]
                    fitted_a = popt[3]
                    fitted_offset = popt[4]
                    
                    initial_params[2] = fitted_q
                    
                    modes[j]['freqs'][i] = fitted_freq
                    modes[j]['widths'][i] = fitted_width
                    modes[j]['amplitude_offset'] = fitted_offset
                    modes[j]['fano_q'] = fitted_q
                    modes[j]['fano_a'] = fitted_a
                    modes[j]['field'] = field_value
                    
                except Exception as e:
                    logger.warning(f"[Peak {j+1}, Field {field:.1f}] Fitting Error: {e}")
                    continue
                
                # Визуализация прогресса
                if show_progress:
                    ax.clear()
                    ax.set_title(f'Fitting Peak {j+1} at Field {field_value:.1f} Oe')
                    ax.set_xlabel('Frequency (GHz)')
                    ax.set_ylabel('S-parameter Magnitude')
                    ax.plot(local_freqs, local_s_values, 'b.', label='Data')
                    fitted_freqs = np.linspace(local_freqs[0], local_freqs[-1], 500)
                    fitted_curve = useful_funcs.fano_model(fitted_freqs, *popt)
                    ax.plot(fitted_freqs, fitted_curve, 'r-', label='Fitted Curve')
                    ax.legend()
                    plt.draw()
                    plt.pause(0.01)
        
        if show_progress:
            plt.ioff()
            plt.close()
        
        return {'modes': modes}
