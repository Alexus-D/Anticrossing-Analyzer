"""
Извлечение собственных мод системы
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class ModeExtractor:
    """Извлечение собственных мод из подогнанных пиков"""
    
    def construct_eigenmodes(self, fitted_peaks: Dict) -> Dict:
        """
        Построить собственные моды из пиков
        
        Parameters
        ----------
        fitted_peaks : Dict
            Подогнанные параметры пиков
            
        Returns
        -------
        Dict
            Собственные моды: {'modes': [mode1, mode2], 'fields': fields}
        """
        peak_modes = fitted_peaks['modes']
        
        widths = []
        frequencies = []
        fields = []
        
        for i, mode in enumerate(peak_modes):
            width = np.array(mode['widths'])
            width = sp.signal.medfilt(width, 11)  # Медианный фильтр
            
            frequency = np.array(mode['freqs'])
            frequency = sp.signal.medfilt(frequency, 11)
            
            widths.append(width)
            frequencies.append(frequency)
            fields.append(mode['fields'])
        
        widths = np.array(widths)
        frequencies = np.array(frequencies)
        fields = np.array(fields)
        
        # Создание комплексных мод
        modes = []
        for i, width in enumerate(widths):
            mode_complex = frequencies[i] + 1j * width / 2
            modes.append(mode_complex)
        
        # Визуализация
        self._visualize_modes(modes, fields)
        
        return {'modes': modes, 'fields': fields}
    
    def _visualize_modes(self, modes, fields):
        """Визуализировать собственные моды"""
        fig = plt.figure(figsize=(12, 6))
        ax = fig.subplots(2, 1)
        
        ax[0].set_title('Eigenmode Real Part (Frequency)')
        for i, mode in enumerate(modes):
            ax[0].plot(fields[i], mode.real, label=f'Mode {i+1}')
        ax[0].set_xlabel('Magnetic Field (Oe)')
        ax[0].set_ylabel('Frequency (GHz)')
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)
        
        ax[1].set_title('Eigenmode Imaginary Part (Damping)')
        for i, mode in enumerate(modes):
            ax[1].plot(fields[i], mode.imag, label=f'Mode {i+1}')
        ax[1].set_xlabel('Magnetic Field (Oe)')
        ax[1].set_ylabel('Damping (GHz)')
        ax[1].legend()
        ax[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
