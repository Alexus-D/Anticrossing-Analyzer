"""
Извлечение параметров связи
"""

import numpy as np
import logging
from typing import Dict

from utils import useful_funcs

logger = logging.getLogger(__name__)


class CouplingExtractor:
    """Извлечение параметров связи из собственных мод"""
    
    def __init__(self, state_manager=None):
        self.state = state_manager
    
    def extract_coupling_params(self, resonator: Dict, eigenmodes: Dict) -> Dict:
        """
        Извлечь параметры связи из собственных мод
        
        Parameters
        ----------
        resonator : Dict
            Параметры резонатора
        eigenmodes : Dict
            Собственные моды системы
            
        Returns
        -------
        Dict
            Параметры связи для всех полей
        """
        kappa = resonator['kappa']
        beta = resonator['beta']
        cavity_freq = resonator['resonance_freq']
        plato = resonator['plato']
        
        fields = eigenmodes['fields'][0]
        cavity_complex = cavity_freq - 1j * beta
        
        J, Gamma, gamma, magnon_freq, alpha = [], [], [], [], []
        
        mode_1 = eigenmodes['modes'][0]
        mode_2 = eigenmodes['modes'][1]
        
        # Извлечение экспериментальных частот магнонов
        magnon_freq_experimental = []
        for i, field in enumerate(fields):
            mode_1_val = mode_1[i]
            mode_2_val = mode_2[i]
            magnon_complex = mode_1_val + mode_2_val - cavity_complex
            magnon_freq_experimental.append(magnon_complex.real)
        
        # Загрузка калибровочного сдвига
        try:
            if self.state:
                magnon_calibration = self.state.load('magnon_calibration')
                if magnon_calibration:
                    offset = magnon_calibration['offset']
                    gamma_g = magnon_calibration.get('gamma_g', 2.8e-3)
                else:
                    magnon_freq_calibrated, offset = useful_funcs.calibrate_magnon_frequency(
                        fields, np.array(magnon_freq_experimental)
                    )
                    gamma_g = 2.8e-3
            else:
                magnon_freq_calibrated, offset = useful_funcs.calibrate_magnon_frequency(
                    fields, np.array(magnon_freq_experimental)
                )
                gamma_g = 2.8e-3
        except Exception as e:
            logger.warning(f"Error loading magnon calibration: {e}")
            magnon_freq_calibrated, offset = useful_funcs.calibrate_magnon_frequency(
                fields, np.array(magnon_freq_experimental)
            )
            gamma_g = 2.8e-3
        
        # Используем откалиброванную частоту
        magnon_freq_calibrated = gamma_g * fields + offset
        
        # Расчет параметров связи
        for i, field in enumerate(fields):
            mode_1_val = mode_1[i]
            mode_2_val = mode_2[i]
            
            magnon_freq_calib = magnon_freq_calibrated[i]
            magnon_complex_from_modes = mode_1_val + mode_2_val - cavity_complex
            magnon_imag = magnon_complex_from_modes.imag
            magnon_complex_calibrated = magnon_freq_calib + 1j * magnon_imag
            
            delta = cavity_complex - magnon_complex_calibrated
            coupling = np.sqrt((mode_1_val - mode_2_val)**2 - delta**2) / 2
            
            J_val = coupling.real
            Gamma_val = -coupling.imag
            gamma_val = Gamma_val**2 / kappa
            alpha_val = -magnon_complex_calibrated.imag
            
            J.append(np.abs(J_val))
            Gamma.append(np.abs(Gamma_val))
            gamma.append(np.abs(gamma_val))
            magnon_freq.append(np.abs(magnon_freq_calib))
            alpha.append(np.abs(alpha_val))
        
        params = {
            'field': fields,
            'J': J,
            'Gamma': Gamma,
            'gamma': gamma,
            'magnon_freq': magnon_freq,
            'magnon_freq_experimental': magnon_freq_experimental,
            'magnon_offset': offset,
            'cavity_freq': cavity_freq * np.ones_like(fields),
            'alpha': alpha,
            'kappa': kappa * np.ones_like(fields),
            'beta': beta * np.ones_like(fields),
            'plato': plato
        }
        
        logger.info("✓ Coupling parameters extracted")
        return params
    
    def get_general_parameters(self, coupling_params: Dict) -> Dict:
        """
        Вычислить усредненные параметры системы
        
        Parameters
        ----------
        coupling_params : Dict
            Параметры связи для всех полей
            
        Returns
        -------
        Dict
            Усредненные параметры с погрешностями
        """
        kappa_array = np.array(coupling_params['kappa'])
        beta_array = np.array(coupling_params['beta'])
        cavity_freq_array = np.array(coupling_params['cavity_freq'])
        
        general_params = {
            'kappa': kappa_array[0],
            'kappa_err': 0.0,
            'beta': beta_array[0],
            'beta_err': 0.0,
            'cavity_freq': cavity_freq_array[0],
            'cavity_freq_err': 0.0,
            'plato': coupling_params['plato'],
            'plato_err': 0.0
        }
        
        # Параметры связи
        J_array = np.array(coupling_params['J'])
        general_params['J_mean'] = np.mean(J_array)
        general_params['J_err'] = np.std(J_array)
        
        Gamma_array = np.array(coupling_params['Gamma'])
        general_params['Gamma_mean'] = np.mean(Gamma_array)
        general_params['Gamma_err'] = np.std(Gamma_array)
        
        # Параметры магнонов
        gamma_array = np.array(coupling_params['gamma'])
        general_params['gamma_mean'] = np.mean(gamma_array)
        general_params['gamma_err'] = np.std(gamma_array)
        
        alpha_array = np.array(coupling_params['alpha'])
        general_params['alpha_mean'] = np.mean(alpha_array)
        general_params['alpha_err'] = np.std(alpha_array)
        
        magnon_freq_array = np.array(coupling_params['magnon_freq'])
        general_params['magnon_freq_mean'] = np.mean(magnon_freq_array)
        general_params['magnon_freq_err'] = np.std(magnon_freq_array)
        
        return general_params
