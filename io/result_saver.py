"""
Сохранение результатов анализа
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class ResultSaver:
    """Сохранение результатов анализа"""
    
    def __init__(self, results_dir: Path = None):
        if results_dir is None:
            results_dir = Path("../results")
        self.results_dir = Path(results_dir)
    
    def save_all_results(self, coupling_params: Dict, general_params: Dict, 
                        eigenmodes: Dict, data: Dict = None) -> Path:
        """
        Сохранить все результаты анализа
        
        Parameters
        ----------
        coupling_params : Dict
            Параметры связи
        general_params : Dict
            Усредненные параметры
        eigenmodes : Dict
            Собственные моды
        data : Dict, optional
            Экспериментальные данные
            
        Returns
        -------
        Path
            Путь к директории с результатами
        """
        # Создание директории с timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        results_path = self.results_dir / timestamp
        os.makedirs(results_path, exist_ok=True)
        
        logger.info(f"Saving results to: {results_path}")
        
        # Сохранение текстовых файлов
        self._save_general_parameters(results_path, general_params)
        self._save_field_dependent_parameters(results_path, coupling_params)
        self._save_eigenmode_data(results_path, eigenmodes, coupling_params, general_params)
        
        # Сохранение графиков
        self._save_system_parameters_plot(results_path, coupling_params, eigenmodes)
        
        logger.info(f"✓ Results saved successfully")
        return results_path
    
    def _save_general_parameters(self, path: Path, params: Dict):
        """Сохранить усредненные параметры"""
        filepath = path / 'general_parameters.txt'
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("УСРЕДНЕННЫЕ ПАРАМЕТРЫ СИСТЕМЫ\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("ПАРАМЕТРЫ РЕЗОНАТОРА:\n")
            f.write("-" * 70 + "\n")
            f.write(f"Частота резонатора:     ω_c = {params['cavity_freq']:.6f} ГГц\n")
            f.write(f"Внешнее затухание:      κ   = {params['kappa']:.6f} ГГц\n")
            f.write(f"Внутреннее затухание:   β   = {params['beta']:.6f} ГГц\n")
            f.write(f"Плато S-параметра:      S₀  = {params['plato']:.6f}\n\n")
            
            f.write("ПАРАМЕТРЫ СВЯЗИ:\n")
            f.write("-" * 70 + "\n")
            f.write(f"Когерентная связь:      J   = {params['J_mean']:.6f} ± {params['J_err']:.6f} ГГц\n")
            f.write(f"Диссипативная связь:    Γ   = {params['Gamma_mean']:.6f} ± {params['Gamma_err']:.6f} ГГц\n\n")
            
            f.write("ПАРАМЕТРЫ МАГНОНОВ:\n")
            f.write("-" * 70 + "\n")
            f.write(f"Средняя частота:        ω_m = {params['magnon_freq_mean']:.6f} ± {params['magnon_freq_err']:.6f} ГГц\n")
            f.write(f"Собственное затухание:  α   = {params['alpha_mean']:.6f} ± {params['alpha_err']:.6f} ГГц\n")
            f.write(f"Индуцированное затух.:  γ   = {params['gamma_mean']:.6f} ± {params['gamma_err']:.6f} ГГц\n\n")
            
            f.write("=" * 70 + "\n")
    
    def _save_field_dependent_parameters(self, path: Path, params: Dict):
        """Сохранить параметры по полям"""
        filepath = path / 'field_dependent_parameters.txt'
        fields = params['field']
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 120 + "\n")
            f.write("ПАРАМЕТРЫ СВЯЗИ И МАГНОНОВ ДЛЯ КАЖДОГО ЗНАЧЕНИЯ МАГНИТНОГО ПОЛЯ\n")
            f.write("=" * 120 + "\n\n")
            
            header = f"{'Поле (Э)':>12} {'ω_m (ГГц)':>12} {'J (ГГц)':>12} {'Γ (ГГц)':>12} {'α (ГГц)':>12} {'γ (ГГц)':>12}\n"
            f.write(header)
            f.write("-" * 120 + "\n")
            
            for i, field in enumerate(fields):
                line = f"{field:12.2f} {params['magnon_freq'][i]:12.6f} "
                line += f"{params['J'][i]:12.6f} {params['Gamma'][i]:12.6f} "
                line += f"{params['alpha'][i]:12.6f} {params['gamma'][i]:12.6f}\n"
                f.write(line)
    
    def _save_eigenmode_data(self, path: Path, eigenmodes: Dict, 
                            coupling_params: Dict, general_params: Dict):
        """Сохранить данные собственных мод"""
        filepath = path / 'eigenmodes_data.txt'
        fields = eigenmodes['fields'][0]
        mode_1 = eigenmodes['modes'][0]
        mode_2 = eigenmodes['modes'][1]
        
        # Восстановленные моды
        reconstructed_modes = self._reconstruct_modes(general_params, coupling_params)
        rec_plus = reconstructed_modes['mode_plus']
        rec_minus = reconstructed_modes['mode_minus']
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write("ДАННЫЕ СОБСТВЕННЫХ МОД\n")
            f.write("=" * 100 + "\n\n")
            
            header = f"{'Поле (Э)':>12} {'Mode1_Re':>12} {'Mode1_Im':>12} {'Mode2_Re':>12} {'Mode2_Im':>12}\n"
            f.write(header)
            f.write("-" * 100 + "\n")
            
            for i, field in enumerate(fields):
                line = f"{field:12.2f} {mode_1.real[i]:12.6f} {mode_1.imag[i]:12.6f} "
                line += f"{mode_2.real[i]:12.6f} {mode_2.imag[i]:12.6f}\n"
                f.write(line)
    
    def _reconstruct_modes(self, general_params: Dict, coupling_params: Dict) -> Dict:
        """Восстановить моды из параметров"""
        fields = coupling_params['field']
        alpha = general_params['alpha_mean']
        beta = general_params['beta']
        gamma = general_params['gamma_mean']
        kappa = general_params['kappa']
        G = general_params['Gamma_mean']
        J = general_params['J_mean']
        magnon_freqs = coupling_params['magnon_freq']
        cavity_freq = general_params['cavity_freq']
        
        cavity_complex = cavity_freq - 1j * beta
        
        mode_plus = []
        mode_minus = []
        
        for i, field in enumerate(fields):
            magnon_complex = magnon_freqs[i] - 1j * alpha
            coupling = J - 1j * G
            plus = ((cavity_complex + magnon_complex) / 2 + 
                   np.sqrt(coupling**2 + ((cavity_complex - magnon_complex) / 2)**2))
            minus = ((cavity_complex + magnon_complex) / 2 - 
                    np.sqrt(coupling**2 + ((cavity_complex - magnon_complex) / 2)**2))
            mode_plus.append(plus)
            mode_minus.append(minus)
        
        return {
            'mode_plus': np.array(mode_plus),
            'mode_minus': np.array(mode_minus),
            'fields': fields
        }
    
    def _save_system_parameters_plot(self, path: Path, coupling_params: Dict, eigenmodes: Dict):
        """Сохранить график параметров системы"""
        fields = coupling_params['field']
        mode_1 = eigenmodes['modes'][0]
        mode_2 = eigenmodes['modes'][1]
        
        fig = plt.figure(figsize=(14, 10))
        plt.rcParams.update({'font.size': 10})
        
        # График 1: Параметры резонатора
        ax1 = plt.subplot(3, 2, 1)
        ax1.plot(fields, coupling_params['kappa'], 'b-', linewidth=2, label='κ (external)')
        ax1.plot(fields, coupling_params['beta'], 'r-', linewidth=2, label='β (internal)')
        ax1.set_title('Resonator Loss Rates', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Magnetic Field (Oe)')
        ax1.set_ylabel('Loss Rate (GHz)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # График 2: Параметры связи
        ax2 = plt.subplot(3, 2, 2)
        ax2.plot(fields, coupling_params['J'], 'g-', linewidth=2, label='J (coherent)')
        ax2.plot(fields, coupling_params['Gamma'], 'm-', linewidth=2, label='Γ (dissipative)')
        ax2.set_title('Coupling Parameters', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Magnetic Field (Oe)')
        ax2.set_ylabel('Coupling Strength (GHz)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # График 3: Параметры магнонов
        ax3 = plt.subplot(3, 2, 3)
        ax3.plot(fields, coupling_params['alpha'], 'b-', linewidth=2, label='α (intrinsic)')
        ax3.plot(fields, coupling_params['gamma'], 'r-', linewidth=2, label='γ (induced)')
        ax3.set_title('Magnon Loss Rates', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Magnetic Field (Oe)')
        ax3.set_ylabel('Loss Rate (GHz)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # График 4: Частоты
        ax4 = plt.subplot(3, 2, 4)
        ax4.plot(fields, coupling_params['magnon_freq'], 'b-', linewidth=2, label='Magnon')
        ax4.axhline(y=coupling_params['cavity_freq'][0], color='r', 
                   linestyle='--', linewidth=2, label='Cavity')
        ax4.set_title('Bare Frequencies', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Magnetic Field (Oe)')
        ax4.set_ylabel('Frequency (GHz)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # График 5: Собственные моды (частоты)
        ax5 = plt.subplot(3, 2, 5)
        ax5.plot(fields, mode_1.real, 'b-', linewidth=2, label='Mode 1')
        ax5.plot(fields, mode_2.real, 'r-', linewidth=2, label='Mode 2')
        ax5.set_title('Eigenmode Frequencies', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Magnetic Field (Oe)')
        ax5.set_ylabel('Frequency (GHz)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # График 6: Собственные моды (затухание)
        ax6 = plt.subplot(3, 2, 6)
        ax6.plot(fields, mode_1.imag, 'b-', linewidth=2, label='Mode 1')
        ax6.plot(fields, mode_2.imag, 'r-', linewidth=2, label='Mode 2')
        ax6.set_title('Eigenmode Damping Rates', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Magnetic Field (Oe)')
        ax6.set_ylabel('Damping Rate (GHz)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout(pad=2.0)
        plt.savefig(path / 'system_parameters.png', dpi=300, bbox_inches='tight')
        plt.close()
