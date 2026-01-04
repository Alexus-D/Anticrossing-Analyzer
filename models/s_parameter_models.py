"""
ООП обертки для физических моделей S-параметров

Классы предоставляют объектно-ориентированный интерфейс
к функциям из оригинального models.py
"""

import numpy as np
from typing import Dict, Optional, Union
from dataclasses import dataclass, field

from .physical_models import (
    anticrossing_one_mode_model,
    anticrossing_multimode_model,
    cavity_only_model,
    calculate_magnon_frequency_array,
    calculate_dissipative_coupling,
    convert_to_radians,
    convert_dB_to_linear,
    convert_linear_to_dB,
    validate_physical_constraints
)
from config.physics_config import PhysicsConfig


@dataclass
class CouplingParameters:
    """Параметры связи магнон-фотонной системы"""
    J: float  # Когерентная связь (ГГц)
    Gamma: float  # Диссипативная связь (ГГц)
    gamma: float  # Внешние потери магнонов (ГГц)
    alpha: float  # Внутренние потери магнонов (ГГц)
    
    def validate(self):
        """Проверка физических ограничений"""
        if self.J < 0:
            raise ValueError(f"J должно быть положительным: {self.J}")
        if self.gamma < 0:
            raise ValueError(f"gamma должно быть положительным: {self.gamma}")
        if self.alpha < 0:
            raise ValueError(f"alpha должно быть положительным: {self.alpha}")


@dataclass
class ResonatorParameters:
    """Параметры резонатора"""
    wc: float  # Резонансная частота (ГГц)
    kappa: float  # Внешние потери (ГГц)
    beta: float  # Внутренние потери (ГГц)
    
    def validate(self):
        """Проверка физических ограничений"""
        if self.wc <= 0:
            raise ValueError(f"wc должно быть положительным: {self.wc}")
        if self.kappa < 0:
            raise ValueError(f"kappa должно быть положительным: {self.kappa}")
        if self.beta < 0:
            raise ValueError(f"beta должно быть положительным: {self.beta}")
    
    @property
    def total_losses(self) -> float:
        """Полные потери резонатора"""
        return self.kappa + self.beta
    
    @property
    def Q_factor(self) -> float:
        """Добротность резонатора"""
        return self.wc / self.total_losses if self.total_losses > 0 else np.inf


@dataclass
class MagnonParameters:
    """Параметры магнонной моды"""
    H0: float  # Поле калибровки (Э)
    w0: float  # Частота калибровки (ГГц)
    gamma_g: float = field(default=PhysicsConfig.GYROMAGNETIC_RATIO)  # Гиромагнитное отношение
    
    def validate(self):
        """Проверка физических ограничений"""
        if self.H0 <= 0:
            raise ValueError(f"H0 должно быть положительным: {self.H0}")
        if self.w0 <= 0:
            raise ValueError(f"w0 должно быть положительным: {self.w0}")
        if self.gamma_g <= 0:
            raise ValueError(f"gamma_g должно быть положительным: {self.gamma_g}")


class AnticrossingModel:
    """
    ООП обертка для модели антикроссинга
    
    Инкапсулирует параметры системы и предоставляет удобный интерфейс
    для расчета S-параметров
    
    Examples
    --------
    >>> resonator = ResonatorParameters(wc=3.4, kappa=0.01, beta=0.005)
    >>> coupling = CouplingParameters(J=0.02, Gamma=0.01, gamma=0.01, alpha=0.005)
    >>> magnon = MagnonParameters(H0=2900, w0=3.4)
    >>> 
    >>> model = AnticrossingModel(resonator, coupling, magnon)
    >>> s21 = model.calculate_s_parameter(freq, field, s_type='S21')
    """
    
    def __init__(
        self,
        resonator: ResonatorParameters,
        coupling: CouplingParameters,
        magnon: MagnonParameters
    ):
        """
        Инициализация модели
        
        Parameters
        ----------
        resonator : ResonatorParameters
            Параметры резонатора
        coupling : CouplingParameters
            Параметры связи
        magnon : MagnonParameters
            Параметры магнонной моды
        """
        self.resonator = resonator
        self.coupling = coupling
        self.magnon = magnon
        
        # Валидация при создании
        self.validate()
    
    def validate(self):
        """Проверка всех параметров"""
        self.resonator.validate()
        self.coupling.validate()
        self.magnon.validate()
    
    def to_dict(self) -> Dict:
        """Преобразовать в словарь для оригинальных функций"""
        return {
            'wc': self.resonator.wc,
            'kappa': self.resonator.kappa,
            'beta': self.resonator.beta,
            'J': self.coupling.J,
            'Gamma': self.coupling.Gamma,
            'gamma': self.coupling.gamma,
            'alpha': self.coupling.alpha,
            'H0': self.magnon.H0,
            'w0': self.magnon.w0,
            'gamma_g': self.magnon.gamma_g
        }
    
    def calculate_s_parameter(
        self,
        freq: np.ndarray,
        field: np.ndarray,
        s_type: str = 'S21'
    ) -> np.ndarray:
        """
        Рассчитать S-параметр
        
        Parameters
        ----------
        freq : np.ndarray
            Массив частот (ГГц)
        field : np.ndarray
            Массив магнитных полей (Э)
        s_type : str
            Тип S-параметра ('S21' или 'S12')
            
        Returns
        -------
        np.ndarray
            Комплексный массив S-параметров
        """
        params_dict = self.to_dict()
        return anticrossing_one_mode_model(
            freq, field, params_dict, s_type=s_type
        )
    
    def update_resonator(self, **kwargs):
        """Обновить параметры резонатора"""
        for key, value in kwargs.items():
            if hasattr(self.resonator, key):
                setattr(self.resonator, key, value)
        self.resonator.validate()
    
    def update_coupling(self, **kwargs):
        """Обновить параметры связи"""
        for key, value in kwargs.items():
            if hasattr(self.coupling, key):
                setattr(self.coupling, key, value)
        self.coupling.validate()
    
    def update_magnon(self, **kwargs):
        """Обновить параметры магнонов"""
        for key, value in kwargs.items():
            if hasattr(self.magnon, key):
                setattr(self.magnon, key, value)
        self.magnon.validate()
    
    @classmethod
    def from_dict(cls, params: Dict) -> 'AnticrossingModel':
        """
        Создать из словаря параметров
        
        Parameters
        ----------
        params : Dict
            Словарь со всеми параметрами
            
        Returns
        -------
        AnticrossingModel
            Экземпляр модели
        """
        resonator = ResonatorParameters(
            wc=params['wc'],
            kappa=params['kappa'],
            beta=params['beta']
        )
        coupling = CouplingParameters(
            J=params['J'],
            Gamma=params.get('Gamma', 0.0),
            gamma=params['gamma'],
            alpha=params['alpha']
        )
        magnon = MagnonParameters(
            H0=params.get('H0', 2900),
            w0=params.get('w0', 3.4),
            gamma_g=params.get('gamma_g', PhysicsConfig.GYROMAGNETIC_RATIO)
        )
        return cls(resonator, coupling, magnon)
    
    def __repr__(self) -> str:
        return (
            f"AnticrossingModel(\n"
            f"  resonator: wc={self.resonator.wc:.4f} GHz, Q={self.resonator.Q_factor:.1f}\n"
            f"  coupling: J={self.coupling.J:.4f} GHz, Γ={self.coupling.Gamma:.4f} GHz\n"
            f"  magnon: H0={self.magnon.H0:.1f} Oe, w0={self.magnon.w0:.4f} GHz\n"
            f")"
        )


class CavityModel:
    """
    ООП обертка для модели резонатора без магнонов
    
    Examples
    --------
    >>> cavity = CavityModel(wc=3.4, kappa=0.01, beta=0.005)
    >>> s21 = cavity.calculate_s_parameter(freq)
    >>> print(f"Q-factor: {cavity.Q_factor:.1f}")
    """
    
    def __init__(
        self,
        wc: float,
        kappa: float,
        beta: float
    ):
        """
        Инициализация модели резонатора
        
        Parameters
        ----------
        wc : float
            Резонансная частота (ГГц)
        kappa : float
            Внешние потери (ГГц)
        beta : float
            Внутренние потери (ГГц)
        """
        self.params = ResonatorParameters(wc=wc, kappa=kappa, beta=beta)
        self.params.validate()
    
    def calculate_s_parameter(self, freq: np.ndarray) -> np.ndarray:
        """
        Рассчитать S-параметр резонатора
        
        Parameters
        ----------
        freq : np.ndarray
            Массив частот (ГГц)
            
        Returns
        -------
        np.ndarray
            Комплексный массив S-параметров
        """
        return cavity_only_model(
            freq, self.params.wc, self.params.kappa, self.params.beta
        )
    
    @property
    def wc(self) -> float:
        return self.params.wc
    
    @property
    def kappa(self) -> float:
        return self.params.kappa
    
    @property
    def beta(self) -> float:
        return self.params.beta
    
    @property
    def Q_factor(self) -> float:
        """Добротность резонатора"""
        return self.params.Q_factor
    
    @property
    def total_losses(self) -> float:
        """Полные потери"""
        return self.params.total_losses
    
    def update(self, **kwargs):
        """Обновить параметры"""
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)
        self.params.validate()
    
    def __repr__(self) -> str:
        return (
            f"CavityModel(wc={self.wc:.4f} GHz, "
            f"κ={self.kappa:.4f} GHz, β={self.beta:.4f} GHz, "
            f"Q={self.Q_factor:.1f})"
        )


class MagnonFrequencyCalculator:
    """
    Калькулятор частоты магнонной моды от магнитного поля
    
    Examples
    --------
    >>> calculator = MagnonFrequencyCalculator(H0=2900, w0=3.4)
    >>> fields = np.linspace(2800, 3000, 100)
    >>> frequencies = calculator.calculate(fields)
    """
    
    def __init__(
        self,
        H0: float,
        w0: float,
        gamma_g: Optional[float] = None
    ):
        """
        Инициализация калькулятора
        
        Parameters
        ----------
        H0 : float
            Поле калибровки (Э)
        w0 : float
            Частота калибровки (ГГц)
        gamma_g : float, optional
            Гиромагнитное отношение (ГГц/Э)
        """
        if gamma_g is None:
            gamma_g = PhysicsConfig.GYROMAGNETIC_RATIO
        
        self.params = MagnonParameters(H0=H0, w0=w0, gamma_g=gamma_g)
        self.params.validate()
    
    def calculate(self, field: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Рассчитать частоту магнонной моды
        
        Parameters
        ----------
        field : float or np.ndarray
            Магнитное поле (Э)
            
        Returns
        -------
        float or np.ndarray
            Частота магнонной моды (ГГц)
        """
        params_dict = {
            'H0': self.params.H0,
            'w0': self.params.w0,
            'gamma_g': self.params.gamma_g
        }
        return calculate_magnon_frequency_array(field, params_dict)
    
    def inverse(self, frequency: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Найти поле для заданной частоты (обратная функция)
        
        Parameters
        ----------
        frequency : float or np.ndarray
            Частота (ГГц)
            
        Returns
        -------
        float or np.ndarray
            Магнитное поле (Э)
        """
        # ω(H) = ω0 + γ_g * (H - H0)
        # H = H0 + (ω - ω0) / γ_g
        return self.params.H0 + (frequency - self.params.w0) / self.params.gamma_g
    
    @property
    def H0(self) -> float:
        return self.params.H0
    
    @property
    def w0(self) -> float:
        return self.params.w0
    
    @property
    def gamma_g(self) -> float:
        return self.params.gamma_g
    
    def update(self, **kwargs):
        """Обновить параметры калибровки"""
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)
        self.params.validate()
    
    def __repr__(self) -> str:
        return (
            f"MagnonFrequencyCalculator("
            f"H0={self.H0:.1f} Oe, w0={self.w0:.4f} GHz, "
            f"γ_g={self.gamma_g:.6f} GHz/Oe)"
        )
    
    def __call__(self, field: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Позволяет использовать как функцию"""
        return self.calculate(field)
