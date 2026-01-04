"""
Модуль физических моделей (ООП обертки)

Содержит классы для работы с физическими моделями S-параметров
и расчетов параметров магнон-фотонных систем
"""

from .s_parameter_models import (
    AnticrossingModel,
    CavityModel,
    MagnonFrequencyCalculator
)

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

__all__ = [
    'AnticrossingModel',
    'CavityModel', 
    'MagnonFrequencyCalculator',
    'anticrossing_one_mode_model',
    'anticrossing_multimode_model',
    'cavity_only_model',
    'calculate_magnon_frequency_array',
    'calculate_dissipative_coupling',
    'convert_to_radians',
    'convert_dB_to_linear',
    'convert_linear_to_dB',
    'validate_physical_constraints',
]
