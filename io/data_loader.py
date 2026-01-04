"""
Загрузка и обработка данных
"""

import os
import numpy as np
import logging
from typing import Dict, Tuple, Optional
from pathlib import Path

from models import convert_dB_to_linear, convert_linear_to_dB

logger = logging.getLogger(__name__)


def load_s_parameter_data(filepath: Path, config=None) -> Dict:
    """
    Загрузить данные S-параметра из файла
    
    Parameters
    ----------
    filepath : Path
        Путь к файлу данных
    config : DataConfig, optional
        Конфигурация загрузки
        
    Returns
    -------
    Dict
        Словарь с данными: 'x' (поля), 'y' (частоты), 'z' (S-параметры)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Файл не найден: {filepath}")
    
    # Определение типа S-параметра из имени файла
    filename = os.path.basename(str(filepath)).lower()
    s_type = 'S12' if 's12' in filename else 'S21'
    
    logger.info(f"Загрузка данных из {filepath}")
    
    # Загрузка данных
    raw_data = np.loadtxt(filepath, delimiter='\t')
    
    # Извлечение частот (первая строка, начиная со 2-го элемента)
    freq = raw_data[0, 1:]
    
    # Извлечение полей (первый столбец, начиная со 2-го элемента)
    field = raw_data[1:, 0]
    
    # Извлечение S-параметров
    s_param_raw = raw_data[1:, 1:]
    
    # Преобразование из dB в линейную шкалу
    s_param_magnitude = convert_dB_to_linear(s_param_raw)
    
    # Создание комплексного массива (фаза = 0)
    s_param = s_param_magnitude * np.exp(1j * 0)
    
    data = {
        'y': freq,
        'x': field,
        'z': s_param,
        's_type': s_type,
        'filepath': str(filepath),
        'plot_type': 'contour',
        'x_label': 'Magnetic Field (Oe)',
        'y_label': 'Frequency (GHz)',
        'z_label': f'|{s_type}|'
    }
    
    logger.info(f"Загружено {len(field)} полей × {len(freq)} частот")
    return data


def filter_data_by_range(data: Dict, 
                         x_range: Optional[Tuple] = None, 
                         y_range: Optional[Tuple] = None) -> Dict:
    """
    Отфильтровать данные по диапазонам
    
    Parameters
    ----------
    data : Dict
        Исходные данные
    x_range : Tuple, optional
        Диапазон по X (поле)
    y_range : Tuple, optional
        Диапазон по Y (частота)
        
    Returns
    -------
    Dict
        Отфильтрованные данные
    """
    filtered_data = {}
    
    ranges = {'y': y_range, 'x': x_range}
    masks = {}
    
    for key, value in ranges.items():
        if value is None:
            value = [None, None]
        else:
            value = list(value)
        
        value = [
            np.min(data[key]) if value[0] is None else value[0],
            np.max(data[key]) if value[1] is None else value[1]
        ]
        ranges[key] = value
        
        if key in data:
            masks[key] = np.all([data[key] >= value[0], data[key] <= value[1]], axis=0)
    
    # Фильтрация данных
    filtered_data['y'] = data['y'][masks['y']] if 'y' in masks else data['y']
    filtered_data['x'] = data['x'][masks['x']] if 'x' in masks else data['x']
    filtered_data['z'] = data['z'][np.ix_(masks['x'], masks['y'])] if 'x' in masks and 'y' in masks else data['z']
    
    # Копирование остальных ключей
    for key in data:
        if key not in ['x', 'y', 'z']:
            filtered_data[key] = data[key]
    
    logger.info(f"Отфильтровано: {len(filtered_data['x'])} полей × {len(filtered_data['y'])} частот")
    return filtered_data
