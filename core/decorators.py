"""
Декораторы для проекта
"""

from functools import wraps
from typing import Callable
import logging

logger = logging.getLogger(__name__)


def cacheable(cache_key: str):
    """
    Декоратор для кэширования результатов функций
    
    Parameters
    ----------
    cache_key : str
        Ключ для сохранения в кэше
    
    Examples
    --------
    >>> @cacheable('resonator_params')
    ... def analyze_resonator(self, data, load_cached=False):
    ...     return heavy_computation(data)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, data, load_cached=False, **kwargs):
            from io.state_manager import StateManager
            state = StateManager()
            
            if load_cached:
                cached = state.load(cache_key)
                if cached:
                    logger.info(f"✓ Используется кэшированный результат: {cache_key}")
                    return cached
                else:
                    logger.warning(f"⚠ Кэш пуст для {cache_key}, выполняется обработка")
            
            # Выполнение основной функции
            result = func(self, data, load_cached=False, **kwargs)
            
            # Автоматическое сохранение
            if not load_cached:
                state.save(cache_key, result)
                logger.info(f"✓ Сохранено в кэш: {cache_key}")
            
            return result
        
        return wrapper
    return decorator
