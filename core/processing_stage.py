"""
Базовый класс для этапа обработки с контролем результата
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import logging

from utils import click_funcs, interactive
from io.state_manager import StateManager

logger = logging.getLogger(__name__)


class ProcessingStage(ABC):
    """
    Базовый класс для этапа обработки с подтверждением пользователем
    
    Реализует паттерн: выполнение → визуализация → подтверждение/отклонение
    """
    
    def __init__(self, stage_name: str, state_manager: StateManager = None):
        self.stage_name = stage_name
        self.state = state_manager or StateManager()
    
    @abstractmethod
    def execute(self, data: Dict, **kwargs) -> Any:
        """
        Выполнить этап обработки
        
        Должен быть реализован в дочерних классах
        """
        pass
    
    @abstractmethod
    def visualize_for_confirmation(self, result: Any) -> Dict:
        """
        Подготовить данные для визуализации результата
        
        Должен быть реализован в дочерних классах
        """
        pass
    
    def run_with_confirmation(self, data: Dict, load_cached: bool = False, **kwargs) -> Any:
        """
        Запустить этап с контролем пользователя
        
        Логика:
        1. Если load_cached=True и есть в кэше → возврат из кэша
        2. Иначе цикл:
           - Выполнить обработку
           - Показать результат пользователю
           - Если подтвердил → сохранить и вернуть
           - Если отклонил → повторить
        
        Parameters
        ----------
        data : Dict
            Входные данные
        load_cached : bool
            Загрузить из кэша если возможно
        **kwargs
            Дополнительные параметры для execute
            
        Returns
        -------
        Any
            Результат обработки
        """
        # Попытка загрузить из кэша
        if load_cached:
            cached = self.state.load(self.stage_name)
            if cached:
                logger.info(f"✓ [{self.stage_name}] Загружено из кэша")
                return cached
            else:
                logger.warning(f"⚠ [{self.stage_name}] Кэш пуст, выполняется обработка")
        
        # Цикл с подтверждением
        while True:
            logger.info(f"⚙ [{self.stage_name}] Выполнение...")
            
            # Выполняем обработку
            result = self.execute(data, **kwargs)
            
            # Визуализируем для контроля
            viz_data = self.visualize_for_confirmation(result)
            
            # Показываем пользователю с кнопками
            buttons = [
                ["✓ Confirm (double click)", ["confirm", click_funcs.true_func]],
                ["↻ Re-process (double click)", ["reject", click_funcs.false_func]]
            ]
            
            selector = interactive.plot_interactive_contour_map(
                data=viz_data,
                buttons=buttons,
                title=f'{self.stage_name} - Confirm Result',
                clear_buttons=False
            )
            
            user_choice = selector.get_params()
            
            if user_choice.get("confirm") is True:
                # Пользователь подтвердил - сохраняем
                self.state.save(self.stage_name, result)
                logger.info(f"✓ [{self.stage_name}] Result confirmed and saved")
                return result
            else:
                # Пользователь отклонил - повторяем
                logger.info(f"↻ [{self.stage_name}] Re-processing...")
                continue
    
    def run_without_confirmation(self, data: Dict, load_cached: bool = False, **kwargs) -> Any:
        """
        Запустить этап БЕЗ подтверждения (для автоматического режима)
        
        Parameters
        ----------
        data : Dict
            Входные данные
        load_cached : bool
            Загрузить из кэша если возможно
            
        Returns
        -------
        Any
            Результат обработки
        """
        if load_cached:
            cached = self.state.load(self.stage_name)
            if cached:
                logger.info(f"✓ [{self.stage_name}] Loaded from cache")
                return cached
        
        logger.info(f"⚙ [{self.stage_name}] Executing...")
        result = self.execute(data, **kwargs)
        self.state.save(self.stage_name, result)
        logger.info(f"✓ [{self.stage_name}] Completed and saved")
        return result
