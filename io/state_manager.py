"""
Централизованное управление состоянием приложения
"""

from typing import Any, Optional, Dict
from pathlib import Path
import pickle
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class StateManager:
    """Менеджер состояния приложения с кэшированием в pickle"""
    
    def __init__(self, buffer_path: Path = None):
        if buffer_path is None:
            buffer_path = Path("buffer_data.pkl")
        self.buffer_path = Path(buffer_path)
        self._state: Dict[str, Any] = {}
        self._load_state()
    
    def _load_state(self):
        """Загрузка состояния из файла"""
        if self.buffer_path.exists():
            try:
                with open(self.buffer_path, 'rb') as f:
                    self._state = pickle.load(f)
                logger.info(f"Состояние загружено из {self.buffer_path}")
            except Exception as e:
                logger.warning(f"Не удалось загрузить состояние: {e}")
                self._state = {}
        else:
            logger.info("Файл состояния не найден, создан новый")
            self._state = {}
    
    def save(self, key: str, value: Any):
        """Сохранить значение с меткой времени"""
        self._state[key] = {
            'value': value,
            'timestamp': datetime.now().isoformat()
        }
        self._persist()
        logger.info(f"Сохранено в кэш: {key}")
    
    def load(self, key: str, default: Any = None) -> Optional[Any]:
        """Загрузить значение"""
        item = self._state.get(key)
        if item:
            logger.info(f"Загружено из кэша: {key}")
            return item['value']
        return default
    
    def _persist(self):
        """Сохранить состояние на диск"""
        try:
            with open(self.buffer_path, 'wb') as f:
                pickle.dump(self._state, f)
        except Exception as e:
            logger.error(f"Ошибка сохранения состояния: {e}")
    
    def clear(self, key: Optional[str] = None):
        """Очистить состояние"""
        if key:
            self._state.pop(key, None)
            logger.info(f"Очищен ключ: {key}")
        else:
            self._state.clear()
            logger.info("Весь кэш очищен")
        self._persist()
    
    def list_keys(self) -> list:
        """Список всех ключей"""
        return list(self._state.keys())
    
    def get_timestamp(self, key: str) -> Optional[str]:
        """Получить время сохранения"""
        item = self._state.get(key)
        return item['timestamp'] if item else None
