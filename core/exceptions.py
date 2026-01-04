"""
Кастомные исключения проекта
"""


class BufferException(Exception):
    """Базовое исключение для проекта"""
    pass


class DataValidationError(BufferException):
    """Ошибка валидации данных"""
    pass


class FittingError(BufferException):
    """Ошибка фиттинга"""
    pass


class InteractiveSelectionError(BufferException):
    """Ошибка интерактивного выбора"""
    pass


class CacheError(BufferException):
    """Ошибка работы с кэшем"""
    pass


class ConfigurationError(BufferException):
    """Ошибка конфигурации"""
    pass
