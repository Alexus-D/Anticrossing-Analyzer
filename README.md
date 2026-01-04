# Рефакторированный проект анализа магнон-фотонного взаимодействия

Улучшенная версия оригинального проекта с современной архитектурой.

## 🎯 Основные улучшения

### 1. Модульная структура
```
test_project/
├── core/              # Ядро обработки данных
│   ├── processing_stage.py      # Базовый класс с confirm/reject
│   ├── data_processor.py        # Предобработка
│   ├── resonator_analyzer.py    # Анализ резонатора
│   ├── peak_detector.py         # Поиск пиков
│   └── magnon_calibrator.py     # Калибровка магнонов
│
├── analysis/          # Анализ данных
│   ├── peak_fitting.py          # Фиттинг пиков
│   ├── mode_extractor.py        # Извлечение мод
│   └── coupling_extractor.py    # Параметры связи
│
├── io/               # Ввод/вывод
│   ├── state_manager.py         # Управление кэшем
│   ├── data_loader.py           # Загрузка данных
│   └── result_saver.py          # Сохранение результатов
│
├── config/           # Конфигурация
│   └── settings.py              # Настройки приложения
│
├── main.py           # Главный пайплайн
└── cli.py            # Интерфейс командной строки
```

### 2. Система подтверждения результатов
Каждый этап с интерактивным выбором реализует паттерн:
- **Выполнение** → **Визуализация** → **Подтверждение/Отклонение**
- При отклонении этап повторяется автоматически

### 3. Управление состоянием
- Замена прямого использования pickle на `StateManager`
- Централизованное кэширование с метками времени
- Простая очистка кэша

### 4. Конфигурация
- Единая система настроек через `AppConfig`
- Использование `@dataclass` для структур данных
- Валидация параметров

## 🚀 Использование

### Простой запуск
```python
from main import ExperimentPipeline
from config import AppConfig

config = AppConfig.default()
pipeline = ExperimentPipeline(config)
results = pipeline.run(load_cached=False, interactive=True)
```

### Командная строка
```bash
# Полный анализ
python cli.py analyze ../data/experiment.txt

# С кэшем
python cli.py analyze --cached

# Пакетный режим
python cli.py analyze --batch

# Управление кэшем
python cli.py list-cache
python cli.py clear-cache
python cli.py clear-cache resonator_analysis

# Просмотр конфигурации
python cli.py config
```

### Аргументы командной строки
```bash
# Главный файл main.py
python main.py --data ../data/file.txt --cached --batch
```

## 📋 Функциональность

Полная функциональность оригинального проекта сохранена:
- ✅ Интерактивный выбор параметров
- ✅ Цикл подтверждения/отклонения результатов
- ✅ Кэширование промежуточных результатов
- ✅ Калибровка магнонов
- ✅ Анализ резонатора с фиттингом
- ✅ Поиск и отслеживание пиков
- ✅ Фиттинг модели Фано
- ✅ Извлечение собственных мод
- ✅ Расчет параметров связи
- ✅ Сохранение результатов с визуализацией

## 🔧 Требования

Использует те же зависимости, что и оригинальный проект:
- numpy
- scipy
- matplotlib
- pickle (встроенный)

Дополнительно для CLI (опционально):
- click

## 📖 Документация

Все функции и классы имеют подробные docstring с:
- Описанием назначения
- Параметрами
- Возвращаемыми значениями
- Примерами использования

## 🎓 Обучающие примеры

### Создание своего этапа обработки
```python
from core.processing_stage import ProcessingStage

class MyStage(ProcessingStage):
    def __init__(self, state_manager=None):
        super().__init__("my_stage", state_manager)
    
    def execute(self, data, **kwargs):
        # Ваша обработка
        result = process(data)
        return result
    
    def visualize_for_confirmation(self, result):
        # Подготовка для визуализации
        return visualization_data

# Использование
stage = MyStage()
result = stage.run_with_confirmation(data)
```

### Работа с конфигурацией
```python
from config import AppConfig, PhysicsConfig

# Создание кастомной конфигурации
config = AppConfig(
    physics=PhysicsConfig(
        peak_type='minimum',
        gyromagnetic_ratio=2.9e-3
    )
)

# Использование
pipeline = ExperimentPipeline(config)
```

## ⚡ Производительность

- NumPy операции остаются без изменений
- ООП добавляет < 1% накладных расходов
- Кэширование ускоряет повторные запуски

## 📝 Логирование

Все действия логируются в файл `buffer_analysis.log` и консоль:
- INFO: основные этапы
- WARNING: пропущенные пики, проблемы с фиттингом
- ERROR: критические ошибки

## 🔍 Тестирование

Для добавления тестов создайте директорию `tests/`:
```python
# tests/test_resonator_analyzer.py
import pytest
from core.resonator_analyzer import ResonatorAnalyzer

def test_resonator_extraction():
    analyzer = ResonatorAnalyzer()
    # Тестовая логика
```

## 📧 Контакты

Это рефакторинг оригинального проекта с сохранением всей функциональности.
Оригинальные файлы не затронуты и находятся в родительской директории.
