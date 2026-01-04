# 🏗️ Архитектура проекта

## 📁 Структура проекта

```
test_project/
│
├── 📄 main.py                    # Главная точка входа (ExperimentPipeline)
├── 📄 cli.py                     # Интерфейс командной строки
├── 📄 examples.py                # Примеры использования
├── 📄 test_imports.py            # Тесты импортов и базовой функциональности
├── 📄 requirements.txt           # Зависимости проекта
├── 📄 README.md                  # Основная документация
├── 📄 USAGE_GUIDE.md            # Руководство пользователя
└── 📄 ARCHITECTURE.md           # Этот файл
│
├── 📁 core/                      # ⚙️ ЯДРО ОБРАБОТКИ
│   ├── __init__.py
│   ├── exceptions.py             # Кастомные исключения
│   ├── decorators.py             # Декоратор @cacheable
│   ├── processing_stage.py       # Базовый класс для этапов с confirm/reject
│   ├── data_processor.py         # Предобработка данных
│   ├── resonator_analyzer.py     # Анализ параметров резонатора
│   ├── peak_detector.py          # Поиск и отслеживание пиков
│   └── magnon_calibrator.py      # Калибровка магнонов
│
├── 📁 analysis/                  # 🔬 АНАЛИЗ ДАННЫХ
│   ├── __init__.py
│   ├── peak_fitting.py           # Фиттинг пиков моделью Фано
│   ├── mode_extractor.py         # Извлечение собственных мод
│   └── coupling_extractor.py     # Расчет параметров связи
│
├── 📁 io/                        # 💾 ВВОД/ВЫВОД
│   ├── __init__.py
│   ├── state_manager.py          # Управление состоянием (кэш)
│   ├── data_loader.py            # Загрузка S-параметров
│   └── result_saver.py           # Сохранение результатов
│
├── 📁 config/                    # ⚙️ КОНФИГУРАЦИЯ
│   ├── __init__.py
│   └── settings.py               # Настройки (AppConfig, PhysicsConfig, etc.)
│
├── 📁 models/                    # 🧮 ФИЗИЧЕСКИЕ МОДЕЛИ
│   └── __init__.py               # (Расширение для будущих ООП моделей)
│
└── 📁 visualization/             # 📊 ВИЗУАЛИЗАЦИЯ
    └── __init__.py               # (Расширение для графиков)
```

---

## 🎯 Ключевые компоненты

### 1. **ExperimentPipeline** (main.py)
**Назначение**: Оркестратор всех этапов анализа

**Методы**:
- `run()` - запуск полного пайплайна
- Управляет последовательностью: загрузка → обработка → анализ → сохранение

**Зависимости**:
- `AppConfig` - конфигурация
- `StateManager` - управление кэшем
- Все этапы обработки (core)
- Все анализаторы (analysis)
- `ResultSaver` - сохранение

**Пример**:
```python
pipeline = ExperimentPipeline(config)
results = pipeline.run(load_cached=False, interactive=True)
```

---

### 2. **ProcessingStage** (core/processing_stage.py)
**Назначение**: Базовый класс для всех этапов с подтверждением

**Паттерн**: Template Method
- `execute()` - абстрактный метод (реализуется в наследниках)
- `visualize_for_confirmation()` - абстрактный метод
- `run_with_confirmation()` - цикл confirm/reject (реализован)

**Наследники**:
- `DataProcessor` - предобработка
- `ResonatorAnalyzer` - анализ резонатора
- `PeakDetector` - поиск пиков
- `MagnonCalibrator` - калибровка магнонов

**Схема работы**:
```
┌─────────────────────────────────────────┐
│  run_with_confirmation()                │
│                                         │
│  while True:                            │
│    result = execute()          ←─────┐ │
│    viz = visualize(result)           │ │
│    show_to_user(viz)                 │ │
│    if user_confirms:                 │ │
│      save_to_cache(result)           │ │
│      return result                   │ │
│    else:                              │ │
│      repeat ─────────────────────────┘ │
└─────────────────────────────────────────┘
```

---

### 3. **StateManager** (io/state_manager.py)
**Назначение**: Централизованное управление кэшем

**Функции**:
- `save(key, value)` - сохранить с меткой времени
- `load(key, default)` - загрузить
- `clear(key)` - очистить
- `list_keys()` - список кэшированных ключей
- `get_timestamp(key)` - время сохранения

**Структура кэша**:
```python
{
  'preprocessing': {
    'value': {...},
    'timestamp': '2025-12-24T15:30:00'
  },
  'resonator_analysis': {
    'value': {...},
    'timestamp': '2025-12-24T15:35:00'
  },
  ...
}
```

**Преимущества**:
- ✅ Единая точка доступа к кэшу
- ✅ Метки времени для отладки
- ✅ Легко очищать конкретные этапы
- ✅ Изолирует pickle от бизнес-логики

---

### 4. **AppConfig** (config/settings.py)
**Назначение**: Централизованная конфигурация

**Структура**:
```python
@dataclass
class AppConfig:
    physics: PhysicsConfig          # Физические параметры
    data: DataConfig                # Настройки данных
    visualization: VisualizationConfig  # Визуализация
    results_dir: Path               # Директория результатов
    buffer_file: Path               # Файл кэша
```

**Использование**:
```python
config = AppConfig.default()
config.physics.peak_type = 'minimum'
config.data.filename = 'new_file.txt'
```

---

### 5. **Декоратор @cacheable** (core/decorators.py)
**Назначение**: Автоматическое кэширование результатов

**Принцип работы**:
```python
@cacheable('my_stage')
def my_processing_function(self, data, load_cached=False):
    # Декоратор автоматически:
    # 1. Загружает из кэша если load_cached=True
    # 2. Выполняет функцию если нет в кэше
    # 3. Сохраняет результат в кэш
    return result
```

**Преимущества**:
- ✅ DRY - код кэширования в одном месте
- ✅ Прозрачность - функция не знает о кэше
- ✅ Гибкость - легко включить/выключить

---

## 🔄 Поток данных

```
┌─────────────────┐
│  Файл данных    │
│  (S-параметры)  │
└────────┬────────┘
         ↓
┌─────────────────────────────────────────┐
│  DataProcessor                          │
│  • Выбор диапазона (интерактивно)      │
│  • Фильтрация                           │
│  • Подтверждение результата             │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  MagnonCalibrator                       │
│  • Выбор точек калибровки               │
│  • Расчет гиромагнитного сдвига         │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  ResonatorAnalyzer                      │
│  • Выбор области фиттинга               │
│  • Фиттинг резонатора                   │
│  • Подтверждение fit'а                  │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  PeakDetector                           │
│  • Выбор пиков (интерактивно)          │
│  • Отслеживание по полям                │
│  • Подтверждение найденных пиков        │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  PeakFitter                             │
│  • Фиттинг моделью Фано                 │
│  • Визуализация прогресса               │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  ModeExtractor                          │
│  • Построение комплексных мод           │
│  • Медианная фильтрация                 │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  CouplingExtractor                      │
│  • Расчет параметров связи (J, Γ)       │
│  • Расчет потерь (α, γ)                 │
│  • Усреднение параметров                │
└────────┬────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  ResultSaver                            │
│  • Сохранение в текстовые файлы         │
│  • Создание графиков (PNG, 300 DPI)     │
│  • Директория с timestamp'ом            │
└─────────────────────────────────────────┘
```

---

## 🎨 Паттерны проектирования

### 1. **Template Method** (ProcessingStage)
Определяет скелет алгоритма с подтверждением, детали реализуют наследники.

### 2. **Strategy** (возможность расширения)
Можно добавить разные стратегии выбора параметров (интерактивная, автоматическая, из файла).

### 3. **Facade** (ExperimentPipeline)
Упрощенный интерфейс к сложной системе обработки.

### 4. **Decorator** (@cacheable)
Добавляет функциональность кэширования без изменения кода функций.

### 5. **Singleton** (StateManager)
По сути ведет себя как singleton для кэша (один файл на приложение).

---

## 🧩 Принципы SOLID

### ✅ Single Responsibility
Каждый класс отвечает за одну вещь:
- `DataProcessor` - только предобработка
- `StateManager` - только кэш
- `ResultSaver` - только сохранение

### ✅ Open/Closed
Легко расширять без изменения существующего кода:
```python
class MyNewStage(ProcessingStage):  # Наследуем
    def execute(self, data):        # Переопределяем
        ...
```

### ✅ Liskov Substitution
Все наследники `ProcessingStage` взаимозаменяемы:
```python
stage = DataProcessor()  # или ResonatorAnalyzer(), или PeakDetector()
result = stage.run_with_confirmation(data)  # Работает одинаково
```

### ✅ Interface Segregation
Интерфейсы минимальны и специфичны (abstract методы в ProcessingStage).

### ✅ Dependency Inversion
Зависимости инвертированы через абстракции:
```python
pipeline = ExperimentPipeline(config)  # Зависит от абстракции AppConfig
```

---

## 🔧 Расширяемость

### Добавление нового этапа обработки

1. **Создать класс-наследник**:
```python
# core/my_new_stage.py
from core.processing_stage import ProcessingStage

class MyNewStage(ProcessingStage):
    def __init__(self, state_manager=None):
        super().__init__("my_new_stage", state_manager)
    
    def execute(self, data, **kwargs):
        # Ваша обработка
        result = process(data)
        return result
    
    def visualize_for_confirmation(self, result):
        # Подготовка для визуализации
        return visualization_data
```

2. **Добавить в пайплайн**:
```python
# main.py
self.my_new_stage = MyNewStage(self.state)

# В методе run()
new_result = self.my_new_stage.run_with_confirmation(data, load_cached)
```

### Добавление нового анализатора

```python
# analysis/my_analyzer.py
class MyAnalyzer:
    def analyze(self, data):
        # Ваш анализ
        return results
```

### Добавление новой конфигурации

```python
# config/settings.py
@dataclass
class MyConfig:
    parameter1: float = 1.0
    parameter2: str = "value"

@dataclass
class AppConfig:
    ...
    my_config: MyConfig = field(default_factory=MyConfig)
```

---

## 📊 Производительность

### Узкие места (если есть)
1. **Интерактивный выбор** - требует участия пользователя
2. **Фиттинг пиков** - может быть медленным для большого количества полей
3. **Визуализация** - построение графиков matplotlib

### Оптимизации
- ✅ Кэширование промежуточных результатов
- ✅ NumPy векторизация сохранена
- ✅ Медианная фильтрация (scipy.signal.medfilt)
- ✅ Пакетный режим без интерактива

### Сравнение с оригиналом
- **Скорость вычислений**: ≈ одинакова (те же NumPy операции)
- **Скорость разработки**: ↑↑↑ (модульность, переиспользование)
- **Читаемость кода**: ↑↑↑ (структура, документация)
- **Расширяемость**: ↑↑↑ (SOLID, паттерны)

---

## 🧪 Тестирование

### Текущие тесты (test_imports.py)
- ✅ Проверка импортов всех модулей
- ✅ Создание конфигурации
- ✅ Работа StateManager
- ✅ Создание пайплайна
- ✅ Доступность оригинальных модулей

### Планируемые тесты (для расширения)
```python
# tests/test_data_processor.py
def test_filter_data():
    processor = DataProcessor()
    filtered = processor.filter_data(data, x_range=(1000, 2000))
    assert len(filtered['x']) < len(data['x'])

# tests/test_resonator_analyzer.py
def test_resonator_fitting():
    analyzer = ResonatorAnalyzer()
    params = analyzer.fit_cavity(data)
    assert params['kappa'] > 0
    assert params['beta'] > 0
```

---

## 📚 Документация

### Документированные компоненты
- ✅ Все модули имеют module docstrings
- ✅ Все классы имеют class docstrings
- ✅ Все публичные методы имеют docstrings
- ✅ Docstrings в формате NumPy/Google

### Примеры документации
```python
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
        
    Examples
    --------
    >>> extractor = CouplingExtractor()
    >>> params = extractor.extract_coupling_params(resonator, modes)
    """
```

---

## 🔐 Безопасность и стабильность

### Обработка ошибок
- ✅ Кастомные исключения (BufferException, DataValidationError, etc.)
- ✅ Логирование всех ошибок
- ✅ Graceful degradation (продолжение при ошибке фиттинга отдельного пика)

### Валидация
- ✅ Проверка физических ограничений (положительность параметров)
- ✅ Проверка существования файлов
- ✅ Проверка корректности конфигурации

### Логирование
```python
import logging
logger = logging.getLogger(__name__)

logger.info("✓ Этап завершен")
logger.warning("⚠ Кэш пуст")
logger.error("❌ Ошибка фиттинга")
```

---

## 🚀 Будущие улучшения

### Планируемые возможности
1. **Полная типизация** - добавить type hints везде + mypy
2. **Unit-тесты** - покрытие > 80%
3. **ООП модели** - перевести models.py в классы
4. **GUI** - графический интерфейс (Qt/Tkinter)
5. **Parallel processing** - распараллелить фиттинг пиков
6. **Config YAML** - загрузка конфигурации из YAML
7. **Jupyter integration** - поддержка Jupyter Notebook
8. **REST API** - для удаленного запуска
9. **Docker** - контейнеризация
10. **CI/CD** - автоматическое тестирование

### Возможные расширения
- Многомодовая система (> 2 пиков)
- Другие модели фиттинга (не только Фано)
- Экспорт в разные форматы (JSON, HDF5, etc.)
- Интерактивные графики (plotly)
- Машинное обучение для автоматического поиска пиков

---

## 📝 Лицензия и авторство

Это рефакторинг оригинального проекта с сохранением всей функциональности.
Оригинальные файлы остаются в родительской директории без изменений.

Архитектура и новая реализация: 2025
Оригинальная логика и алгоритмы: из исходного проекта
