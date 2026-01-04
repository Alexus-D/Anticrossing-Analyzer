# Пошаговая инструкция запуска

## 1️⃣ Быстрый старт

### Простой запуск (интерактивный режим)
```bash
cd test_project
python main.py
```

Это запустит полный анализ с интерактивным выбором параметров и подтверждением результатов.

### С кэшированием (повторный запуск)
```bash
python main.py --cached
```

Загрузит все параметры из кэша без интерактивного выбора.

### Пакетный режим (автоматический)
```bash
python main.py --batch
```

Запустит без интерактивного подтверждения (использует первый результат).

---

## 2️⃣ Использование CLI

### Анализ данных
```bash
# Базовый анализ
python cli.py analyze

# Свой файл данных
python cli.py analyze ../data/mydata.txt

# С кэшем
python cli.py analyze --cached

# Пакетный режим
python cli.py analyze --batch

# Указать директорию для результатов
python cli.py analyze --output ../my_results
```

### Управление кэшем
```bash
# Просмотр кэша
python cli.py list-cache

# Очистка всего кэша
python cli.py clear-cache

# Очистка конкретного этапа
python cli.py clear-cache resonator_analysis
python cli.py clear-cache preprocessing peak_detection
```

### Просмотр конфигурации
```bash
python cli.py config
```

### Повторный запуск этапа
```bash
# Очистить кэш этапа и напомнить о перезапуске
python cli.py rerun resonator_analysis
```

---

## 3️⃣ Примеры использования

### Простой пример
```bash
python examples.py simple
```

### С кэшем
```bash
python examples.py cache
```

### Пакетный режим
```bash
python examples.py batch
```

### Проверка кэша
```bash
python examples.py check
```

### Очистка кэша
```bash
python examples.py clear
```

---

## 4️⃣ Тестирование

### Проверка всех модулей
```bash
python test_imports.py
```

Это проверит:
- ✓ Все импорты работают
- ✓ Конфигурация загружается
- ✓ StateManager функционирует
- ✓ Пайплайн создается
- ✓ Оригинальные модули доступны

---

## 5️⃣ Использование из Python

### Базовый сценарий
```python
from main import ExperimentPipeline
from config import AppConfig

# Создание конфигурации
config = AppConfig.default()

# Создание пайплайна
pipeline = ExperimentPipeline(config)

# Запуск анализа
results = pipeline.run(load_cached=False, interactive=True)

# Результаты
print(results['general_params'])
print(results['results_path'])
```

### Кастомная конфигурация
```python
from config import AppConfig, PhysicsConfig, DataConfig
from pathlib import Path

config = AppConfig(
    physics=PhysicsConfig(
        peak_type='minimum',
        gyromagnetic_ratio=2.9e-3
    ),
    data=DataConfig(
        data_dir=Path('../data'),
        filename='my_experiment.txt'
    )
)

pipeline = ExperimentPipeline(config)
results = pipeline.run()
```

### Работа с кэшем
```python
from io import StateManager

state = StateManager()

# Просмотр кэша
print(state.list_keys())

# Загрузка из кэша
resonator_params = state.load('resonator_analysis')

# Сохранение в кэш
state.save('my_data', {'value': 42})

# Очистка
state.clear('my_data')  # Один ключ
state.clear()           # Весь кэш
```

### Запуск отдельных этапов
```python
from core import DataProcessor, ResonatorAnalyzer
from io import StateManager, load_s_parameter_data

# Загрузка данных
data = load_s_parameter_data('../data/experiment.txt')

# Создание StateManager
state = StateManager()

# Предобработка
processor = DataProcessor(state)
preprocessed, params = processor.run_with_confirmation(data, load_cached=False)

# Анализ резонатора
analyzer = ResonatorAnalyzer(state)
resonator_data, resonator_params = analyzer.run_with_confirmation(
    preprocessed, load_cached=False
)
```

---

## 6️⃣ Типичные рабочие процессы

### Первый запуск (новые данные)
```bash
# 1. Проверить модули
python test_imports.py

# 2. Запустить анализ
python cli.py analyze ../data/new_experiment.txt

# 3. Результаты сохранятся в ../results/YYYY-MM-DD_HH-MM-SS/
```

### Повторный анализ (корректировка параметров)
```bash
# 1. Очистить нужный этап
python cli.py clear-cache resonator_analysis

# 2. Запустить заново (остальное из кэша)
python cli.py analyze --cached
```

### Серийная обработка
```bash
# Обработать несколько файлов
for file in ../data/*.txt; do
    python cli.py analyze "$file" --batch
done
```

### Автоматизация
```python
# script.py
import glob
from pathlib import Path
from main import ExperimentPipeline
from config import AppConfig

config = AppConfig.default()

for data_file in glob.glob('../data/*.txt'):
    print(f"Processing: {data_file}")
    
    config.data.filename = Path(data_file).name
    config.data.data_dir = Path(data_file).parent
    
    pipeline = ExperimentPipeline(config)
    results = pipeline.run(load_cached=False, interactive=False)
    
    print(f"Saved to: {results['results_path']}")
```

---

## 7️⃣ Отладка

### Включить подробное логирование
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Просмотр логов
```bash
# Логи сохраняются в buffer_analysis.log
tail -f buffer_analysis.log
```

### Проверка ошибок
```python
try:
    pipeline.run()
except Exception as e:
    print(f"Ошибка: {e}")
    import traceback
    traceback.print_exc()
```

---

## 8️⃣ Сравнение с оригиналом

### Оригинальный проект
```python
# В оригинальном main.py нужно было вручную запускать каждую функцию
data = data_io.load_s_parameter_data(config_data.FILEPATH)
data, preprocess_params = check_prosessing_results(data, preprocess_data, load_results=False)
_, resonator = check_prosessing_results(data, extract_resonator_params, load_results=False)
# ... и т.д.
```

### Новый проект
```python
# Один вызов делает всё
pipeline = ExperimentPipeline()
results = pipeline.run()
```

---

## 🎯 Преимущества новой версии

1. **Проще запускать**: один вызов вместо множества функций
2. **CLI**: управление из командной строки
3. **Модульность**: легко добавлять новые этапы
4. **Управление кэшем**: централизованное, с метками времени
5. **Конфигурация**: одно место для всех настроек
6. **Логирование**: все действия записываются
7. **Документация**: каждая функция задокументирована
8. **Примеры**: готовые скрипты для типичных задач
9. **Тесты**: проверка работоспособности

---

## 📞 Помощь

Если что-то не работает:

1. Запустите `python test_imports.py` - проверит все модули
2. Проверьте `buffer_analysis.log` - там детальная информация
3. Запустите с --batch для отладки без интерактива
4. Очистите кэш: `python cli.py clear-cache`
