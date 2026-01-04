"""
Тест-проверка импортов и базовой функциональности
"""

import sys
from pathlib import Path

# Добавляем пути
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(current_dir))
sys.path.insert(0, str(parent_dir))

print("=" * 70)
print("ПРОВЕРКА МОДУЛЕЙ")
print("=" * 70)
print()


def test_imports():
    """Проверка всех импортов"""
    print("Проверка импортов...")
    
    try:
        # Конфигурация
        from config import AppConfig, PhysicsConfig, DataConfig
        print("  ✓ config")
        
        # IO модули
        from io import StateManager, load_s_parameter_data, ResultSaver
        print("  ✓ io")
        
        # Core модули
        from core import (ProcessingStage, DataProcessor, ResonatorAnalyzer, 
                         PeakDetector, MagnonCalibrator)
        print("  ✓ core")
        
        # Analysis модули
        from analysis import PeakFitter, ModeExtractor, CouplingExtractor
        print("  ✓ analysis")
        
        # Главный пайплайн
        from main import ExperimentPipeline
        print("  ✓ main")
        
        print("\n✅ Все модули импортированы успешно")
        return True
        
    except ImportError as e:
        print(f"\n❌ Ошибка импорта: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config():
    """Проверка конфигурации"""
    print("\nПроверка конфигурации...")
    
    try:
        from config import AppConfig
        
        config = AppConfig.default()
        
        print(f"  ✓ Physics config: {config.physics.peak_type}")
        print(f"  ✓ Data config: {config.data.filename}")
        print(f"  ✓ Visualization config: DPI={config.visualization.plot_dpi}")
        
        print("\n✅ Конфигурация работает")
        return True
        
    except Exception as e:
        print(f"\n❌ Ошибка конфигурации: {e}")
        return False


def test_state_manager():
    """Проверка StateManager"""
    print("\nПроверка StateManager...")
    
    try:
        from io import StateManager
        
        state = StateManager(Path("test_buffer.pkl"))
        
        # Тест сохранения
        state.save('test_key', {'value': 42})
        print("  ✓ Сохранение")
        
        # Тест загрузки
        loaded = state.load('test_key')
        assert loaded == {'value': 42}, "Значение не совпадает"
        print("  ✓ Загрузка")
        
        # Тест очистки
        state.clear('test_key')
        assert state.load('test_key') is None, "Ключ не удален"
        print("  ✓ Очистка")
        
        # Удаляем тестовый файл
        test_file = Path("test_buffer.pkl")
        if test_file.exists():
            test_file.unlink()
        
        print("\n✅ StateManager работает")
        return True
        
    except Exception as e:
        print(f"\n❌ Ошибка StateManager: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pipeline_creation():
    """Проверка создания пайплайна"""
    print("\nПроверка создания пайплайна...")
    
    try:
        from main import ExperimentPipeline
        from config import AppConfig
        
        config = AppConfig.default()
        pipeline = ExperimentPipeline(config)
        
        print("  ✓ Пайплайн создан")
        print(f"  ✓ Data processor: {pipeline.data_processor.stage_name}")
        print(f"  ✓ Resonator analyzer: {pipeline.resonator_analyzer.stage_name}")
        print(f"  ✓ Peak detector: {pipeline.peak_detector.stage_name}")
        
        print("\n✅ Пайплайн работает")
        return True
        
    except Exception as e:
        print(f"\n❌ Ошибка создания пайплайна: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_original_modules():
    """Проверка доступности оригинальных модулей"""
    print("\nПроверка оригинальных модулей...")
    
    try:
        import models
        print("  ✓ models")
        
        import useful_funcs
        print("  ✓ useful_funcs")
        
        import click_funcs
        print("  ✓ click_funcs")
        
        import interactive
        print("  ✓ interactive")
        
        import config_physics
        print("  ✓ config_physics")
        
        print("\n✅ Оригинальные модули доступны")
        return True
        
    except ImportError as e:
        print(f"\n❌ Ошибка импорта оригинальных модулей: {e}")
        return False


def run_all_tests():
    """Запустить все тесты"""
    print("=" * 70)
    print("ЗАПУСК ВСЕХ ТЕСТОВ")
    print("=" * 70)
    print()
    
    results = {
        'imports': test_imports(),
        'config': test_config(),
        'state_manager': test_state_manager(),
        'pipeline': test_pipeline_creation(),
        'original_modules': test_original_modules()
    }
    
    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ ТЕСТОВ")
    print("=" * 70)
    
    for name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{name:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 70)
    if all_passed:
        print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
    else:
        print("❌ НЕКОТОРЫЕ ТЕСТЫ НЕ ПРОЙДЕНЫ")
    print("=" * 70)
    
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
