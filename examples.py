"""
Быстрый запуск анализа с примерами использования
"""

import sys
from pathlib import Path

# Добавляем текущую директорию
sys.path.insert(0, str(Path(__file__).parent))

from main import ExperimentPipeline
from config import AppConfig


def run_simple_example():
    """
    Простой пример запуска полного анализа
    
    Использует конфигурацию по умолчанию
    """
    print("=" * 70)
    print("ПРОСТОЙ ПРИМЕР ЗАПУСКА")
    print("=" * 70)
    print()
    
    # Создание конфигурации по умолчанию
    config = AppConfig.default()
    
    # Создание пайплайна
    pipeline = ExperimentPipeline(config)
    
    # Запуск с интерактивным подтверждением
    try:
        results = pipeline.run(
            load_cached=False,      # Не использовать кэш
            interactive=True        # Интерактивный режим
        )
        
        print("\n✅ Анализ завершен успешно!")
        print(f"📁 Результаты: {results['results_path']}")
        
        # Вывод основных параметров
        gp = results['general_params']
        print("\n" + "=" * 70)
        print("ОСНОВНЫЕ ПАРАМЕТРЫ:")
        print("=" * 70)
        print(f"Резонатор: ω_c = {gp['cavity_freq']:.4f} ГГц")
        print(f"Связь:     J   = {gp['J_mean']:.4f} ± {gp['J_err']:.4f} ГГц")
        print(f"           Γ   = {gp['Gamma_mean']:.4f} ± {gp['Gamma_err']:.4f} ГГц")
        print(f"Магноны:   ω_m = {gp['magnon_freq_mean']:.4f} ± {gp['magnon_freq_err']:.4f} ГГц")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


def run_with_cache_example():
    """
    Пример запуска с использованием кэшированных результатов
    
    Быстро воспроизводит результаты без повторного выбора параметров
    """
    print("=" * 70)
    print("ПРИМЕР С ИСПОЛЬЗОВАНИЕМ КЭША")
    print("=" * 70)
    print()
    
    config = AppConfig.default()
    pipeline = ExperimentPipeline(config)
    
    try:
        results = pipeline.run(
            load_cached=True,       # Использовать кэш
            interactive=False       # Без интерактивного подтверждения
        )
        
        print("\n✅ Анализ завершен (из кэша)!")
        
    except Exception as e:
        print(f"\n⚠ Кэш пуст или поврежден: {e}")
        print("Запустите сначала без --cached")


def run_batch_mode_example():
    """
    Пример пакетного режима (без интерактивного подтверждения)
    
    Полезно для автоматизации или серийной обработки
    """
    print("=" * 70)
    print("ПРИМЕР ПАКЕТНОГО РЕЖИМА")
    print("=" * 70)
    print()
    
    config = AppConfig.default()
    pipeline = ExperimentPipeline(config)
    
    try:
        results = pipeline.run(
            load_cached=False,      # Обновить все этапы
            interactive=False       # Без подтверждения
        )
        
        print("\n✅ Пакетный анализ завершен!")
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")


def check_cache_status():
    """Проверить состояние кэша"""
    from io import StateManager
    
    print("=" * 70)
    print("СОСТОЯНИЕ КЭША")
    print("=" * 70)
    print()
    
    state = StateManager()
    keys = state.list_keys()
    
    if keys:
        print(f"Кэшировано {len(keys)} этапов:")
        for key in keys:
            timestamp = state.get_timestamp(key)
            print(f"  ✓ {key}")
            print(f"    Сохранено: {timestamp}")
    else:
        print("Кэш пуст")


def clear_cache_example():
    """Очистить кэш"""
    from io import StateManager
    
    print("=" * 70)
    print("ОЧИСТКА КЭША")
    print("=" * 70)
    print()
    
    state = StateManager()
    
    # Можно очистить конкретный ключ
    # state.clear('resonator_analysis')
    
    # Или весь кэш
    state.clear()
    print("✓ Кэш очищен")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        
        if mode == 'simple':
            run_simple_example()
        elif mode == 'cache':
            run_with_cache_example()
        elif mode == 'batch':
            run_batch_mode_example()
        elif mode == 'check':
            check_cache_status()
        elif mode == 'clear':
            clear_cache_example()
        else:
            print(f"Неизвестный режим: {mode}")
            print("Доступные режимы: simple, cache, batch, check, clear")
    else:
        # По умолчанию - простой пример
        print("Запуск простого примера...")
        print("Другие режимы: python examples.py [simple|cache|batch|check|clear]")
        print()
        run_simple_example()
