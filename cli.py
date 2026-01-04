"""
Command Line Interface для управления анализом
"""

import sys
from pathlib import Path
import click

# Добавляем текущую директорию в путь
sys.path.insert(0, str(Path(__file__).parent))

from config import AppConfig
from io import StateManager
from main import ExperimentPipeline


@click.group()
def cli():
    """
    🔬 Инструмент анализа магнон-фотонного взаимодействия
    
    Обрабатывает S-параметры и извлекает физические параметры системы
    """
    pass


@cli.command()
@click.argument('data_file', type=click.Path(exists=True), required=False)
@click.option('--cached/--no-cached', default=False, 
              help='Использовать кэшированные параметры')
@click.option('--interactive/--batch', default=True, 
              help='Интерактивный или пакетный режим')
@click.option('--output', type=click.Path(), 
              help='Директория для результатов')
def analyze(data_file, cached, interactive, output):
    """
    Запуск полного анализа данных
    
    Пример:
        python cli.py analyze ../data/experiment.txt --cached
    """
    click.echo("🔬 " + click.style("Анализ магнон-фотонного взаимодействия", 
                                    fg='blue', bold=True))
    click.echo("")
    
    # Создание конфигурации
    config = AppConfig.default()
    
    if data_file:
        config.data.filename = Path(data_file).name
        config.data.data_dir = Path(data_file).parent
        click.echo(f"📊 Файл данных: {data_file}")
    else:
        data_file = config.data.filepath
        click.echo(f"📊 Файл данных (по умолчанию): {data_file}")
    
    if output:
        config.results_dir = Path(output)
        click.echo(f"📁 Директория результатов: {output}")
    
    click.echo(f"💾 Кэш: {'используется' if cached else 'обновляется'}")
    click.echo(f"🎮 Режим: {'интерактивный' if interactive else 'пакетный'}")
    click.echo("")
    
    # Запуск анализа
    pipeline = ExperimentPipeline(config)
    
    try:
        with click.progressbar(length=8, label='Обработка') as bar:
            # Запускаем пайплайн (прогресс-бар обновляется вручную в коде)
            results = pipeline.run(
                data_path=Path(data_file),
                load_cached=cached,
                interactive=interactive
            )
            bar.update(8)
        
        click.echo("")
        click.echo(click.style("✅ Анализ успешно завершен!", fg='green', bold=True))
        click.echo(f"📁 Результаты сохранены в: {results['results_path']}")
        
        # Вывод основных параметров
        gp = results['general_params']
        click.echo("\n" + "="*60)
        click.echo(click.style("ОСНОВНЫЕ ПАРАМЕТРЫ:", fg='cyan', bold=True))
        click.echo("="*60)
        click.echo(f"  Резонатор: ω_c = {gp['cavity_freq']:.4f} ГГц")
        click.echo(f"  Связь:     J   = {gp['J_mean']:.4f} ± {gp['J_err']:.4f} ГГц")
        click.echo(f"             Γ   = {gp['Gamma_mean']:.4f} ± {gp['Gamma_err']:.4f} ГГц")
        click.echo(f"  Магноны:   ω_m = {gp['magnon_freq_mean']:.4f} ± {gp['magnon_freq_err']:.4f} ГГц")
        click.echo("="*60)
        
    except KeyboardInterrupt:
        click.echo("\n⚠ Анализ прерван пользователем", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Ошибка: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('keys', nargs=-1)
def clear_cache(keys):
    """
    Очистить кэш параметров
    
    Примеры:
        python cli.py clear-cache                    # Очистить весь кэш
        python cli.py clear-cache resonator_analysis # Очистить один ключ
    """
    state = StateManager()
    
    if keys:
        for key in keys:
            state.clear(key)
            click.echo(f"✓ Очищен: {click.style(key, fg='yellow')}")
    else:
        if click.confirm('Очистить весь кэш?'):
            state.clear()
            click.echo(click.style("✓ Весь кэш очищен", fg='green'))
        else:
            click.echo("Отменено")


@cli.command()
def list_cache():
    """
    Показать содержимое кэша
    
    Пример:
        python cli.py list-cache
    """
    state = StateManager()
    keys = state.list_keys()
    
    if keys:
        click.echo(click.style("📦 Кэшированные параметры:", fg='cyan', bold=True))
        click.echo("")
        for key in keys:
            timestamp = state.get_timestamp(key)
            click.echo(f"  • {click.style(key, fg='yellow')}")
            click.echo(f"    Сохранено: {timestamp}")
    else:
        click.echo(click.style("Кэш пуст", fg='yellow'))


@cli.command()
def config():
    """
    Показать текущую конфигурацию
    
    Пример:
        python cli.py config
    """
    cfg = AppConfig.default()
    
    click.echo(click.style("⚙ КОНФИГУРАЦИЯ", fg='cyan', bold=True))
    click.echo("="*60)
    
    click.echo(click.style("\n📊 Данные:", fg='blue', bold=True))
    click.echo(f"  Файл:    {cfg.data.filepath}")
    click.echo(f"  Формат:  {cfg.data.complex_format}")
    
    click.echo(click.style("\n🔬 Физика:", fg='blue', bold=True))
    click.echo(f"  γ_g:        {cfg.physics.gyromagnetic_ratio} ГГц/Э")
    click.echo(f"  Peak type:  {cfg.physics.peak_type}")
    click.echo(f"  Fit mode:   {cfg.physics.fit_mode}")
    
    click.echo(click.style("\n📈 Визуализация:", fg='blue', bold=True))
    click.echo(f"  Сохранять:  {cfg.visualization.save_plots}")
    click.echo(f"  Формат:     {cfg.visualization.plot_format}")
    click.echo(f"  DPI:        {cfg.visualization.plot_dpi}")
    
    click.echo("="*60)


@cli.command()
@click.argument('stage', 
                type=click.Choice(['preprocessing', 'resonator_analysis', 
                                  'peak_detection', 'magnon_calibration'],
                                 case_sensitive=False))
def rerun(stage):
    """
    Повторить конкретный этап анализа
    
    Пример:
        python cli.py rerun resonator_analysis
    """
    click.echo(f"🔄 Повторный запуск этапа: {click.style(stage, fg='yellow')}")
    
    state = StateManager()
    state.clear(stage)
    
    click.echo(f"✓ Кэш этапа очищен")
    click.echo("Запустите analyze для повторной обработки")


if __name__ == '__main__':
    cli()
