"""
Главный файл - точка входа приложения

Оркестратор всех этапов обработки
"""

import sys
from pathlib import Path
import logging

# Добавляем родительскую директорию для импорта оригинальных модулей
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from config import AppConfig
from io import StateManager, load_s_parameter_data, ResultSaver
from core import DataProcessor, ResonatorAnalyzer, PeakDetector, MagnonCalibrator
from analysis import PeakFitter, ModeExtractor, CouplingExtractor

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('buffer_analysis.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class ExperimentPipeline:
    """
    Главный пайплайн обработки экспериментальных данных
    
    Выполняет все этапы:
    1. Предобработка (выбор диапазона)
    2. Калибровка магнонов
    3. Анализ резонатора
    4. Поиск пиков
    5. Фиттинг пиков
    6. Извлечение собственных мод
    7. Расчет параметров связи
    8. Сохранение результатов
    """
    
    def __init__(self, config: AppConfig = None):
        self.config = config or AppConfig.default()
        self.state = StateManager(self.config.buffer_file)
        
        # Инициализация этапов обработки
        self.data_processor = DataProcessor(self.state)
        self.magnon_calibrator = MagnonCalibrator(self.state)
        self.resonator_analyzer = ResonatorAnalyzer(self.state)
        self.peak_detector = PeakDetector(self.state)
        
        # Инициализация анализа
        self.peak_fitter = PeakFitter(self.config.physics)
        self.mode_extractor = ModeExtractor()
        self.coupling_extractor = CouplingExtractor(self.state)
        
        # Сохранение результатов
        self.result_saver = ResultSaver(self.config.results_dir)
    
    def run(self, data_path: Path = None, load_cached: bool = False, 
            interactive: bool = True):
        """
        Запуск полного пайплайна обработки
        
        Parameters
        ----------
        data_path : Path, optional
            Путь к файлу данных
        load_cached : bool
            Загружать кэшированные результаты
        interactive : bool
            Интерактивный режим с подтверждением результатов
        """
        logger.info("="*70)
        logger.info("НАЧАЛО АНАЛИЗА ЭКСПЕРИМЕНТАЛЬНЫХ ДАННЫХ")
        logger.info("="*70)
        
        # 1. Загрузка данных
        if data_path is None:
            data_path = self.config.data.filepath
        
        logger.info(f"Загрузка данных из: {data_path}")
        data = load_s_parameter_data(data_path, self.config.data)
        logger.info(f"✓ Данные загружены: {len(data['x'])} полей × {len(data['y'])} частот")
        
        # 2. Предобработка данных
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 1: Предобработка данных")
        logger.info("="*70)
        
        if interactive:
            preprocessed_data = self.data_processor.run_with_confirmation(
                data, load_cached=load_cached
            )
        else:
            preprocessed_data = self.data_processor.run_without_confirmation(
                data, load_cached=load_cached
            )
        
        # 3. Калибровка магнонов
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 2: Калибровка магнонов")
        logger.info("="*70)
        
        magnon_calib_result = self.magnon_calibrator.run_with_confirmation(
            preprocessed_data, load_cached=load_cached
        )
        
        # 4. Анализ резонатора
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 3: Анализ резонатора")
        logger.info("="*70)
        
        if interactive:
            resonator_params = self.resonator_analyzer.run_with_confirmation(
                preprocessed_data, load_cached=load_cached
            )
        else:
            resonator_params = self.resonator_analyzer.run_without_confirmation(
                preprocessed_data, load_cached=load_cached
            )
        
        # 5. Поиск пиков
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 4: Поиск пиков")
        logger.info("="*70)
        
        if interactive:
            peaks_data = self.peak_detector.run_with_confirmation(
                preprocessed_data, load_cached=load_cached
            )
        else:
            peaks_data = self.peak_detector.run_without_confirmation(
                preprocessed_data, load_cached=load_cached
            )
        
        # 6. Фиттинг пиков
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 5: Фиттинг пиков")
        logger.info("="*70)
        
        fitted_peaks = self.peak_fitter.fit_peaks(peaks_data)
        logger.info("✓ Пики подогнаны")
        
        # 7. Извлечение собственных мод
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 6: Извлечение собственных мод")
        logger.info("="*70)
        
        eigenmodes = self.mode_extractor.construct_eigenmodes(fitted_peaks)
        logger.info("✓ Собственные моды извлечены")
        
        # 8. Расчет параметров связи
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 7: Расчет параметров связи")
        logger.info("="*70)
        
        coupling_params = self.coupling_extractor.extract_coupling_params(
            resonator_params, eigenmodes
        )
        logger.info("✓ Параметры связи рассчитаны")
        
        # 9. Усреднение параметров
        general_params = self.coupling_extractor.get_general_parameters(coupling_params)
        logger.info("✓ Параметры усреднены")
        
        # 10. Сохранение результатов
        logger.info("\n" + "="*70)
        logger.info("ЭТАП 8: Сохранение результатов")
        logger.info("="*70)
        
        results_path = self.result_saver.save_all_results(
            coupling_params, general_params, eigenmodes, preprocessed_data
        )
        
        logger.info("\n" + "="*70)
        logger.info("АНАЛИЗ ЗАВЕРШЕН")
        logger.info(f"Результаты сохранены в: {results_path}")
        logger.info("="*70)
        
        return {
            'coupling_params': coupling_params,
            'general_params': general_params,
            'eigenmodes': eigenmodes,
            'results_path': results_path
        }


def main():
    """Точка входа при запуске как скрипт"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Анализ магнон-фотонного взаимодействия'
    )
    parser.add_argument(
        '--data',
        type=str,
        help='Путь к файлу данных'
    )
    parser.add_argument(
        '--cached',
        action='store_true',
        help='Использовать кэшированные результаты'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Пакетный режим (без интерактивного подтверждения)'
    )
    
    args = parser.parse_args()
    
    # Создание конфигурации
    config = AppConfig.default()
    if args.data:
        config.data.filename = Path(args.data).name
        config.data.data_dir = Path(args.data).parent
    
    # Создание и запуск пайплайна
    pipeline = ExperimentPipeline(config)
    
    try:
        results = pipeline.run(
            load_cached=args.cached,
            interactive=not args.batch
        )
        print("\n✅ Анализ успешно завершен!")
        print(f"📁 Результаты: {results['results_path']}")
        
    except KeyboardInterrupt:
        print("\n⚠ Анализ прерван пользователем")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Ошибка при выполнении анализа: {e}", exc_info=True)
        print(f"\n❌ Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
