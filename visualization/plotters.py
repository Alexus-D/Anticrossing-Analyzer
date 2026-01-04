"""
Классы для визуализации результатов анализа

Предоставляет ООП интерфейс для создания различных типов графиков
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path


class BasePlotter:
    """Базовый класс для всех плоттеров"""
    
    def __init__(self, figsize: Tuple[float, float] = (10, 6), dpi: int = 100):
        """
        Инициализация плоттера
        
        Parameters
        ----------
        figsize : tuple
            Размер фигуры (ширина, высота) в дюймах
        dpi : int
            Разрешение в точках на дюйм
        """
        self.figsize = figsize
        self.dpi = dpi
        self.fig: Optional[Figure] = None
        self.ax: Optional[Axes] = None
    
    def create_figure(self, **kwargs) -> Tuple[Figure, Axes]:
        """Создать новую фигуру"""
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi, **kwargs)
        self.fig = fig
        self.ax = ax
        return fig, ax
    
    def save(self, filepath: Union[str, Path], **kwargs):
        """Сохранить фигуру"""
        if self.fig is None:
            raise ValueError("Фигура не создана. Сначала вызовите plot().")
        
        default_kwargs = {'bbox_inches': 'tight', 'dpi': 300}
        default_kwargs.update(kwargs)
        self.fig.savefig(filepath, **default_kwargs)
    
    def show(self):
        """Показать фигуру"""
        if self.fig is None:
            raise ValueError("Фигура не создана. Сначала вызовите plot().")
        plt.show()
    
    def close(self):
        """Закрыть фигуру"""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None


class SParameterPlotter(BasePlotter):
    """
    Визуализация S-параметров
    
    Examples
    --------
    >>> plotter = SParameterPlotter()
    >>> plotter.plot_2d(freq, s21_magnitude, 
    ...                 xlabel='Frequency (GHz)', 
    ...                 ylabel='|S21| (dB)')
    >>> plotter.save('s21.png')
    """
    
    def plot_2d(
        self,
        x: np.ndarray,
        y: np.ndarray,
        xlabel: str = 'X',
        ylabel: str = 'Y',
        title: Optional[str] = None,
        **plot_kwargs
    ) -> Tuple[Figure, Axes]:
        """
        2D график
        
        Parameters
        ----------
        x, y : np.ndarray
            Данные для построения
        xlabel, ylabel : str
            Подписи осей
        title : str, optional
            Заголовок графика
        **plot_kwargs
            Дополнительные параметры для plt.plot()
        """
        fig, ax = self.create_figure()
        
        default_kwargs = {'linewidth': 1.5, 'color': 'blue'}
        default_kwargs.update(plot_kwargs)
        
        ax.plot(x, y, **default_kwargs)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        if title:
            ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def plot_colormap(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        xlabel: str = 'X',
        ylabel: str = 'Y',
        title: Optional[str] = None,
        cmap: str = 'viridis',
        **pcolor_kwargs
    ) -> Tuple[Figure, Axes]:
        """
        2D colormap (частота vs поле)
        
        Parameters
        ----------
        x, y : np.ndarray
            Координаты сетки
        z : np.ndarray
            Значения для цвета
        xlabel, ylabel : str
            Подписи осей
        title : str, optional
            Заголовок
        cmap : str
            Цветовая схема
        """
        fig, ax = self.create_figure()
        
        # Создание pcolormesh
        im = ax.pcolormesh(x, y, z, cmap=cmap, shading='auto', **pcolor_kwargs)
        
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        if title:
            ax.set_title(title, fontsize=14)
        
        # Colorbar
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('|S21| (dB)', fontsize=11)
        
        return fig, ax
    
    def plot_multi_traces(
        self,
        x: np.ndarray,
        y_list: List[np.ndarray],
        labels: Optional[List[str]] = None,
        xlabel: str = 'X',
        ylabel: str = 'Y',
        title: Optional[str] = None,
        colors: Optional[List[str]] = None
    ) -> Tuple[Figure, Axes]:
        """
        Несколько кривых на одном графике
        
        Parameters
        ----------
        x : np.ndarray
            Общая ось X
        y_list : List[np.ndarray]
            Список кривых
        labels : List[str], optional
            Подписи для легенды
        """
        fig, ax = self.create_figure()
        
        if colors is None:
            colors = plt.cm.tab10(np.linspace(0, 1, len(y_list)))
        
        for i, y in enumerate(y_list):
            label = labels[i] if labels else f'Trace {i+1}'
            color = colors[i] if isinstance(colors, list) else colors
            ax.plot(x, y, label=label, color=color, linewidth=1.5)
        
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        if title:
            ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        
        return fig, ax


class PeakFitPlotter(BasePlotter):
    """
    Визуализация фиттинга пиков
    
    Examples
    --------
    >>> plotter = PeakFitPlotter()
    >>> plotter.plot_fit(freq, data, fit, residuals)
    """
    
    def plot_fit(
        self,
        x: np.ndarray,
        data: np.ndarray,
        fit: np.ndarray,
        xlabel: str = 'Frequency (GHz)',
        ylabel: str = '|S21|',
        title: Optional[str] = None,
        show_residuals: bool = True
    ) -> Tuple[Figure, Union[Axes, List[Axes]]]:
        """
        График фиттинга с остатками
        
        Parameters
        ----------
        x : np.ndarray
            Ось X (частота)
        data : np.ndarray
            Экспериментальные данные
        fit : np.ndarray
            Результат фиттинга
        show_residuals : bool
            Показывать ли остатки
        """
        if show_residuals:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, 
                                           dpi=self.dpi, 
                                           height_ratios=[3, 1],
                                           sharex=True)
            self.fig = fig
            
            # Основной график
            ax1.plot(x, data, 'o', label='Data', markersize=4, alpha=0.6)
            ax1.plot(x, fit, '-', label='Fit', linewidth=2, color='red')
            ax1.set_ylabel(ylabel, fontsize=12)
            if title:
                ax1.set_title(title, fontsize=14)
            ax1.legend(fontsize=10)
            ax1.grid(True, alpha=0.3)
            
            # Остатки
            residuals = data - fit
            ax2.plot(x, residuals, 'o', markersize=3, color='gray', alpha=0.6)
            ax2.axhline(0, color='black', linestyle='--', linewidth=1)
            ax2.set_xlabel(xlabel, fontsize=12)
            ax2.set_ylabel('Residuals', fontsize=10)
            ax2.grid(True, alpha=0.3)
            
            self.ax = [ax1, ax2]
            return fig, [ax1, ax2]
        else:
            fig, ax = self.create_figure()
            
            ax.plot(x, data, 'o', label='Data', markersize=4, alpha=0.6)
            ax.plot(x, fit, '-', label='Fit', linewidth=2, color='red')
            ax.set_xlabel(xlabel, fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            if title:
                ax.set_title(title, fontsize=14)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            return fig, ax
    
    def plot_multi_peak_fit(
        self,
        x: np.ndarray,
        data: np.ndarray,
        fits: List[np.ndarray],
        total_fit: np.ndarray,
        peak_labels: Optional[List[str]] = None
    ) -> Tuple[Figure, Axes]:
        """
        График с несколькими пиками
        
        Parameters
        ----------
        x : np.ndarray
            Ось X
        data : np.ndarray
            Данные
        fits : List[np.ndarray]
            Фиты для каждого пика
        total_fit : np.ndarray
            Суммарный фит
        peak_labels : List[str], optional
            Подписи пиков
        """
        fig, ax = self.create_figure()
        
        # Данные
        ax.plot(x, data, 'o', label='Data', markersize=4, alpha=0.6, color='black')
        
        # Индивидуальные пики
        colors = plt.cm.tab10(np.linspace(0, 1, len(fits)))
        for i, fit in enumerate(fits):
            label = peak_labels[i] if peak_labels else f'Peak {i+1}'
            ax.plot(x, fit, '--', label=label, linewidth=1.5, color=colors[i], alpha=0.7)
        
        # Суммарный фит
        ax.plot(x, total_fit, '-', label='Total Fit', linewidth=2, color='red')
        
        ax.set_xlabel('Frequency (GHz)', fontsize=12)
        ax.set_ylabel('|S21|', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig, ax


class ModePlotter(BasePlotter):
    """
    Визуализация собственных мод
    
    Examples
    --------
    >>> plotter = ModePlotter()
    >>> plotter.plot_mode_evolution(fields, frequencies, mode_data)
    """
    
    def plot_mode_evolution(
        self,
        fields: np.ndarray,
        mode_freq: np.ndarray,
        mode_label: str = 'Mode',
        xlabel: str = 'Magnetic Field (Oe)',
        ylabel: str = 'Frequency (GHz)',
        title: Optional[str] = None
    ) -> Tuple[Figure, Axes]:
        """
        Эволюция моды от поля
        
        Parameters
        ----------
        fields : np.ndarray
            Магнитные поля
        mode_freq : np.ndarray
            Частоты моды
        mode_label : str
            Подпись моды
        """
        fig, ax = self.create_figure()
        
        ax.plot(fields, mode_freq, 'o-', label=mode_label, 
                markersize=6, linewidth=2)
        
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        if title:
            ax.set_title(title, fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def plot_anticrossing(
        self,
        fields: np.ndarray,
        mode1_freq: np.ndarray,
        mode2_freq: np.ndarray,
        cavity_freq: Optional[float] = None,
        mode1_label: str = 'Mode 1',
        mode2_label: str = 'Mode 2'
    ) -> Tuple[Figure, Axes]:
        """
        Антикроссинг двух мод
        
        Parameters
        ----------
        fields : np.ndarray
            Поля
        mode1_freq, mode2_freq : np.ndarray
            Частоты мод
        cavity_freq : float, optional
            Частота резонатора (горизонтальная линия)
        """
        fig, ax = self.create_figure()
        
        ax.plot(fields, mode1_freq, 'o-', label=mode1_label, 
                markersize=6, linewidth=2, color='blue')
        ax.plot(fields, mode2_freq, 's-', label=mode2_label, 
                markersize=6, linewidth=2, color='red')
        
        if cavity_freq is not None:
            ax.axhline(cavity_freq, linestyle='--', color='gray', 
                      linewidth=1.5, label='Cavity', alpha=0.7)
        
        ax.set_xlabel('Magnetic Field (Oe)', fontsize=12)
        ax.set_ylabel('Frequency (GHz)', fontsize=12)
        ax.set_title('Anticrossing Diagram', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig, ax


class CouplingPlotter(BasePlotter):
    """
    Визуализация параметров связи
    
    Examples
    --------
    >>> plotter = CouplingPlotter()
    >>> plotter.plot_coupling_vs_field(fields, J_values, Gamma_values)
    """
    
    def plot_coupling_vs_field(
        self,
        fields: np.ndarray,
        J: np.ndarray,
        Gamma: np.ndarray,
        title: str = 'Coupling Parameters vs Field'
    ) -> Tuple[Figure, Axes]:
        """
        Параметры связи от поля
        
        Parameters
        ----------
        fields : np.ndarray
            Магнитные поля
        J : np.ndarray
            Когерентная связь
        Gamma : np.ndarray
            Диссипативная связь
        """
        fig, ax = self.create_figure()
        
        ax.plot(fields, J * 1000, 'o-', label='J (Coherent)', 
                markersize=6, linewidth=2, color='blue')
        ax.plot(fields, Gamma * 1000, 's-', label='Γ (Dissipative)', 
                markersize=6, linewidth=2, color='red')
        
        ax.set_xlabel('Magnetic Field (Oe)', fontsize=12)
        ax.set_ylabel('Coupling (MHz)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def plot_losses(
        self,
        fields: np.ndarray,
        gamma: np.ndarray,
        alpha: np.ndarray,
        title: str = 'Loss Parameters vs Field'
    ) -> Tuple[Figure, Axes]:
        """
        Потери от поля
        
        Parameters
        ----------
        fields : np.ndarray
            Поля
        gamma : np.ndarray
            Внешние потери магнонов
        alpha : np.ndarray
            Внутренние потери магнонов
        """
        fig, ax = self.create_figure()
        
        ax.plot(fields, gamma * 1000, 'o-', label='γ (External)', 
                markersize=6, linewidth=2, color='green')
        ax.plot(fields, alpha * 1000, 's-', label='α (Internal)', 
                markersize=6, linewidth=2, color='orange')
        
        ax.set_xlabel('Magnetic Field (Oe)', fontsize=12)
        ax.set_ylabel('Losses (MHz)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig, ax


class ComparisonPlotter(BasePlotter):
    """
    Сравнение результатов (оригинал vs рефакторинг)
    
    Examples
    --------
    >>> plotter = ComparisonPlotter()
    >>> plotter.plot_comparison(x, y_original, y_refactored)
    """
    
    def plot_comparison(
        self,
        x: np.ndarray,
        y1: np.ndarray,
        y2: np.ndarray,
        label1: str = 'Original',
        label2: str = 'Refactored',
        xlabel: str = 'X',
        ylabel: str = 'Y',
        title: str = 'Comparison'
    ) -> Tuple[Figure, List[Axes]]:
        """
        Сравнение двух наборов данных
        
        Parameters
        ----------
        x : np.ndarray
            Ось X
        y1, y2 : np.ndarray
            Два набора данных для сравнения
        """
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=self.figsize,
                                           dpi=self.dpi,
                                           height_ratios=[2, 2, 1],
                                           sharex=True)
        self.fig = fig
        
        # График 1
        ax1.plot(x, y1, 'o-', label=label1, markersize=4, alpha=0.7)
        ax1.set_ylabel(ylabel, fontsize=12)
        ax1.set_title(label1, fontsize=12)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # График 2
        ax2.plot(x, y2, 's-', label=label2, markersize=4, alpha=0.7, color='red')
        ax2.set_ylabel(ylabel, fontsize=12)
        ax2.set_title(label2, fontsize=12)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # Разница
        difference = y2 - y1
        ax3.plot(x, difference, '-', linewidth=1.5, color='purple')
        ax3.axhline(0, color='black', linestyle='--', linewidth=1)
        ax3.set_xlabel(xlabel, fontsize=12)
        ax3.set_ylabel('Difference', fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=14, y=0.995)
        fig.tight_layout()
        
        self.ax = [ax1, ax2, ax3]
        return fig, [ax1, ax2, ax3]
    
    def plot_parameter_comparison(
        self,
        param_names: List[str],
        values1: List[float],
        values2: List[float],
        label1: str = 'Original',
        label2: str = 'Refactored',
        title: str = 'Parameter Comparison'
    ) -> Tuple[Figure, Axes]:
        """
        Сравнение параметров bar plot
        
        Parameters
        ----------
        param_names : List[str]
            Названия параметров
        values1, values2 : List[float]
            Значения для сравнения
        """
        fig, ax = self.create_figure()
        
        x = np.arange(len(param_names))
        width = 0.35
        
        ax.bar(x - width/2, values1, width, label=label1, alpha=0.7)
        ax.bar(x + width/2, values2, width, label=label2, alpha=0.7)
        
        ax.set_xlabel('Parameters', fontsize=12)
        ax.set_ylabel('Values', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(param_names, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        fig.tight_layout()
        
        return fig, ax
