"""
Módulo de Métricas de Evaluación para Detección de Fraude

Este módulo contiene funciones y clases para:
- Calcular métricas de clasificación
- Métricas de negocio (cost-sensitive)
- Visualizaciones de performance
- Análisis de threshold óptimo

Autor: [Tu Nombre]
Fecha: [Fecha]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, auc,
    f1_score, precision_score, recall_score, accuracy_score
)
from typing import Dict, Tuple, Optional


class FraudMetrics:
    """
    Clase para calcular y visualizar métricas de detección de fraude.
    """
    
    def __init__(self, cost_fp: float = 1, cost_fn: float = 10):
        """
        Inicializa FraudMetrics.
        
        Args:
            cost_fp: Costo de falso positivo (bloquear transacción legítima)
            cost_fn: Costo de falso negativo (dejar pasar fraude)
        """
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        
    def calculate_all_metrics(self, y_true: np.ndarray, 
                              y_pred: np.ndarray,
                              y_proba: Optional[np.ndarray] = None) -> Dict:
        """
        Calcula todas las métricas relevantes.
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones binarias
            y_proba: Probabilidades predichas (opcional)
            
        Returns:
            Diccionario con todas las métricas
        """
        metrics = {}
        
        # Métricas básicas
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred)
        metrics['recall'] = recall_score(y_true, y_pred)
        metrics['f1'] = f1_score(y_true, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        metrics['true_negatives'] = tn
        metrics['false_positives'] = fp
        metrics['false_negatives'] = fn
        metrics['true_positives'] = tp
        
        # Métricas derivadas
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['fnr'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # AUC scores (si se proporcionan probabilidades)
        if y_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            metrics['pr_auc'] = auc(recall, precision)
        
        # Métricas de negocio
        metrics['total_cost'] = self.calculate_cost(fp, fn)
        metrics['fraud_detection_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        return metrics
    
    def calculate_cost(self, fp: int, fn: int) -> float:
        """
        Calcula el costo total considerando FP y FN.
        
        Args:
            fp: Número de falsos positivos
            fn: Número de falsos negativos
            
        Returns:
            Costo total
        """
        return (fp * self.cost_fp) + (fn * self.cost_fn)
    
    def print_metrics_report(self, y_true: np.ndarray, 
                            y_pred: np.ndarray,
                            y_proba: Optional[np.ndarray] = None,
                            model_name: str = "Model"):
        """
        Imprime un reporte completo de métricas.
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones binarias
            y_proba: Probabilidades predichas (opcional)
            model_name: Nombre del modelo
        """
        metrics = self.calculate_all_metrics(y_true, y_pred, y_proba)
        
        print("\n" + "="*70)
        print(f"📊 REPORTE DE MÉTRICAS - {model_name}")
        print("="*70)
        
        # Métricas de clasificación
        print("\n📈 Métricas de Clasificación:")
        print(f"  Accuracy:   {metrics['accuracy']:.4f}")
        print(f"  Precision:  {metrics['precision']:.4f}")
        print(f"  Recall:     {metrics['recall']:.4f}")
        print(f"  F1-Score:   {metrics['f1']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        
        # AUC scores
        if y_proba is not None:
            print(f"\n📊 AUC Scores:")
            print(f"  ROC-AUC:    {metrics['roc_auc']:.4f}")
            print(f"  PR-AUC:     {metrics['pr_auc']:.4f}")
        
        # Confusion Matrix
        print(f"\n📋 Confusion Matrix:")
        print(f"  True Negatives:  {metrics['true_negatives']:,}")
        print(f"  False Positives: {metrics['false_positives']:,} ← Transacciones legítimas bloqueadas")
        print(f"  False Negatives: {metrics['false_negatives']:,} ← Fraudes no detectados ⚠️")
        print(f"  True Positives:  {metrics['true_positives']:,}")
        
        # Métricas de negocio
        print(f"\n💰 Métricas de Negocio:")
        print(f"  Fraud Detection Rate: {metrics['fraud_detection_rate']:.2%}")
        print(f"  False Positive Rate:  {metrics['fpr']:.2%}")
        print(f"  False Negative Rate:  {metrics['fnr']:.2%}")
        print(f"  Total Cost: ${metrics['total_cost']:,.2f}")
        print(f"    (FP cost: ${self.cost_fp}, FN cost: ${self.cost_fn})")
        
        print("="*70 + "\n")
        
        # Classification report
        print("Detailed Classification Report:")
        print(classification_report(y_true, y_pred, 
                                   target_names=['Legítima', 'Fraude']))
        
    def plot_confusion_matrix(self, y_true: np.ndarray, 
                             y_pred: np.ndarray,
                             normalize: bool = False,
                             title: str = "Confusion Matrix"):
        """
        Visualiza la matriz de confusión.
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones binarias
            normalize: Si normalizar la matriz
            title: Título del plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=['Legítima', 'Fraude'],
                   yticklabels=['Legítima', 'Fraude'],
                   cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.show()
        
    def plot_roc_curve(self, y_true: np.ndarray, 
                      y_proba: np.ndarray,
                      title: str = "ROC Curve"):
        """
        Visualiza la curva ROC.
        
        Args:
            y_true: Labels verdaderos
            y_proba: Probabilidades predichas
            title: Título del plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate (Recall)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
        
    def plot_precision_recall_curve(self, y_true: np.ndarray, 
                                    y_proba: np.ndarray,
                                    title: str = "Precision-Recall Curve"):
        """
        Visualiza la curva Precision-Recall.
        
        Args:
            y_true: Labels verdaderos
            y_proba: Probabilidades predichas
            title: Título del plot
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(10, 6))
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower left", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
        
    def find_optimal_threshold(self, y_true: np.ndarray, 
                              y_proba: np.ndarray,
                              optimize_for: str = 'f1') -> Tuple[float, Dict]:
        """
        Encuentra el threshold óptimo.
        
        Args:
            y_true: Labels verdaderos
            y_proba: Probabilidades predichas
            optimize_for: Métrica a optimizar ('f1', 'cost', 'recall')
            
        Returns:
            Tupla (threshold óptimo, métricas en ese threshold)
        """
        # Generar diferentes thresholds
        thresholds = np.arange(0.1, 0.9, 0.01)
        results = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            metrics = self.calculate_all_metrics(y_true, y_pred, y_proba)
            metrics['threshold'] = threshold
            results.append(metrics)
        
        results_df = pd.DataFrame(results)
        
        # Encontrar óptimo según criterio
        if optimize_for == 'f1':
            optimal_idx = results_df['f1'].idxmax()
        elif optimize_for == 'cost':
            optimal_idx = results_df['total_cost'].idxmin()
        elif optimize_for == 'recall':
            # Máximo recall con precision >= 0.8
            valid = results_df[results_df['precision'] >= 0.8]
            if len(valid) > 0:
                optimal_idx = valid['recall'].idxmax()
            else:
                optimal_idx = results_df['recall'].idxmax()
        else:
            raise ValueError(f"optimize_for debe ser 'f1', 'cost' o 'recall'")
        
        optimal_threshold = results_df.loc[optimal_idx, 'threshold']
        optimal_metrics = results_df.loc[optimal_idx].to_dict()
        
        print(f"\n🎯 Threshold Óptimo (optimizando {optimize_for}):")
        print(f"  Threshold: {optimal_threshold:.3f}")
        print(f"  F1-Score: {optimal_metrics['f1']:.4f}")
        print(f"  Precision: {optimal_metrics['precision']:.4f}")
        print(f"  Recall: {optimal_metrics['recall']:.4f}")
        print(f"  Total Cost: ${optimal_metrics['total_cost']:,.2f}")
        
        return optimal_threshold, optimal_metrics
    
    def plot_threshold_analysis(self, y_true: np.ndarray, 
                               y_proba: np.ndarray):
        """
        Visualiza el impacto de diferentes thresholds.
        
        Args:
            y_true: Labels verdaderos
            y_proba: Probabilidades predichas
        """
        thresholds = np.arange(0.1, 0.9, 0.01)
        results = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            metrics = self.calculate_all_metrics(y_true, y_pred, y_proba)
            metrics['threshold'] = threshold
            results.append(metrics)
        
        results_df = pd.DataFrame(results)
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Precision, Recall, F1
        axes[0, 0].plot(results_df['threshold'], results_df['precision'], 
                       label='Precision', linewidth=2)
        axes[0, 0].plot(results_df['threshold'], results_df['recall'], 
                       label='Recall', linewidth=2)
        axes[0, 0].plot(results_df['threshold'], results_df['f1'], 
                       label='F1-Score', linewidth=2, linestyle='--')
        axes[0, 0].set_xlabel('Threshold')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Precision, Recall, F1 vs Threshold', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # FPR y FNR
        axes[0, 1].plot(results_df['threshold'], results_df['fpr'], 
                       label='False Positive Rate', linewidth=2, color='red')
        axes[0, 1].plot(results_df['threshold'], results_df['fnr'], 
                       label='False Negative Rate', linewidth=2, color='orange')
        axes[0, 1].set_xlabel('Threshold')
        axes[0, 1].set_ylabel('Rate')
        axes[0, 1].set_title('Error Rates vs Threshold', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Costo total
        axes[1, 0].plot(results_df['threshold'], results_df['total_cost'], 
                       linewidth=2, color='purple')
        axes[1, 0].set_xlabel('Threshold')
        axes[1, 0].set_ylabel('Total Cost ($)')
        axes[1, 0].set_title('Total Cost vs Threshold', fontweight='bold')
        axes[1, 0].grid(alpha=0.3)
        
        # FP y FN counts
        axes[1, 1].plot(results_df['threshold'], results_df['false_positives'], 
                       label='False Positives', linewidth=2, color='red')
        axes[1, 1].plot(results_df['threshold'], results_df['false_negatives'], 
                       label='False Negatives', linewidth=2, color='orange')
        axes[1, 1].set_xlabel('Threshold')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('False Predictions vs Threshold', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()


# Ejemplo de uso
if __name__ == "__main__":
    # Simular datos para ejemplo
    np.random.seed(42)
    y_true = np.array([0]*950 + [1]*50)
    y_proba = np.concatenate([
        np.random.beta(2, 5, 950),  # Legítimas
        np.random.beta(5, 2, 50)    # Fraudes
    ])
    y_pred = (y_proba >= 0.5).astype(int)
    
    # Crear objeto de métricas
    metrics_calc = FraudMetrics(cost_fp=1, cost_fn=10)
    
    # Imprimir reporte
    metrics_calc.print_metrics_report(y_true, y_pred, y_proba, "Ejemplo Model")
    
    # Visualizaciones
    metrics_calc.plot_confusion_matrix(y_true, y_pred)
    metrics_calc.plot_roc_curve(y_true, y_proba)
    metrics_calc.plot_precision_recall_curve(y_true, y_proba)
    
    # Threshold óptimo
    optimal_threshold, _ = metrics_calc.find_optimal_threshold(y_true, y_proba, 'f1')
    
    # Análisis de threshold
    metrics_calc.plot_threshold_analysis(y_true, y_proba)
