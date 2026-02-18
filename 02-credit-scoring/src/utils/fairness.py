"""
Módulo de Análisis de Fairness para Credit Scoring

Este módulo contiene funciones para:
- Detectar sesgos demográficos
- Calcular métricas de fairness
- Análisis de disparate impact
- Mitigación de sesgos
- Reportes de compliance

IMPORTANTE: Este código es crítico para cumplir con Fair Lending Laws (ECOA, FCRA)

Autor: [Tu Nombre]
Fecha: [Fecha]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import confusion_matrix


class FairnessAnalyzer:
    """
    Clase para analizar fairness en modelos de credit scoring.
    
    Basado en regulaciones:
    - Equal Credit Opportunity Act (ECOA)
    - Fair Credit Reporting Act (FCRA)
    - Regulation B (12 CFR Part 1002)
    """
    
    def __init__(self, protected_attributes: List[str]):
        """
        Inicializa FairnessAnalyzer.
        
        Args:
            protected_attributes: Lista de atributos protegidos (ej: gender, race, age)
        """
        self.protected_attributes = protected_attributes
        
    def calculate_disparate_impact(self, 
                                   y_pred: np.ndarray, 
                                   protected_group: np.ndarray,
                                   privileged_value: any,
                                   unprivileged_value: any) -> float:
        """
        Calcula Disparate Impact Ratio.
        
        Disparate Impact = (Approval Rate Unprivileged) / (Approval Rate Privileged)
        
        Regla del 80%: DI >= 0.8 es generalmente aceptable
        
        Args:
            y_pred: Predicciones del modelo (1 = aprobado, 0 = rechazado)
            protected_group: Array con valores del atributo protegido
            privileged_value: Valor del grupo privilegiado (ej: 'male')
            unprivileged_value: Valor del grupo no privilegiado (ej: 'female')
            
        Returns:
            Disparate Impact Ratio
        """
        # Approval rates
        privileged_mask = protected_group == privileged_value
        unprivileged_mask = protected_group == unprivileged_value
        
        privileged_approval_rate = y_pred[privileged_mask].mean()
        unprivileged_approval_rate = y_pred[unprivileged_mask].mean()
        
        # Evitar división por cero
        if privileged_approval_rate == 0:
            return np.nan
        
        di_ratio = unprivileged_approval_rate / privileged_approval_rate
        
        return di_ratio
    
    def demographic_parity_difference(self,
                                     y_pred: np.ndarray,
                                     protected_group: np.ndarray,
                                     privileged_value: any,
                                     unprivileged_value: any) -> float:
        """
        Calcula Demographic Parity Difference.
        
        DPD = P(Y_pred=1 | Unprivileged) - P(Y_pred=1 | Privileged)
        
        Ideal: DPD ≈ 0 (tasas de aprobación similares)
        
        Args:
            y_pred: Predicciones del modelo
            protected_group: Array con valores del atributo protegido
            privileged_value: Valor del grupo privilegiado
            unprivileged_value: Valor del grupo no privilegiado
            
        Returns:
            Demographic Parity Difference
        """
        privileged_mask = protected_group == privileged_value
        unprivileged_mask = protected_group == unprivileged_value
        
        privileged_approval_rate = y_pred[privileged_mask].mean()
        unprivileged_approval_rate = y_pred[unprivileged_mask].mean()
        
        dpd = unprivileged_approval_rate - privileged_approval_rate
        
        return dpd
    
    def equal_opportunity_difference(self,
                                    y_true: np.ndarray,
                                    y_pred: np.ndarray,
                                    protected_group: np.ndarray,
                                    privileged_value: any,
                                    unprivileged_value: any) -> float:
        """
        Calcula Equal Opportunity Difference.
        
        EOD = TPR_unprivileged - TPR_privileged
        
        Ideal: EOD ≈ 0 (True Positive Rates similares)
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones del modelo
            protected_group: Array con valores del atributo protegido
            privileged_value: Valor del grupo privilegiado
            unprivileged_value: Valor del grupo no privilegiado
            
        Returns:
            Equal Opportunity Difference
        """
        # TPR para cada grupo
        def calculate_tpr(y_true_subset, y_pred_subset):
            positives = y_true_subset == 1
            if positives.sum() == 0:
                return np.nan
            true_positives = ((y_true_subset == 1) & (y_pred_subset == 1)).sum()
            return true_positives / positives.sum()
        
        privileged_mask = protected_group == privileged_value
        unprivileged_mask = protected_group == unprivileged_value
        
        tpr_privileged = calculate_tpr(y_true[privileged_mask], y_pred[privileged_mask])
        tpr_unprivileged = calculate_tpr(y_true[unprivileged_mask], y_pred[unprivileged_mask])
        
        eod = tpr_unprivileged - tpr_privileged
        
        return eod
    
    def equalized_odds_difference(self,
                                  y_true: np.ndarray,
                                  y_pred: np.ndarray,
                                  protected_group: np.ndarray,
                                  privileged_value: any,
                                  unprivileged_value: any) -> Dict[str, float]:
        """
        Calcula Equalized Odds Difference.
        
        Compara TPR y FPR entre grupos.
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones del modelo
            protected_group: Array con valores del atributo protegido
            privileged_value: Valor del grupo privilegiado
            unprivileged_value: Valor del grupo no privilegiado
            
        Returns:
            Dict con TPR_diff y FPR_diff
        """
        def calculate_rates(y_true_subset, y_pred_subset):
            cm = confusion_matrix(y_true_subset, y_pred_subset)
            tn, fp, fn, tp = cm.ravel()
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
            
            return tpr, fpr
        
        privileged_mask = protected_group == privileged_value
        unprivileged_mask = protected_group == unprivileged_value
        
        tpr_priv, fpr_priv = calculate_rates(y_true[privileged_mask], 
                                             y_pred[privileged_mask])
        tpr_unpriv, fpr_unpriv = calculate_rates(y_true[unprivileged_mask], 
                                                 y_pred[unprivileged_mask])
        
        return {
            'tpr_difference': tpr_unpriv - tpr_priv,
            'fpr_difference': fpr_unpriv - fpr_priv,
            'average_abs_difference': (abs(tpr_unpriv - tpr_priv) + abs(fpr_unpriv - fpr_priv)) / 2
        }
    
    def analyze_group_fairness(self,
                               y_true: np.ndarray,
                               y_pred: np.ndarray,
                               y_pred_proba: np.ndarray,
                               protected_group: np.ndarray,
                               privileged_value: any,
                               unprivileged_value: any,
                               group_name: str = "Protected Attribute") -> Dict:
        """
        Análisis completo de fairness para un grupo protegido.
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones binarias
            y_pred_proba: Probabilidades predichas
            protected_group: Array con valores del atributo protegido
            privileged_value: Valor del grupo privilegiado
            unprivileged_value: Valor del grupo no privilegiado
            group_name: Nombre del atributo para reporte
            
        Returns:
            Dict con todas las métricas de fairness
        """
        results = {
            'group_name': group_name,
            'privileged_value': privileged_value,
            'unprivileged_value': unprivileged_value
        }
        
        # Contar muestras
        privileged_mask = protected_group == privileged_value
        unprivileged_mask = protected_group == unprivileged_value
        
        results['n_privileged'] = privileged_mask.sum()
        results['n_unprivileged'] = unprivileged_mask.sum()
        
        # Approval rates
        results['approval_rate_privileged'] = y_pred[privileged_mask].mean()
        results['approval_rate_unprivileged'] = y_pred[unprivileged_mask].mean()
        
        # Default rates (en aprobados)
        approved_priv = y_pred[privileged_mask] == 1
        approved_unpriv = y_pred[unprivileged_mask] == 1
        
        if approved_priv.sum() > 0:
            results['default_rate_approved_privileged'] = y_true[privileged_mask][approved_priv].mean()
        else:
            results['default_rate_approved_privileged'] = np.nan
            
        if approved_unpriv.sum() > 0:
            results['default_rate_approved_unprivileged'] = y_true[unprivileged_mask][approved_unpriv].mean()
        else:
            results['default_rate_approved_unprivileged'] = np.nan
        
        # Métricas de fairness
        results['disparate_impact'] = self.calculate_disparate_impact(
            y_pred, protected_group, privileged_value, unprivileged_value
        )
        
        results['demographic_parity_difference'] = self.demographic_parity_difference(
            y_pred, protected_group, privileged_value, unprivileged_value
        )
        
        results['equal_opportunity_difference'] = self.equal_opportunity_difference(
            y_true, y_pred, protected_group, privileged_value, unprivileged_value
        )
        
        eq_odds = self.equalized_odds_difference(
            y_true, y_pred, protected_group, privileged_value, unprivileged_value
        )
        results.update({f'equalized_odds_{k}': v for k, v in eq_odds.items()})
        
        # Probabilidades promedio
        results['avg_proba_privileged'] = y_pred_proba[privileged_mask].mean()
        results['avg_proba_unprivileged'] = y_pred_proba[unprivileged_mask].mean()
        
        return results
    
    def fairness_report(self,
                       y_true: np.ndarray,
                       y_pred: np.ndarray,
                       y_pred_proba: np.ndarray,
                       demographic_data: pd.DataFrame) -> pd.DataFrame:
        """
        Genera reporte completo de fairness para todos los atributos protegidos.
        
        Args:
            y_true: Labels verdaderos
            y_pred: Predicciones binarias
            y_pred_proba: Probabilidades predichas
            demographic_data: DataFrame con columnas de atributos protegidos
            
        Returns:
            DataFrame con métricas de fairness por grupo
        """
        all_results = []
        
        for attr in self.protected_attributes:
            if attr not in demographic_data.columns:
                print(f"⚠️ Warning: {attr} no encontrado en demographic_data")
                continue
            
            # Obtener valores únicos
            unique_values = demographic_data[attr].unique()
            
            if len(unique_values) < 2:
                print(f"⚠️ Warning: {attr} tiene menos de 2 valores únicos")
                continue
            
            # Asumir primer valor como privilegiado (o definir manualmente)
            # IMPORTANTE: En producción, definir explícitamente qué es privilegiado
            privileged = unique_values[0]
            
            for unprivileged in unique_values[1:]:
                results = self.analyze_group_fairness(
                    y_true, y_pred, y_pred_proba,
                    demographic_data[attr].values,
                    privileged, unprivileged,
                    group_name=attr
                )
                all_results.append(results)
        
        return pd.DataFrame(all_results)
    
    def plot_fairness_metrics(self, fairness_df: pd.DataFrame):
        """
        Visualiza métricas de fairness.
        
        Args:
            fairness_df: DataFrame del fairness_report
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Disparate Impact
        ax = axes[0, 0]
        di_data = fairness_df[['group_name', 'disparate_impact']].copy()
        di_data['label'] = fairness_df['unprivileged_value'].astype(str) + ' vs ' + fairness_df['privileged_value'].astype(str)
        
        colors = ['green' if di >= 0.8 else 'red' for di in di_data['disparate_impact']]
        ax.barh(range(len(di_data)), di_data['disparate_impact'], color=colors)
        ax.axvline(x=0.8, color='black', linestyle='--', label='80% Rule')
        ax.axvline(x=1.0, color='blue', linestyle='-', alpha=0.5, label='Perfect Parity')
        ax.set_yticks(range(len(di_data)))
        ax.set_yticklabels(di_data['label'])
        ax.set_xlabel('Disparate Impact Ratio')
        ax.set_title('Disparate Impact (DI >= 0.8 = Fair)', fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
        
        # 2. Approval Rates
        ax = axes[0, 1]
        approval_data = fairness_df[['group_name', 'approval_rate_privileged', 'approval_rate_unprivileged']].copy()
        approval_data['label'] = fairness_df['group_name']
        
        x = range(len(approval_data))
        width = 0.35
        ax.bar([i - width/2 for i in x], approval_data['approval_rate_privileged'], 
               width, label='Privileged', alpha=0.8)
        ax.bar([i + width/2 for i in x], approval_data['approval_rate_unprivileged'], 
               width, label='Unprivileged', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(approval_data['label'], rotation=45, ha='right')
        ax.set_ylabel('Approval Rate')
        ax.set_title('Approval Rates by Group', fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # 3. Demographic Parity Difference
        ax = axes[1, 0]
        dpd_data = fairness_df[['group_name', 'demographic_parity_difference']].copy()
        dpd_data['label'] = fairness_df['unprivileged_value'].astype(str) + ' vs ' + fairness_df['privileged_value'].astype(str)
        
        colors = ['green' if abs(dpd) < 0.1 else 'orange' if abs(dpd) < 0.2 else 'red' 
                  for dpd in dpd_data['demographic_parity_difference']]
        ax.barh(range(len(dpd_data)), dpd_data['demographic_parity_difference'], color=colors)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
        ax.set_yticks(range(len(dpd_data)))
        ax.set_yticklabels(dpd_data['label'])
        ax.set_xlabel('Demographic Parity Difference')
        ax.set_title('Demographic Parity (closer to 0 = fairer)', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # 4. Equal Opportunity Difference
        ax = axes[1, 1]
        eod_data = fairness_df[['group_name', 'equal_opportunity_difference']].copy()
        eod_data['label'] = fairness_df['unprivileged_value'].astype(str) + ' vs ' + fairness_df['privileged_value'].astype(str)
        
        colors = ['green' if abs(eod) < 0.1 else 'orange' if abs(eod) < 0.2 else 'red' 
                  for eod in eod_data['equal_opportunity_difference']]
        ax.barh(range(len(eod_data)), eod_data['equal_opportunity_difference'], color=colors)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
        ax.set_yticks(range(len(eod_data)))
        ax.set_yticklabels(eod_data['label'])
        ax.set_xlabel('Equal Opportunity Difference')
        ax.set_title('Equal Opportunity (closer to 0 = fairer)', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def compliance_summary(self, fairness_df: pd.DataFrame) -> str:
        """
        Genera resumen de compliance para reguladores.
        
        Args:
            fairness_df: DataFrame del fairness_report
            
        Returns:
            String con resumen de compliance
        """
        summary = []
        summary.append("="*70)
        summary.append("FAIRNESS COMPLIANCE REPORT")
        summary.append("="*70)
        summary.append("")
        
        # Disparate Impact
        summary.append("1. DISPARATE IMPACT ANALYSIS (80% Rule)")
        summary.append("-" * 70)
        for _, row in fairness_df.iterrows():
            di = row['disparate_impact']
            status = "✅ PASS" if di >= 0.8 else "❌ FAIL"
            summary.append(f"{row['group_name']}: {row['unprivileged_value']} vs {row['privileged_value']}")
            summary.append(f"   Disparate Impact: {di:.3f} - {status}")
            summary.append("")
        
        # Demographic Parity
        summary.append("\n2. DEMOGRAPHIC PARITY")
        summary.append("-" * 70)
        for _, row in fairness_df.iterrows():
            dpd = row['demographic_parity_difference']
            status = "✅ Good" if abs(dpd) < 0.1 else "⚠️ Review" if abs(dpd) < 0.2 else "❌ Concern"
            summary.append(f"{row['group_name']}: Difference = {dpd:.3f} - {status}")
        
        # Recommendations
        summary.append("\n3. RECOMMENDATIONS")
        summary.append("-" * 70)
        
        failed_di = fairness_df[fairness_df['disparate_impact'] < 0.8]
        if len(failed_di) > 0:
            summary.append("⚠️ CRITICAL: Disparate Impact below 80% threshold detected")
            summary.append("   Actions required:")
            summary.append("   - Review model features for proxy discrimination")
            summary.append("   - Consider adjusting decision threshold by group")
            summary.append("   - Implement adversarial debiasing")
            summary.append("   - Document business necessity if maintained")
        else:
            summary.append("✅ All groups pass Disparate Impact threshold")
        
        summary.append("")
        summary.append("="*70)
        
        return "\n".join(summary)


# Ejemplo de uso
if __name__ == "__main__":
    # Simular datos
    np.random.seed(42)
    n = 10000
    
    # Crear dataset sintético con sesgo
    df = pd.DataFrame({
        'gender': np.random.choice(['male', 'female'], n, p=[0.6, 0.4]),
        'age_group': np.random.choice(['young', 'old'], n, p=[0.7, 0.3]),
        'income': np.random.lognormal(10, 1, n)
    })
    
    # Simular predicciones con sesgo
    base_approval = 0.7
    df['y_pred_proba'] = base_approval + \
                         (df['gender'] == 'male').astype(int) * 0.1 + \
                         (df['income'] > df['income'].median()).astype(int) * 0.15
    df['y_pred_proba'] = df['y_pred_proba'].clip(0, 1)
    df['y_pred'] = (df['y_pred_proba'] > 0.5).astype(int)
    
    # Simular ground truth
    df['y_true'] = (np.random.random(n) > df['y_pred_proba'] * 0.8).astype(int)
    
    # Analizar fairness
    analyzer = FairnessAnalyzer(protected_attributes=['gender', 'age_group'])
    
    fairness_report = analyzer.fairness_report(
        df['y_true'].values,
        df['y_pred'].values,
        df['y_pred_proba'].values,
        df[['gender', 'age_group']]
    )
    
    print(fairness_report)
    
    analyzer.plot_fairness_metrics(fairness_report)
    
    print(analyzer.compliance_summary(fairness_report))
