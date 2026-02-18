"""
Modelo LightGBM para Credit Scoring

LightGBM es ideal para:
- Datos tabulares con muchas features
- Rápido entrenamiento
- Manejo de categóricas
- Feature importance nativo

Autor: [Franklin Gamboa]
Fecha: [17/02/2026]
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import joblib
import shap
from typing import Dict, Tuple
import matplotlib.pyplot as plt


class CreditScoringLGBM:
    """
    Wrapper para LightGBM en credit scoring.
    """
    
    def __init__(self, params: Dict = None):
        """
        Inicializa modelo.
        
        Args:
            params: Hiperparámetros de LightGBM
        """
        self.model = None
        self.explainer = None
        self.feature_importance = None
        
        # Parámetros por defecto optimizados para credit scoring
        self.params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42,
            'scale_pos_weight': 3.0  # Para desbalanceo (ajustar según data)
        }
        
        if params:
            self.params.update(params)
    
    def train(self, 
             X_train: pd.DataFrame, 
             y_train: pd.Series,
             X_val: pd.DataFrame = None,
             y_val: pd.Series = None,
             num_boost_round: int = 1000,
             early_stopping_rounds: int = 50) -> Dict:
        """
        Entrena modelo LightGBM.
        
        Args:
            X_train: Features de entrenamiento
            y_train: Target de entrenamiento
            X_val: Features de validación (opcional)
            y_val: Target de validación (opcional)
            num_boost_round: Número máximo de iteraciones
            early_stopping_rounds: Early stopping
            
        Returns:
            Dict con métricas de entrenamiento
        """
        print("\n" + "="*70)
        print("ENTRENANDO LIGHTGBM MODEL")
        print("="*70)
        
        # Crear datasets LightGBM
        train_data = lgb.Dataset(X_train, label=y_train)
        
        valid_sets = [train_data]
        valid_names = ['train']
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            valid_sets.append(val_data)
            valid_names.append('val')
        
        # Entrenar
        evals_result = {}
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[
                lgb.early_stopping(early_stopping_rounds),
                lgb.record_evaluation(evals_result)
            ]
        )
        
        print(f"\n✅ Entrenamiento completado")
        print(f"   Best iteration: {self.model.best_iteration}")
        print(f"   Best score: {self.model.best_score['val']['auc']:.4f}")
        
        # Guardar feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
        
        return evals_result
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predice clases.
        
        Args:
            X: Features
            
        Returns:
            Predicciones binarias
        """
        probas = self.predict_proba(X)
        return (probas >= 0.5).astype(int)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predice probabilidades.
        
        Args:
            X: Features
            
        Returns:
            Probabilidades de clase positiva (default)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series, 
                dataset_name: str = "Test") -> Dict:
        """
        Evalúa modelo.
        
        Args:
            X: Features
            y: True labels
            dataset_name: Nombre del dataset
            
        Returns:
            Dict con métricas
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        metrics = {
            'roc_auc': roc_auc_score(y, y_proba),
            'f1_score': f1_score(y, y_pred),
        }
        
        print(f"\n{'='*70}")
        print(f"EVALUACIÓN - {dataset_name} Set")
        print(f"{'='*70}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y, y_pred, 
                                    target_names=['Good', 'Bad']))
        
        return metrics
    
    def plot_feature_importance(self, top_n: int = 20):
        """
        Visualiza feature importance.
        
        Args:
            top_n: Top N features a mostrar
        """
        if self.feature_importance is None:
            print("⚠️ Feature importance no disponible. Entrena el modelo primero.")
            return
        
        plt.figure(figsize=(10, 8))
        top_features = self.feature_importance.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'], 
                color='steelblue')
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance (Gain)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Top {top_n} Features - Importance', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def explain_with_shap(self, X: pd.DataFrame, 
                         n_samples: int = 100):
        """
        Crea SHAP explainer y calcula SHAP values.
        
        Args:
            X: Features (sample para background)
            n_samples: Número de muestras para background
            
        Returns:
            SHAP explainer
        """
        print("\n🔍 Creando SHAP explainer...")
        
        # Crear explainer
        self.explainer = shap.TreeExplainer(
            self.model,
            data=X.sample(min(n_samples, len(X)), random_state=42)
        )
        
        print("✅ SHAP explainer creado")
        
        return self.explainer
    
    def plot_shap_summary(self, X: pd.DataFrame, 
                         max_display: int = 20):
        """
        Visualiza SHAP summary plot.
        
        Args:
            X: Features
            max_display: Máximo de features a mostrar
        """
        if self.explainer is None:
            self.explain_with_shap(X)
        
        shap_values = self.explainer.shap_values(X)
        
        # Summary plot
        shap.summary_plot(shap_values, X, 
                         max_display=max_display,
                         show=False)
        plt.title('SHAP Summary Plot - Feature Importance', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def explain_prediction(self, X_sample: pd.DataFrame, 
                          feature_names: list = None):
        """
        Explica predicción individual con SHAP.
        
        Args:
            X_sample: Single sample (1 row DataFrame)
            feature_names: Nombres de features (opcional)
            
        Returns:
            Dict con explicación
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not initialized. Call explain_with_shap() first.")
        
        # Calcular SHAP values
        shap_values = self.explainer.shap_values(X_sample)
        
        # Base value (expected value)
        base_value = self.explainer.expected_value
        
        # Probabilidad predicha
        probability = self.predict_proba(X_sample)[0]
        
        # Top features que contribuyen
        feature_contributions = []
        for i, feature in enumerate(X_sample.columns):
            contribution = shap_values[0][i]
            feature_contributions.append({
                'feature': feature,
                'value': X_sample.iloc[0][i],
                'shap_value': contribution,
                'impact': 'increases risk' if contribution > 0 else 'decreases risk'
            })
        
        # Ordenar por impacto absoluto
        feature_contributions.sort(key=lambda x: abs(x['shap_value']), reverse=True)
        
        explanation = {
            'probability': probability,
            'prediction': 'Default' if probability >= 0.5 else 'Fully Paid',
            'base_probability': base_value,
            'top_factors': feature_contributions[:10]
        }
        
        return explanation
    
    def plot_shap_waterfall(self, X_sample: pd.DataFrame):
        """
        Visualiza waterfall plot para una predicción.
        
        Args:
            X_sample: Single sample (1 row DataFrame)
        """
        if self.explainer is None:
            self.explain_with_shap(X_sample)
        
        shap_values = self.explainer.shap_values(X_sample)
        
        # Waterfall plot
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=self.explainer.expected_value,
                data=X_sample.iloc[0],
                feature_names=X_sample.columns.tolist()
            ),
            show=False
        )
        plt.title('SHAP Waterfall - Individual Prediction', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str = '../models/lightgbm_credit_model.pkl'):
        """
        Guarda modelo.
        
        Args:
            filepath: Ruta de guardado
        """
        from pathlib import Path
        Path(filepath).parent.mkdir(exist_ok=True, parents=True)
        
        model_data = {
            'model': self.model,
            'params': self.params,
            'feature_importance': self.feature_importance,
            'explainer': self.explainer
        }
        
        joblib.dump(model_data, filepath)
        print(f"✅ Modelo guardado: {filepath}")
    
    def load_model(self, filepath: str = '../models/lightgbm_credit_model.pkl'):
        """
        Carga modelo guardado.
        
        Args:
            filepath: Ruta del modelo
        """
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.params = model_data['params']
        self.feature_importance = model_data.get('feature_importance')
        self.explainer = model_data.get('explainer')
        print(f"✅ Modelo cargado: {filepath}")


# Ejemplo de uso
if __name__ == "__main__":
    # Cargar datos procesados (asume que ya existen)
    print("Ejemplo de uso de CreditScoringLGBM")
    
    # Parámetros custom
    custom_params = {
        'num_leaves': 63,
        'learning_rate': 0.03,
        'scale_pos_weight': 4.0
    }
    
    # Crear modelo
    model = CreditScoringLGBM(params=custom_params)
    
    # Entrenar (requiere datos)
    # model.train(X_train, y_train, X_val, y_val)
    
    # Evaluar
    # model.evaluate(X_test, y_test)
    
    # SHAP
    # model.explain_with_shap(X_train)
    # model.plot_shap_summary(X_test)
    
    # Guardar
    # model.save_model()
    
    print("\n✅ Ejemplo completado")
