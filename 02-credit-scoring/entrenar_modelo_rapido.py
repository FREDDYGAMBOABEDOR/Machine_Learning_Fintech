"""
Script de Entrenamiento Rápido - Credit Scoring Model

Este script entrena un modelo LightGBM con datos sintéticos
para que puedas empezar a usar la API INMEDIATAMENTE.

Uso:
    python entrenar_modelo_rapido.py

Tiempo: ~5 minutos

Autor: [Tu Nombre]
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Agregar src al path
sys.path.append('.')

from src.utils.preprocessing import CreditScoringPreprocessor
from src.models.lightgbm_model import CreditScoringLGBM


def print_separator(title=""):
    """Imprime separador visual."""
    print("\n" + "="*70)
    if title:
        print(f"  {title}")
        print("="*70)
    else:
        print("="*70)


def generar_datos_sinteticos(n_samples=50000):
    """
    Genera datos sintéticos realistas de préstamos.
    
    Args:
        n_samples: Número de préstamos a generar
        
    Returns:
        DataFrame con datos sintéticos
    """
    print_separator("GENERANDO DATOS SINTÉTICOS")
    
    np.random.seed(42)
    
    print(f"📊 Generando {n_samples:,} préstamos sintéticos...")
    
    # Generar datos
    df = pd.DataFrame({
        # Monto del préstamo
        'loan_amnt': np.random.uniform(1000, 40000, n_samples),
        'funded_amnt': np.random.uniform(1000, 40000, n_samples),
        
        # Tasas e instalments
        'int_rate': np.random.uniform(5, 25, n_samples).astype(str) + '%',
        'installment': np.random.uniform(50, 1500, n_samples),
        
        # Grade (calificación de riesgo)
        'grade': np.random.choice(
            ['A', 'B', 'C', 'D', 'E', 'F', 'G'], 
            n_samples, 
            p=[0.15, 0.20, 0.25, 0.20, 0.10, 0.07, 0.03]
        ),
        'sub_grade': np.random.choice(['A1', 'B2', 'C3', 'D4', 'E5'], n_samples),
        
        # Empleo
        'emp_length': np.random.choice(
            ['< 1 year', '1 year', '3 years', '5 years', '10+ years'], 
            n_samples
        ),
        
        # Ingresos (distribución log-normal, realista)
        'annual_inc': np.random.lognormal(10.8, 0.6, n_samples),
        
        # DTI (Debt-to-Income)
        'dti': np.random.uniform(0, 40, n_samples),
        
        # FICO Score
        'fico_range_low': np.random.randint(600, 780, n_samples),
        'fico_range_high': np.random.randint(620, 800, n_samples),
        
        # Crédito revolvente
        'revol_bal': np.random.uniform(0, 50000, n_samples),
        'revol_util': np.random.uniform(0, 100, n_samples).astype(str) + '%',
        
        # Status del préstamo (target)
        'loan_status': np.random.choice(
            ['Fully Paid', 'Charged Off'], 
            n_samples, 
            p=[0.80, 0.20]  # 20% default rate
        ),
        
        # Fechas
        'issue_d': pd.date_range('2015-01-01', periods=n_samples, freq='H'),
        'earliest_cr_line': pd.date_range('2000-01-01', periods=n_samples, freq='H')
    })
    
    # Asegurar que fico_high > fico_low
    df.loc[df['fico_range_high'] < df['fico_range_low'], 'fico_range_high'] = \
        df['fico_range_low'] + 20
    
    print(f"✅ Datos generados: {len(df):,} filas")
    print(f"   Default rate: {(df['loan_status']=='Charged Off').mean():.1%}")
    
    return df


def main():
    """Función principal."""
    print_separator("ENTRENAMIENTO RÁPIDO - CREDIT SCORING MODEL")
    print("⚠️  Usando datos SINTÉTICOS (para testing)")
    print("💡 Para producción: usa dataset real de Lending Club")
    
    # 1. Generar datos
    df = generar_datos_sinteticos(n_samples=50000)
    
    # 2. Preprocesar
    print_separator("PREPROCESAMIENTO")
    print("🔧 Ejecutando pipeline de preprocesamiento...")
    
    prep = CreditScoringPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = prep.full_pipeline(df)
    
    print(f"\n✅ Preprocesamiento completado")
    print(f"   Train: {X_train.shape[0]:,} muestras")
    print(f"   Val:   {X_val.shape[0]:,} muestras")
    print(f"   Test:  {X_test.shape[0]:,} muestras")
    print(f"   Features: {X_train.shape[1]}")
    
    # 3. Entrenar modelo
    print_separator("ENTRENAMIENTO DEL MODELO")
    print("🚀 Iniciando entrenamiento de LightGBM...")
    
    model = CreditScoringLGBM(
        params={
            'num_leaves': 31,
            'learning_rate': 0.05,
            'scale_pos_weight': 4.0,
            'min_child_samples': 20
        }
    )
    
    evals_result = model.train(
        X_train, y_train,
        X_val, y_val,
        num_boost_round=200,
        early_stopping_rounds=30
    )
    
    print("\n✅ Entrenamiento completado")
    
    # 4. Evaluar
    print_separator("EVALUACIÓN")
    
    metrics = model.evaluate(X_test, y_test, dataset_name="Test")
    
    # 5. SHAP
    print_separator("CREANDO SHAP EXPLAINER")
    print("🔍 Generando explicabilidad...")
    
    model.explain_with_shap(X_train, n_samples=100)
    
    print("✅ SHAP explainer creado")
    
    # 6. GUARDAR MODELOS
    print_separator("GUARDANDO MODELOS")
    
    # Crear carpeta models si no existe
    Path('models').mkdir(exist_ok=True)
    
    model_path = 'models/lightgbm_credit_model.pkl'
    prep_path = 'models/credit_preprocessor.pkl'
    
    print(f"💾 Guardando modelo en: {model_path}")
    model.save_model(model_path)
    
    print(f"💾 Guardando preprocessor en: {prep_path}")
    prep.save_preprocessor(prep_path)
    
    # Verificar
    import os
    if os.path.exists(model_path) and os.path.exists(prep_path):
        model_size = os.path.getsize(model_path) / 1024 / 1024
        prep_size = os.path.getsize(prep_path) / 1024 / 1024
        
        print(f"\n✅ Modelos guardados exitosamente:")
        print(f"   📦 {model_path} ({model_size:.1f} MB)")
        print(f"   📦 {prep_path} ({prep_size:.1f} MB)")
    else:
        print("\n❌ Error guardando modelos")
        return
    
    # RESUMEN FINAL
    print_separator("RESUMEN")
    print("✅ Modelo entrenado con datos sintéticos")
    print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"   F1-Score: {metrics['f1_score']:.4f}")
    print(f"\n✅ Modelos guardados en: models/")
    print(f"\n✅ SHAP explainer incluido")
    
    print("\n" + "="*70)
    print("🚀 PRÓXIMO PASO: Iniciar la API")
    print("="*70)
    print("\nEjecuta en tu terminal:")
    print("   uvicorn src.api.main:app --reload")
    print("\nLuego abre: http://localhost:8000/docs")
    print("="*70 + "\n")
    
    print("⚠️  NOTA: Este modelo usa datos sintéticos.")
    print("   Para producción, entrena con el dataset real de Lending Club.")
    print("   Ver: notebooks/02_train_model.ipynb")
    print()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nPosibles soluciones:")
        print("1. Asegúrate de estar en la carpeta: 02-credit-scoring/")
        print("2. Verifica que las dependencias estén instaladas:")
        print("   pip install -r requirements.txt")
        print("3. Revisa que existan las carpetas src/utils/ y src/models/")
        import traceback
        traceback.print_exc()
