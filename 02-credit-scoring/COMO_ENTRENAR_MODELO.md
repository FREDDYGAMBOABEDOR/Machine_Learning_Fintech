# 🎯 GUÍA RÁPIDA: Crear y Guardar el Modelo

## ⚡ Opción 1: RÁPIDO (5 minutos) - Sin Dataset Real

Si NO tienes el dataset de Lending Club, usa este script:

```bash
cd ~/Escritorio/proyecto_ia_jup/fintech-ml-bootcamp/02-credit-scoring
python entrenar_modelo_rapido.py
```

---

## 📊 Opción 2: COMPLETO (30 min) - Con Dataset Real

### Paso 1: Descargar Dataset (Solo primera vez)

```bash
# Instalar Kaggle CLI
pip install kaggle

# Configurar credenciales (crear en kaggle.com/settings)
mkdir -p ~/.kaggle
# Copiar tu kaggle.json a ~/.kaggle/

# Descargar dataset (500MB)
cd ~/Escritorio/proyecto_ia_jup/fintech-ml-bootcamp/02-credit-scoring
kaggle datasets download -d wordsforthewise/lending-club
unzip lending-club.zip -d data/raw/
```

### Paso 2: Abrir Jupyter

```bash
jupyter notebook
```

### Paso 3: Ejecutar Notebook

Abre: `notebooks/02_train_model.ipynb`

**Ejecuta TODAS las celdas en orden** (Run All)

---

## 🚀 Opción 3: SCRIPT DIRECTO (Código Python)

Crea un archivo `entrenar_modelo_rapido.py`:

```python
import pandas as pd
import numpy as np
from src.utils.preprocessing import CreditScoringPreprocessor
from src.models.lightgbm_model import CreditScoringLGBM

print("="*70)
print("ENTRENANDO MODELO DE CREDIT SCORING")
print("="*70)

# 1. GENERAR DATOS SINTÉTICOS (si no tienes dataset real)
print("\n📊 Generando datos sintéticos...")
np.random.seed(42)
n = 50000

df = pd.DataFrame({
    'loan_amnt': np.random.uniform(1000, 40000, n),
    'funded_amnt': np.random.uniform(1000, 40000, n),
    'int_rate': np.random.uniform(5, 25, n).astype(str) + '%',
    'installment': np.random.uniform(50, 1500, n),
    'grade': np.random.choice(['A','B','C','D','E','F','G'], n, p=[0.15,0.20,0.25,0.20,0.10,0.07,0.03]),
    'sub_grade': np.random.choice(['A1','B2','C3','D4','E5'], n),
    'emp_length': np.random.choice(['< 1 year','3 years','5 years','10+ years'], n),
    'annual_inc': np.random.lognormal(10.8, 0.6, n),
    'dti': np.random.uniform(0, 40, n),
    'fico_range_low': np.random.randint(600, 780, n),
    'fico_range_high': np.random.randint(620, 800, n),
    'revol_bal': np.random.uniform(0, 50000, n),
    'revol_util': np.random.uniform(0, 100, n).astype(str) + '%',
    'loan_status': np.random.choice(['Fully Paid','Charged Off'], n, p=[0.8, 0.2]),
    'issue_d': pd.date_range('2015-01-01', periods=n, freq='H'),
    'earliest_cr_line': pd.date_range('2000-01-01', periods=n, freq='H')
})

print(f"✅ Datos generados: {len(df):,} filas")

# 2. PREPROCESAR
print("\n🔧 Preprocesando datos...")
prep = CreditScoringPreprocessor()
X_train, X_val, X_test, y_train, y_val, y_test = prep.full_pipeline(df)

# 3. ENTRENAR MODELO
print("\n🚀 Entrenando modelo LightGBM...")
model = CreditScoringLGBM(params={
    'num_leaves': 31,
    'learning_rate': 0.05,
    'scale_pos_weight': 4.0
})

model.train(X_train, y_train, X_val, y_val, num_boost_round=200, early_stopping_rounds=30)

# 4. EVALUAR
print("\n📊 Evaluando modelo...")
metrics = model.evaluate(X_test, y_test)

# 5. CREAR SHAP EXPLAINER
print("\n🔍 Creando SHAP explainer...")
model.explain_with_shap(X_train, n_samples=100)

# 6. GUARDAR MODELOS ⭐
print("\n💾 Guardando modelos...")
model.save_model('models/lightgbm_credit_model.pkl')
prep.save_preprocessor('models/credit_preprocessor.pkl')

print("\n" + "="*70)
print("✅ ¡COMPLETADO!")
print("="*70)
print("Modelos guardados en:")
print("  - models/lightgbm_credit_model.pkl")
print("  - models/credit_preprocessor.pkl")
print("\n🚀 Ahora puedes ejecutar la API:")
print("   uvicorn src.api.main:app --reload")
print("="*70)
```

**Ejecutar:**
```bash
python entrenar_modelo_rapido.py
```

---

## 📁 ¿Dónde se guardan los modelos?

```
02-credit-scoring/
├── models/                              ← Aquí se guardan
│   ├── lightgbm_credit_model.pkl       ← Tu modelo
│   └── credit_preprocessor.pkl         ← Preprocessor
```

---

## ✅ Verificar que se guardó

```python
import os

# Verificar
if os.path.exists('models/lightgbm_credit_model.pkl'):
    size = os.path.getsize('models/lightgbm_credit_model.pkl') / 1024 / 1024
    print(f"✅ Modelo guardado ({size:.1f} MB)")
else:
    print("❌ Modelo NO guardado")
```

---

## 🎯 Resumen de Opciones

| Opción | Tiempo | Dataset | Resultado |
|--------|--------|---------|-----------|
| **Script Rápido** | 5 min | Sintético | Modelo funcional para testing |
| **Notebook Completo** | 30 min | Real (Lending Club) | Modelo production-ready |
| **Jupyter + 100k filas** | 10 min | Real (subset) | Balance calidad/velocidad |

---

## 💡 Mi Recomendación

**AHORA (para aprender):**
```bash
# Crea el script entrenar_modelo_rapido.py
# Ejecuta:
python entrenar_modelo_rapido.py
```

**DESPUÉS (para portfolio):**
- Descarga dataset real de Lending Club
- Entrena con todas las filas (2.2M)
- Mejores métricas para mostrar

---

## ❓ Preguntas Frecuentes

**P: ¿Por qué no funciona `def save_model()`?**
R: Porque primero necesitas ENTRENAR el modelo. Ejecuta alguna de las opciones arriba.

**P: ¿Cuánto espacio ocupa el modelo?**
R: ~5-50 MB dependiendo del dataset usado.

**P: ¿Los datos sintéticos funcionan en producción?**
R: NO. Solo para testing/aprendizaje. Usa datos reales para producción.

**P: ¿Puedo usar el modelo guardado en otra computadora?**
R: Sí, copia los archivos .pkl a la carpeta `models/` en la otra máquina.

---

## 🚀 Siguiente Paso

Después de entrenar y guardar el modelo:

```bash
# Iniciar API con modelo REAL
cd ~/Escritorio/proyecto_ia_jup/fintech-ml-bootcamp/02-credit-scoring
uvicorn src.api.main:app --reload
```

¡La API usará tu modelo entrenado en lugar del mock! 🎉
