# 🚀 GUÍA DE INICIO RÁPIDO - Proyecto 2: Credit Scoring

## ✅ PASO 1: Configurar Entorno (5 minutos)

```bash
# 1. Navegar al proyecto
cd 02-credit-scoring

# 2. Activar entorno (reutilizar del Proyecto 1)
conda activate fraud-detection

# 3. Instalar dependencias adicionales
pip install -r requirements.txt

# Verificar instalación
python -c "import shap, lightgbm, fairlearn; print('✅ Todo instalado')"
```

---

## 📥 PASO 2: Descargar Dataset (10 minutos)

### Opción A: Lending Club (RECOMENDADO - Dataset completo)
```bash
# 1. Instalar/configurar Kaggle API (si no lo hiciste en Proyecto 1)
pip install kaggle
# Coloca kaggle.json en ~/.kaggle/

# 2. Descargar dataset (⚠️ ~500MB)
kaggle datasets download -d wordsforthewise/lending-club
unzip lending-club.zip -d data/raw/

# 3. Verificar
ls -lh data/raw/
# Deberías ver: accepted_2007_to_2018Q4.csv (~500MB)
```

### Opción B: German Credit (Alternativa rápida - 1,000 registros)
```bash
# Dataset más pequeño para pruebas rápidas
wget https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data \
     -O data/raw/german_credit.data

# Nota: Requiere procesamiento adicional (sin headers)
```

**💡 Recomendación:** Usa Lending Club para experiencia completa y realista.

---

## 🎯 PASO 3: Abrir Notebook de EDA (2 minutos)

```bash
# Iniciar Jupyter
jupyter notebook

# Abrir:
# notebooks/01_data_exploration.ipynb
```

---

## 📊 PASO 4: Primeros Pasos con el Dataset (30 minutos)

### Script de Exploración Rápida

Puedes ejecutar este script para un overview rápido:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar datos
df = pd.read_csv('data/raw/accepted_2007_to_2018Q4.csv', low_memory=False)

print(f"✅ Dataset cargado: {df.shape[0]:,} filas, {df.shape[1]} columnas")

# Vista general
print("\n📊 Primeras filas:")
print(df.head())

print("\n📋 Tipos de datos:")
print(df.dtypes.value_counts())

print("\n❓ Missing data (top 10):")
missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
print(missing.head(10))

print("\n💳 Distribución de loan_status:")
print(df['loan_status'].value_counts())

# Visualización básica
plt.figure(figsize=(12, 5))
df['loan_status'].value_counts().plot(kind='bar')
plt.title('Distribución de Loan Status')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

print("\n✅ Exploración inicial completada!")
print("\n👉 Siguiente paso: Abre el notebook 01_data_exploration.ipynb")
```

---

## 🏃 INICIO RÁPIDO ALTERNATIVO (Solo código)

Si prefieres ir directo al código:

```python
import pandas as pd
import numpy as np

# 1. Cargar datos
df = pd.read_csv('data/raw/accepted_2007_to_2018Q4.csv', low_memory=False)

# 2. Definir target
def categorize_loan_status(status):
    good = ['Fully Paid', 'Current']
    bad = ['Charged Off', 'Default', 'Late (31-120 days)']
    
    if status in good:
        return 0
    elif status in bad:
        return 1
    else:
        return np.nan

df['target'] = df['loan_status'].apply(categorize_loan_status)
df = df.dropna(subset=['target'])

print(f"✅ Target creado")
print(f"   Default rate: {df['target'].mean():.2%}")
print(f"   Good loans: {(df['target']==0).sum():,}")
print(f"   Bad loans: {(df['target']==1).sum():,}")

# 3. Features básicas
print("\n📊 Features clave:")
print(f"   Loan Amount: ${df['loan_amnt'].mean():,.0f} promedio")
print(f"   Interest Rate: {df['int_rate'].str.rstrip('%').astype(float).mean():.2f}%")
print(f"   DTI: {df['dti'].mean():.1f}% promedio")

# 4. Missing data
print("\n❓ Columnas con >50% missing:")
high_missing = (df.isnull().sum() / len(df) > 0.5).sum()
print(f"   {high_missing} columnas tienen >50% datos faltantes")

print("\n✅ Setup completado! Listo para feature engineering.")
```

---

## 📋 CHECKLIST DE HOY (Semana 4, Día 1)

- [ ] ✅ Entorno configurado
- [ ] ✅ Dataset descargado (~2.2M préstamos)
- [ ] ✅ Jupyter iniciado
- [ ] ✅ Target definido (Good vs Bad loans)
- [ ] ✅ Default rate calculado (~18-22%)
- [ ] ✅ Exploración inicial completada
- [ ] ✅ Features clave identificadas (FICO, DTI, Grade)
- [ ] ✅ Missing data analizado

---

## 🗓️ OBJETIVOS DE LA SEMANA 4

### Día 1-2 (HOY y mañana): ✅ EDA
- [x] Setup
- [ ] Analizar distribución de default
- [ ] Explorar features clave (FICO, DTI, Amount, Grade)
- [ ] Visualizaciones
- [ ] Análisis de missing data

### Día 3-4: Feature Engineering
- [ ] Ratios financieros (loan-to-income, etc.)
- [ ] Encoding categóricas (grade, purpose, home_ownership)
- [ ] Features temporales
- [ ] Binning de continuas
- [ ] Interacciones

### Día 5-7: Preparación para Modelado
- [ ] Pipeline de preprocessing
- [ ] Feature selection
- [ ] Split train/val/test
- [ ] Documentar decisiones

---

## 🔧 SOLUCIÓN DE PROBLEMAS

### Error: "Dataset too large"
```python
# Cargar primeras 100k filas para testing
df = pd.read_csv('data/raw/accepted_2007_to_2018Q4.csv', 
                 nrows=100000, low_memory=False)
```

### Error: "Kaggle API not working"
```bash
# Verificar configuración
cat ~/.kaggle/kaggle.json

# Permisos correctos
chmod 600 ~/.kaggle/kaggle.json

# Reinstalar
pip install --upgrade kaggle
```

### Jupyter lento
```bash
# Usar puerto diferente
jupyter notebook --port=8889

# O jupyterlab (más moderno)
pip install jupyterlab
jupyter lab
```

### Memoria insuficiente
```python
# Leer por chunks
chunks = []
for chunk in pd.read_csv('data/raw/accepted_2007_to_2018Q4.csv', 
                         chunksize=100000, low_memory=False):
    # Filtrar solo lo necesario
    chunk = chunk[chunk['loan_status'].notna()]
    chunks.append(chunk)
    
df = pd.concat(chunks, ignore_index=True)
```

---

## 🎯 DIFERENCIAS CON PROYECTO 1

Ya dominaste fraud detection. Credit scoring es diferente:

| Aspecto | Fraud Detection | Credit Scoring |
|---------|----------------|----------------|
| **Target** | Transacción fraudulenta | Default en 12-36 meses |
| **Horizonte** | Inmediato | Futuro |
| **Interpretabilidad** | Nice to have | **CRÍTICA** |
| **Fairness** | Importante | **REGULADO** |
| **Nuevas técnicas** | - | SHAP, Fairness analysis |

**Nuevas habilidades:**
- ✅ SHAP values
- ✅ Fairness metrics (Disparate Impact)
- ✅ Regulaciones financieras (ECOA, FCRA)
- ✅ Feature engineering financiero
- ✅ Probability calibration

---

## 📚 RECURSOS ÚTILES

**Documentación:**
- SHAP: https://shap.readthedocs.io/
- Fairlearn: https://fairlearn.org/
- LightGBM: https://lightgbm.readthedocs.io/

**Papers:**
- "Fairness in Credit Scoring" - Kozodoi et al.
- "Explainable AI for Finance" - Bussmann et al.

**Regulaciones:**
- ECOA: https://www.consumerfinance.gov/
- Regulation B: Fair lending requirements

---

## 💡 TIPS PARA HOY

1. **No te abrumes** - Dataset grande (2.2M filas), es normal
2. **Enfócate en lo importante** - No todas las 150 columnas son útiles
3. **Documenta assumptions** - Por qué definiste default así
4. **Visualiza siempre** - Las gráficas revelan insights
5. **Piensa en fairness** - Desde el inicio, no al final

---

## 🚀 SIGUIENTE PASO

Una vez completado el EDA básico:
- Lee `docs/SPRINT_1.md` para guía detallada día por día
- Continúa con feature engineering (Día 3-4)
- Prepárate para SHAP y fairness (Semana 5)

---

## 📞 ¿NECESITAS MÁS AYUDA?

- Revisa `README.md` para overview completo
- `docs/SPRINT_1.md` tiene paso a paso detallado
- `docs/INTERVIEW_PREP.md` para contexto de negocio
- Google y Stack Overflow para errores específicos

---

**¡Tiempo estimado para completar setup: 30-45 minutos**

**¡A construir un sistema de credit scoring ético y efectivo! 💪**
