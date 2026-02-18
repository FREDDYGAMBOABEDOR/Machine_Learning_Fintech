# 📅 Sprint 1: EDA + Feature Engineering (Semana 4)

## 🎯 Objetivos del Sprint
- Entender el problema de credit scoring y riesgo de default
- Analizar distribución de variables financieras
- Investigar datos faltantes y outliers
- Crear features financieras predictivas
- Preparar dataset para modelado

---

## Día 1-2: Exploración y Entendimiento del Negocio

### ✅ Checklist de Tareas

#### Setup del Entorno
```bash
# 1. Activar entorno
conda activate fraud-detection  # Reutilizar del Proyecto 1
# O crear nuevo: conda create -n credit-scoring python=3.9

# 2. Navegar al proyecto
cd 02-credit-scoring

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Descargar dataset
# Opción A: Lending Club (grande, completo)
kaggle datasets download -d wordsforthewise/lending-club
unzip lending-club.zip -d data/raw/

# Opción B: German Credit (pequeño, rápido para testing)
# wget https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data
```

### 🔍 Entender el Problema de Negocio

**¿Qué es Credit Scoring?**
Sistema que predice la probabilidad de que un solicitante de préstamo:
- ✅ Pague completamente (Fully Paid)
- ❌ Entre en default (Charged Off, Default)

**Decisión de negocio:**
```python
if credit_score > threshold:
    aprobar_prestamo()
    # Ganancia potencial: intereses - costo de capital
else:
    rechazar_prestamo()
    # Costo: oportunidad perdida
```

**Trade-offs:**
- **Aprobar todo:** Muchos defaults, pérdidas $$
- **Rechazar todo:** Sin defaults, pero sin revenue
- **Optimal:** Balancear riesgo y crecimiento

### 📊 Exploración Inicial de Datos

**Archivo:** `notebooks/01_data_exploration.ipynb`

#### Código Inicial:
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuración
pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)

# Cargar datos (Lending Club)
data_path = Path('../data/raw/accepted_2007_to_2018Q4.csv')
df = pd.read_csv(data_path, low_memory=False)

print(f"Shape: {df.shape}")
print(f"\nColumnas: {df.shape[1]}")
df.head()
```

#### Preguntas Clave a Responder:
1. ¿Cuántos préstamos hay en total?
2. ¿Cuál es la tasa de default?
3. ¿Qué features están disponibles?
4. ¿Hay datos faltantes? ¿Cuántos?
5. ¿Cuál es el rango de montos de préstamo?
6. ¿Cómo se distribuyen los FICO scores?

#### Análisis de Target Variable

```python
# Definir target: loan_status
# Simplificar a binario: Good (0) vs Bad (1)

def categorize_loan_status(status):
    """
    Categoriza loan_status en Good (0) o Bad (1)
    """
    good_statuses = [
        'Fully Paid', 
        'Current',  # Podría excluirse si solo queremos históricos
        'In Grace Period'
    ]
    
    bad_statuses = [
        'Charged Off',
        'Default',
        'Late (31-120 days)',
        'Late (16-30 days)'  # Opcional
    ]
    
    if status in good_statuses:
        return 0  # Good
    elif status in bad_statuses:
        return 1  # Bad
    else:
        return np.nan  # Excluir (ej: 'Issued', muy reciente)

# Aplicar
df['target'] = df['loan_status'].apply(categorize_loan_status)

# Eliminar préstamos sin target definido
df = df.dropna(subset=['target'])

# Distribución
print("Distribución de Target:")
print(df['target'].value_counts(normalize=True))
```

**Output esperado:**
```
0 (Good): 79-82%
1 (Bad):  18-21%
```

#### Visualización de Default Rate

```python
# Count plot
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Counts
df['target'].value_counts().plot(kind='bar', ax=axes[0], color=['green', 'red'])
axes[0].set_title('Distribución de Préstamos', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Target (0=Good, 1=Bad)')
axes[0].set_ylabel('Número de Préstamos')
axes[0].set_xticklabels(['Good', 'Bad'], rotation=0)

# Percentages
df['target'].value_counts(normalize=True).plot(kind='bar', ax=axes[1], 
                                                color=['green', 'red'])
axes[1].set_title('Proporción de Préstamos', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Target')
axes[1].set_ylabel('Proporción')
axes[1].set_xticklabels(['Good', 'Bad'], rotation=0)

plt.tight_layout()
plt.show()

print(f"\n💡 Default Rate: {df['target'].mean():.2%}")
```

---

## Día 3-4: Análisis de Features Clave

### 📊 Features Financieras Importantes

#### 1. Loan Amount (Monto del Préstamo)
```python
# Estadísticas por target
print("Loan Amount por Target:")
print(df.groupby('target')['loan_amnt'].describe())

# Visualización
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Histograma
df[df['target']==0]['loan_amnt'].hist(bins=50, alpha=0.7, 
                                       label='Good', ax=axes[0], color='green')
df[df['target']==1]['loan_amnt'].hist(bins=50, alpha=0.7, 
                                       label='Bad', ax=axes[0], color='red')
axes[0].set_title('Distribución de Loan Amount')
axes[0].set_xlabel('Loan Amount ($)')
axes[0].legend()

# Boxplot
df.boxplot(column='loan_amnt', by='target', ax=axes[1])
axes[1].set_title('Loan Amount por Target')
axes[1].set_xlabel('Target')
axes[1].set_ylabel('Loan Amount ($)')

plt.tight_layout()
plt.show()
```

#### 2. Interest Rate (Tasa de Interés)
```python
# Limpiar: remover '%' y convertir a float
df['int_rate_clean'] = df['int_rate'].str.rstrip('%').astype('float')

# Análisis
print(f"\nMean Interest Rate por Target:")
print(df.groupby('target')['int_rate_clean'].mean())

# Visualización: KDE plot
plt.figure(figsize=(12, 6))
df[df['target']==0]['int_rate_clean'].plot(kind='density', 
                                             label='Good', color='green', linewidth=2)
df[df['target']==1]['int_rate_clean'].plot(kind='density', 
                                             label='Bad', color='red', linewidth=2)
plt.title('Distribución de Interest Rate', fontweight='bold', fontsize=14)
plt.xlabel('Interest Rate (%)')
plt.ylabel('Density')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Insight esperado: Bad loans tienen mayor interest rate (mayor riesgo)
```

#### 3. DTI (Debt-to-Income Ratio)
```python
# DTI: ratio de deudas totales / ingresos
# Valores altos = mayor riesgo

print("\nDTI Statistics por Target:")
print(df.groupby('target')['dti'].describe())

# Boxplot
plt.figure(figsize=(10, 6))
df.boxplot(column='dti', by='target')
plt.title('DTI por Target', fontweight='bold')
plt.suptitle('')  # Remover título automático
plt.ylabel('DTI (%)')
plt.xlabel('Target (0=Good, 1=Bad)')
plt.show()

# Insight esperado: Bad loans tienen DTI ligeramente mayor
```

#### 4. FICO Score (Rango de Credit Score)
```python
# Lending Club provee fico_range_low y fico_range_high
# Tomar promedio
df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2

print("\nFICO Score por Target:")
print(df.groupby('target')['fico_score'].describe())

# Visualización
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Histograma
df[df['target']==0]['fico_score'].hist(bins=30, alpha=0.7, 
                                         label='Good', ax=axes[0], color='green')
df[df['target']==1]['fico_score'].hist(bins=30, alpha=0.7, 
                                         label='Bad', ax=axes[0], color='red')
axes[0].set_title('Distribución de FICO Score', fontweight='bold')
axes[0].set_xlabel('FICO Score')
axes[0].legend()

# Violin plot
import seaborn as sns
sns.violinplot(data=df, x='target', y='fico_score', ax=axes[1])
axes[1].set_title('FICO Score por Target', fontweight='bold')
axes[1].set_xlabel('Target (0=Good, 1=Bad)')

plt.tight_layout()
plt.show()

# Insight esperado: Good loans tienen FICO scores más altos
```

#### 5. Employment Length
```python
# Limpiar emp_length
def clean_emp_length(emp):
    """
    Convierte emp_length a años numéricos
    '10+ years' -> 10
    '< 1 year' -> 0.5
    """
    if pd.isna(emp):
        return np.nan
    elif emp == '10+ years':
        return 10
    elif emp == '< 1 year':
        return 0.5
    else:
        # Extraer número: '3 years' -> 3
        return float(emp.split()[0])

df['emp_length_years'] = df['emp_length'].apply(clean_emp_length)

# Análisis
print("\nEmployment Length por Target:")
print(df.groupby('target')['emp_length_years'].describe())

# Boxplot
plt.figure(figsize=(10, 6))
df.boxplot(column='emp_length_years', by='target')
plt.title('Employment Length por Target', fontweight='bold')
plt.suptitle('')
plt.ylabel('Years')
plt.xlabel('Target')
plt.show()
```

### 🔍 Análisis de Missing Data

```python
# Calcular porcentaje de missing
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Column': missing_pct.index,
    'Missing_Percentage': missing_pct.values
}).sort_values('Missing_Percentage', ascending=False)

# Top 20 columnas con más missing
print("Top 20 columnas con más datos faltantes:")
print(missing_df.head(20))

# Visualización
plt.figure(figsize=(12, 8))
missing_df.head(20).plot(kind='barh', x='Column', y='Missing_Percentage', 
                         color='coral', legend=False)
plt.title('Top 20 Features con Missing Data', fontweight='bold', fontsize=14)
plt.xlabel('Percentage Missing (%)')
plt.ylabel('Feature')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

# Decisión: Eliminar columnas con >50% missing (o threshold que definas)
high_missing_cols = missing_df[missing_df['Missing_Percentage'] > 50]['Column'].tolist()
print(f"\n🗑️ Columnas a eliminar (>50% missing): {len(high_missing_cols)}")
```

---

## Día 5-7: Feature Engineering Financiero

### 🔧 Creación de Features

#### 1. Ratios Financieros
```python
# DTI ya existe, pero crear otras ratios

# Utilization ratio (si no existe)
# funded_amnt / annual_inc
df['loan_to_income'] = df['funded_amnt'] / df['annual_inc']

# Installment to income
df['installment_to_income'] = (df['installment'] * 12) / df['annual_inc']

# Revolving utilization (ya existe 'revol_util' pero limpiar)
df['revol_util_clean'] = df['revol_util'].str.rstrip('%').astype('float') if df['revol_util'].dtype == 'object' else df['revol_util']
```

#### 2. Features Categóricas
```python
# Grade: A, B, C, D, E, F, G (riesgo crediticio de Lending Club)
# Convertir a numérico
grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
df['grade_numeric'] = df['grade'].map(grade_map)

# Sub_grade: A1, A2, ..., G5 (más granular)
def subgrade_to_numeric(subgrade):
    """A1 -> 1, A2 -> 2, ..., G5 -> 35"""
    if pd.isna(subgrade):
        return np.nan
    letter = subgrade[0]
    number = int(subgrade[1])
    base = (ord(letter) - ord('A')) * 5
    return base + number

df['subgrade_numeric'] = df['sub_grade'].apply(subgrade_to_numeric)

# Home ownership: ONE-HOT encoding
df = pd.get_dummies(df, columns=['home_ownership'], prefix='home', drop_first=True)

# Loan purpose: ONE-HOT encoding
df = pd.get_dummies(df, columns=['purpose'], prefix='purpose', drop_first=True)
```

#### 3. Features Temporales
```python
# Si dataset tiene fechas
df['issue_d'] = pd.to_datetime(df['issue_d'])

# Año y mes de emisión
df['issue_year'] = df['issue_d'].dt.year
df['issue_month'] = df['issue_d'].dt.month

# Días desde earliest_cr_line (antigüedad de crédito)
df['earliest_cr_line'] = pd.to_datetime(df['earliest_cr_line'])
df['credit_history_days'] = (df['issue_d'] - df['earliest_cr_line']).dt.days
df['credit_history_years'] = df['credit_history_days'] / 365.25
```

#### 4. Binning de Variables Continuas
```python
# Binning de loan_amnt
df['loan_amnt_bin'] = pd.cut(df['loan_amnt'], 
                               bins=[0, 5000, 10000, 20000, 35000],
                               labels=['very_small', 'small', 'medium', 'large'])

# Binning de annual_inc
df['income_bin'] = pd.cut(df['annual_inc'],
                          bins=[0, 40000, 70000, 100000, np.inf],
                          labels=['low', 'medium', 'high', 'very_high'])

# Binning de DTI
df['dti_bin'] = pd.cut(df['dti'],
                       bins=[0, 10, 20, 30, np.inf],
                       labels=['low_risk', 'medium_risk', 'high_risk', 'very_high_risk'])
```

#### 5. Interacciones de Features
```python
# Interacciones que pueden ser predictivas

# Grade * Loan Amount (préstamos grandes con mal grade = alto riesgo)
df['grade_x_loan'] = df['grade_numeric'] * df['loan_amnt']

# DTI * Loan to Income
df['dti_x_loan_to_income'] = df['dti'] * df['loan_to_income']

# FICO * Revolving Utilization
df['fico_x_revol_util'] = df['fico_score'] * df['revol_util_clean']
```

### 💾 Pipeline de Preprocesamiento Completo

```python
# Crear función reutilizable
def preprocess_lending_club_data(df):
    """
    Pipeline completo de preprocesamiento
    """
    df = df.copy()
    
    # 1. Target
    df['target'] = df['loan_status'].apply(categorize_loan_status)
    df = df.dropna(subset=['target'])
    
    # 2. Limpiar features
    df['int_rate_clean'] = df['int_rate'].str.rstrip('%').astype('float')
    df['emp_length_years'] = df['emp_length'].apply(clean_emp_length)
    df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2
    
    # 3. Ratios financieros
    df['loan_to_income'] = df['funded_amnt'] / df['annual_inc']
    df['installment_to_income'] = (df['installment'] * 12) / df['annual_inc']
    
    # 4. Features categóricas
    df['grade_numeric'] = df['grade'].map(grade_map)
    df['subgrade_numeric'] = df['sub_grade'].apply(subgrade_to_numeric)
    
    # 5. Temporales
    df['issue_d'] = pd.to_datetime(df['issue_d'])
    df['earliest_cr_line'] = pd.to_datetime(df['earliest_cr_line'])
    df['credit_history_years'] = (df['issue_d'] - df['earliest_cr_line']).dt.days / 365.25
    df['issue_year'] = df['issue_d'].dt.year
    
    # 6. Eliminar columnas irrelevantes
    cols_to_drop = ['id', 'member_id', 'url', 'desc', 'title', 
                    'zip_code', 'addr_state']  # Añadir más según análisis
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
    
    return df

# Aplicar
df_processed = preprocess_lending_club_data(df)
```

### 📊 Feature Selection

```python
# Correlación con target
numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
numeric_features.remove('target')

correlations = df_processed[numeric_features + ['target']].corr()['target'].drop('target')
correlations_sorted = correlations.abs().sort_values(ascending=False)

print("Top 15 Features correlacionadas con Default:")
print(correlations_sorted.head(15))

# Visualización
plt.figure(figsize=(10, 8))
correlations_sorted.head(20).plot(kind='barh', color='steelblue')
plt.title('Top 20 Features - Correlación con Default', fontweight='bold', fontsize=14)
plt.xlabel('Absolute Correlation')
plt.ylabel('Feature')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🎯 Objetivos Alcanzados - Checklist Final

Al terminar Sprint 1 debes tener:

- [ ] ✅ Dataset descargado y explorado
- [ ] ✅ Target definido (Good vs Bad loans)
- [ ] ✅ Análisis de distribución de default
- [ ] ✅ Features clave analizadas (FICO, DTI, amount, etc.)
- [ ] ✅ Missing data identificado y tratado
- [ ] ✅ Feature engineering completado (ratios, binning, interacciones)
- [ ] ✅ Pipeline de preprocesamiento documentado
- [ ] ✅ Feature selection preliminar
- [ ] ✅ Datos listos para modelado

---

## 📊 Resultados Esperados del EDA

**Insights típicos:**
- Default rate: ~18-22%
- Features más predictivas: grade, subgrade, interest rate, FICO, DTI
- Bad loans: mayor interest rate, menor FICO, mayor DTI
- Missing data significativo en algunas columnas (>50%)
- Distribuciones sesgadas en loan amount e income

---

## 🚀 Próximos Pasos

En **Sprint 2** (Semana 5):
1. Entrenar modelos (Logistic Regression, LightGBM)
2. Hyperparameter tuning
3. SHAP values para interpretabilidad
4. Calibración de probabilidades
5. Threshold optimization

---

## 💡 Tips Importantes

1. **No elimines features prematuramente:** Deja que el modelo decida
2. **Documenta decisiones:** Por qué definiste target así, por qué threshold de missing
3. **Piensa en producción:** ¿Estas features estarán disponibles en tiempo real?
4. **Balance interpretabilidad:** Features complejas vs entendimiento del negocio

---

¡Sprint 1 completado! 🎉 Ahora tienes datos limpios y features engineeradas listos para modelado.
