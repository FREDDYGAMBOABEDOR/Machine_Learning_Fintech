# 📅 Sprint 1: Setup + Exploración de Datos (Semana 1)

## 🎯 Objetivos del Sprint
- Configurar entorno de desarrollo profesional
- Descargar y explorar el dataset
- Realizar EDA completo
- Crear baseline model
- Establecer métricas de evaluación

---

## Día 1-2: Setup y Exploración Inicial

### ✅ Checklist de Tareas

#### Setup del Entorno
```bash
# 1. Crear entorno conda
conda create -n fraud-detection python=3.9 -y
conda activate fraud-detection

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar Kaggle API
# Descargar kaggle.json de https://www.kaggle.com/settings
mkdir ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 4. Descargar dataset
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/raw/
rm creditcardfraud.zip
```

#### Git Setup
```bash
# Inicializar repositorio
git init
git add .gitignore README.md requirements.txt
git commit -m "Initial commit: Project structure"

# Crear repositorio en GitHub (fraud-detection-ml)
# Agregar remote y push
git remote add origin https://github.com/TU_USUARIO/fraud-detection-ml.git
git branch -M main
git push -u origin main
```

### 🔍 Exploración Inicial de Datos

**Archivo:** `notebooks/01_exploratory_analysis.ipynb`

#### Preguntas a Responder:
1. ¿Cuántas transacciones hay en total?
2. ¿Cuál es el ratio fraude/legítimo?
3. ¿Hay valores nulos?
4. ¿Cuál es el rango de los montos?
5. ¿Cómo se distribuye el tiempo?

#### Código de Inicio:
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuración
pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# Cargar datos
data_path = Path('../data/raw/creditcard.csv')
df = pd.read_csv(data_path)

# Vista general
print(f"Shape: {df.shape}")
print(f"\nInfo:")
df.info()
print(f"\nPrimeras filas:")
df.head()
```

#### Análisis de Desbalanceo:
```python
# Distribución de clases
class_dist = df['Class'].value_counts()
print(f"Distribución de clases:\n{class_dist}")
print(f"\nPorcentaje de fraude: {(class_dist[1]/len(df))*100:.3f}%")

# Visualización
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Count plot
sns.countplot(data=df, x='Class', ax=axes[0])
axes[0].set_title('Distribución de Clases')
axes[0].set_xlabel('Clase (0=Legítima, 1=Fraude)')

# Pie chart
axes[1].pie(class_dist.values, labels=['Legítima', 'Fraude'], 
            autopct='%1.3f%%', startangle=90)
axes[1].set_title('Proporción de Transacciones')

plt.tight_layout()
plt.show()
```

**Resultado Esperado:**
- ~284,807 transacciones
- ~492 fraudes (0.172%)
- Desbalanceo severo: 1:577 ratio

---

## Día 3-4: Feature Engineering y Análisis Profundo

### 📊 Análisis de Distribuciones

#### 1. Análisis de Amount (Monto)
```python
# Estadísticas por clase
print("Estadísticas de Amount por clase:")
print(df.groupby('Class')['Amount'].describe())

# Visualización
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Distribución general
axes[0, 0].hist(df['Amount'], bins=50, alpha=0.7)
axes[0, 0].set_title('Distribución de Amount (Todas)')
axes[0, 0].set_xlabel('Amount')
axes[0, 0].set_yscale('log')

# Por clase
df[df['Class']==0]['Amount'].hist(bins=50, alpha=0.7, label='Legítima', ax=axes[0, 1])
df[df['Class']==1]['Amount'].hist(bins=50, alpha=0.7, label='Fraude', ax=axes[0, 1])
axes[0, 1].set_title('Amount por Clase')
axes[0, 1].legend()
axes[0, 1].set_yscale('log')

# Boxplot
df.boxplot(column='Amount', by='Class', ax=axes[1, 0])
axes[1, 0].set_title('Boxplot de Amount por Clase')

# Log transform
df['Amount_log'] = np.log1p(df['Amount'])
df.boxplot(column='Amount_log', by='Class', ax=axes[1, 1])
axes[1, 1].set_title('Boxplot de Amount (log) por Clase')

plt.tight_layout()
plt.show()
```

#### 2. Análisis de Time
```python
# Convertir Time a horas
df['Hour'] = (df['Time'] / 3600) % 24

# Fraudes por hora
fraud_by_hour = df[df['Class']==1].groupby(
    df[df['Class']==1]['Hour'].astype(int)
).size()

fig, ax = plt.subplots(figsize=(12, 5))
fraud_by_hour.plot(kind='bar', ax=ax)
ax.set_title('Número de Fraudes por Hora del Día')
ax.set_xlabel('Hora')
ax.set_ylabel('Número de Fraudes')
plt.show()
```

#### 3. Correlación de Features V1-V28
```python
# Matriz de correlación
features = [f'V{i}' for i in range(1, 29)]
corr_matrix = df[features + ['Amount', 'Class']].corr()

# Heatmap
plt.figure(figsize=(15, 12))
sns.heatmap(corr_matrix, cmap='coolwarm', center=0, 
            square=True, linewidths=0.5)
plt.title('Matriz de Correlación de Features')
plt.tight_layout()
plt.show()

# Features más correlacionadas con Class
class_corr = corr_matrix['Class'].sort_values(ascending=False)
print("Features más correlacionadas con Fraude:")
print(class_corr.head(10))
print("\nFeatures más correlacionadas con Legítimas:")
print(class_corr.tail(10))
```

### 🔧 Feature Engineering

```python
# Crear nuevas features
def create_features(df):
    df = df.copy()
    
    # 1. Log transformation de Amount
    df['Amount_log'] = np.log1p(df['Amount'])
    
    # 2. Binning de Amount
    df['Amount_bin'] = pd.cut(df['Amount'], 
                               bins=[0, 10, 50, 100, 500, np.inf],
                               labels=['very_low', 'low', 'medium', 'high', 'very_high'])
    
    # 3. Time features
    df['Hour'] = (df['Time'] / 3600) % 24
    df['Day'] = (df['Time'] / 86400).astype(int)
    
    # 4. Período del día
    df['Time_period'] = pd.cut(df['Hour'], 
                                bins=[0, 6, 12, 18, 24],
                                labels=['night', 'morning', 'afternoon', 'evening'],
                                include_lowest=True)
    
    # 5. Features de magnitud (distancia euclidiana de V1-V28)
    v_features = [f'V{i}' for i in range(1, 29)]
    df['V_magnitude'] = np.sqrt((df[v_features]**2).sum(axis=1))
    
    # 6. Features estadísticas de V1-V28
    df['V_mean'] = df[v_features].mean(axis=1)
    df['V_std'] = df[v_features].std(axis=1)
    df['V_min'] = df[v_features].min(axis=1)
    df['V_max'] = df[v_features].max(axis=1)
    
    return df

# Aplicar feature engineering
df_engineered = create_features(df)
print(f"Nuevas features creadas: {df_engineered.shape[1] - df.shape[1]}")
print(f"\nFeatures totales: {df_engineered.shape[1]}")
```

---

## Día 5-7: Baseline Model y Métricas

### 📊 Preparación de Datos

#### Split Estratificado
```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Features y target
X = df_engineered.drop(['Class', 'Amount_bin', 'Time_period'], axis=1)
y = df_engineered['Class']

# Convertir categóricas si es necesario
X = pd.get_dummies(X, drop_first=True)

# Split estratificado (mantiene proporción de clases)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"Train: {X_train.shape}, Fraudes: {y_train.sum()}")
print(f"Val: {X_val.shape}, Fraudes: {y_val.sum()}")
print(f"Test: {X_test.shape}, Fraudes: {y_test.sum()}")

# Normalización (importante para Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

### 🎯 Baseline Model: Logistic Regression

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, precision_recall_curve, auc)

# Entrenar modelo baseline
baseline_model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',  # Maneja desbalanceo
    random_state=42
)

baseline_model.fit(X_train_scaled, y_train)

# Predicciones
y_val_pred = baseline_model.predict(X_val_scaled)
y_val_proba = baseline_model.predict_proba(X_val_scaled)[:, 1]

# Métricas
print("="*50)
print("BASELINE MODEL - Logistic Regression")
print("="*50)
print("\nClassification Report:")
print(classification_report(y_val, y_val_pred, 
                           target_names=['Legítima', 'Fraude']))

# ROC-AUC
roc_auc = roc_auc_score(y_val, y_val_proba)
print(f"\nROC-AUC Score: {roc_auc:.4f}")

# Precision-Recall AUC
precision, recall, _ = precision_recall_curve(y_val, y_val_proba)
pr_auc = auc(recall, precision)
print(f"PR-AUC Score: {pr_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_val, y_val_pred)
print("\nConfusion Matrix:")
print(cm)
```

### 📈 Visualización de Métricas

```python
from sklearn.metrics import roc_curve, precision_recall_curve

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. ROC Curve
fpr, tpr, _ = roc_curve(y_val, y_val_proba)
axes[0, 0].plot(fpr, tpr, label=f'ROC (AUC={roc_auc:.3f})')
axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random')
axes[0, 0].set_xlabel('False Positive Rate')
axes[0, 0].set_ylabel('True Positive Rate')
axes[0, 0].set_title('ROC Curve')
axes[0, 0].legend()
axes[0, 0].grid(True)

# 2. Precision-Recall Curve
axes[0, 1].plot(recall, precision, label=f'PR (AUC={pr_auc:.3f})')
axes[0, 1].set_xlabel('Recall')
axes[0, 1].set_ylabel('Precision')
axes[0, 1].set_title('Precision-Recall Curve')
axes[0, 1].legend()
axes[0, 1].grid(True)

# 3. Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
axes[1, 0].set_title('Confusion Matrix')
axes[1, 0].set_ylabel('True Label')
axes[1, 0].set_xlabel('Predicted Label')

# 4. Distribution of Predictions
axes[1, 1].hist(y_val_proba[y_val==0], bins=50, alpha=0.7, 
                label='Legítimas', density=True)
axes[1, 1].hist(y_val_proba[y_val==1], bins=50, alpha=0.7, 
                label='Fraudes', density=True)
axes[1, 1].set_xlabel('Predicted Probability')
axes[1, 1].set_ylabel('Density')
axes[1, 1].set_title('Distribution of Predicted Probabilities')
axes[1, 1].legend()

plt.tight_layout()
plt.show()
```

### 💾 Guardar Resultados

```python
import joblib
from pathlib import Path

# Crear directorio si no existe
models_dir = Path('../models')
models_dir.mkdir(exist_ok=True)

# Guardar modelo y scaler
joblib.dump(baseline_model, models_dir / 'baseline_model.pkl')
joblib.dump(scaler, models_dir / 'scaler.pkl')

# Guardar datos procesados
processed_dir = Path('../data/processed')
processed_dir.mkdir(exist_ok=True)

pd.DataFrame(X_train, columns=X.columns).to_csv(
    processed_dir / 'X_train.csv', index=False
)
pd.DataFrame(X_val, columns=X.columns).to_csv(
    processed_dir / 'X_val.csv', index=False
)
pd.DataFrame(X_test, columns=X.columns).to_csv(
    processed_dir / 'X_test.csv', index=False
)

pd.Series(y_train).to_csv(processed_dir / 'y_train.csv', index=False)
pd.Series(y_val).to_csv(processed_dir / 'y_val.csv', index=False)
pd.Series(y_test).to_csv(processed_dir / 'y_test.csv', index=False)

print("✅ Modelo y datos guardados exitosamente")
```

---

## 🎯 Objetivos Alcanzados - Checklist Final

Al terminar Sprint 1 debes tener:

- [ ] ✅ Entorno configurado con todas las dependencias
- [ ] ✅ Dataset descargado y explorado
- [ ] ✅ Análisis exploratorio completo en notebook
- [ ] ✅ Feature engineering implementado
- [ ] ✅ Datos divididos en train/val/test (estratificado)
- [ ] ✅ Baseline model entrenado (Logistic Regression)
- [ ] ✅ Métricas calculadas y visualizadas
- [ ] ✅ Modelos y datos guardados
- [ ] ✅ Repositorio Git inicializado
- [ ] ✅ README actualizado con resultados

---

## 📊 Resultados Esperados del Baseline

**Métricas típicas del baseline (Logistic Regression):**
- ROC-AUC: ~0.95-0.97
- PR-AUC: ~0.70-0.75
- Recall: ~85-90%
- Precision: ~80-85%
- F1-Score: ~0.82-0.87

**Interpretación:**
- ✅ Buen punto de partida
- ⚠️ Hay espacio para mejorar (especialmente precision)
- 📈 En Sprint 2 mejoraremos con modelos más sofisticados

---

## 🚀 Próximos Pasos

En **Sprint 2** implementarás:
1. Random Forest con tuning
2. XGBoost optimizado
3. Técnicas de balanceo (SMOTE)
4. Ensemble methods
5. Optimización de threshold

---

## 💡 Tips Importantes

1. **Documenta todo:** Cada decisión, cada experimento
2. **Commits frecuentes:** Commit después de cada tarea completada
3. **Visualiza siempre:** Las gráficas revelan insights
4. **Piensa en negocio:** No solo en métricas técnicas
5. **Pregunta "¿por qué?":** Entiende el comportamiento del modelo

---

## ❓ ¿Problemas Comunes?

### Kaggle API no funciona
```bash
# Verificar instalación
pip install --upgrade kaggle

# Verificar permisos del archivo
chmod 600 ~/.kaggle/kaggle.json
```

### Error de memoria al cargar datos
```python
# Cargar por chunks
chunks = pd.read_csv('data/raw/creditcard.csv', chunksize=50000)
df = pd.concat(chunks, ignore_index=True)
```

### Modelo muy lento
```python
# Reducir max_iter o usar subset de datos para pruebas
baseline_model = LogisticRegression(max_iter=100)
```

---

¡Excelente trabajo completando Sprint 1! 🎉
