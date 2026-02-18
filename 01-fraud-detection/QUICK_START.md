# 🚀 GUÍA DE INICIO RÁPIDO - Proyecto 1: Detección de Fraude

## ✅ PASO 1: Configurar Entorno (10 minutos)

```bash
# 1. Crear entorno conda
conda create -n fraud-detection python=3.9 -y
conda activate fraud-detection

# 2. Navegar al proyecto
cd 01-fraud-detection

# 3. Instalar dependencias
pip install -r requirements.txt

# Verificar instalación
python -c "import sklearn, pandas, xgboost; print('✅ Todo instalado correctamente')"
```

---

## 📥 PASO 2: Descargar Dataset (5 minutos)

### Opción A: Con Kaggle API (Recomendado)
```bash
# 1. Instalar Kaggle API
pip install kaggle

# 2. Configurar credenciales
# Descarga kaggle.json desde: https://www.kaggle.com/settings
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 3. Descargar dataset
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/raw/
rm creditcardfraud.zip

# Verificar
ls -lh data/raw/creditcard.csv
```

### Opción B: Descarga Manual
1. Ir a: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click en "Download" (143 MB)
3. Descomprimir y mover `creditcard.csv` a `data/raw/`

---

## 🎯 PASO 3: Iniciar Jupyter (2 minutos)

```bash
# Iniciar Jupyter
jupyter notebook

# Abrir en el browser:
# notebooks/01_exploratory_analysis.ipynb
```

---

## 📊 PASO 4: Ejecutar EDA (30-45 minutos)

Abre `notebooks/01_exploratory_analysis.ipynb` y ejecuta todas las celdas:

1. **Cargar datos** → Verifica que cargue ~284,807 transacciones
2. **Analizar desbalanceo** → Confirma ~0.172% de fraudes
3. **Explorar features** → Visualiza distribuciones
4. **Feature engineering** → Crea nuevas variables
5. **Baseline model** → Entrena Logistic Regression

**⏱️ Tiempo estimado:** 30-45 minutos de análisis

---

## 🏃 INICIO RÁPIDO ALTERNATIVO (Solo código)

Si prefieres saltar directamente al código:

```python
# Script rápido de preprocesamiento
from src.utils.preprocessing import FraudDataPreprocessor

# Inicializar preprocessor
prep = FraudDataPreprocessor()

# Pipeline completo
df = prep.load_data('data/raw/creditcard.csv')
df_eng = prep.engineer_features(df)
X, y = prep.prepare_features(df_eng)
X_train, X_val, X_test, y_train, y_val, y_test = prep.split_data(X, y)
X_train_s, X_val_s, X_test_s = prep.scale_features(X_train, X_val, X_test)

# Guardar
prep.save_preprocessor()

print("✅ Datos preparados y listos para modelado!")
```

---

## 📋 CHECKLIST DE HOY (Día 1)

- [ ] ✅ Entorno conda configurado
- [ ] ✅ Dependencias instaladas
- [ ] ✅ Dataset descargado (143 MB)
- [ ] ✅ Jupyter iniciado
- [ ] ✅ EDA completado
- [ ] ✅ Entendí el desbalanceo de clases
- [ ] ✅ Vi las correlaciones de features
- [ ] ✅ Entendí Amount y Time patterns
- [ ] ✅ Git init y primer commit

---

## 🔧 SOLUCIÓN DE PROBLEMAS

### Error: "Dataset not found"
```bash
# Verifica la ruta
ls data/raw/creditcard.csv

# Si no existe, descarga manualmente
```

### Error: "Module not found"
```bash
# Reinstala dependencias
pip install -r requirements.txt --upgrade
```

### Jupyter no abre
```bash
# Intenta con un puerto diferente
jupyter notebook --port=8889
```

### Memoria insuficiente
```python
# Carga por chunks
import pandas as pd
chunks = pd.read_csv('data/raw/creditcard.csv', chunksize=50000)
df = pd.concat(chunks, ignore_index=True)
```

---

## 🎯 OBJETIVOS DE LA SEMANA 1

### Día 1-2 (HOY y mañana): ✅ Setup + EDA
- [x] Entorno configurado
- [ ] Dataset explorado completamente
- [ ] Visualizaciones creadas
- [ ] Insights documentados

### Día 3-4: Feature Engineering
- [ ] Nuevas features creadas
- [ ] Correlaciones analizadas
- [ ] Pipeline de preprocesamiento

### Día 5-7: Baseline Model
- [ ] Split estratificado
- [ ] Logistic Regression entrenado
- [ ] Métricas calculadas
- [ ] Resultados documentados

---

## 📚 RECURSOS ÚTILES

**Documentación:**
- Pandas: https://pandas.pydata.org/docs/
- Scikit-learn: https://scikit-learn.org/stable/
- Kaggle Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

**Tutoriales:**
- Imbalanced Data: https://machinelearningmastery.com/tactics-to-combat-imbalanced-classes-in-your-machine-learning-dataset/
- Feature Engineering: https://www.kaggle.com/learn/feature-engineering

---

## 💡 TIPS PARA HOY

1. **No te apresures** - Tómate tiempo para entender los datos
2. **Documenta todo** - Cada insight es valioso
3. **Visualiza** - Las gráficas revelan patrones
4. **Pregunta "¿por qué?"** - Profundiza en cada hallazgo
5. **Git commit frecuente** - Guarda tu progreso

---

## 🎉 SIGUIENTE PASO

Una vez completado el EDA:
- Lee `docs/SPRINT_1.md` para detalles completos
- Continúa con `notebooks/02_feature_engineering.ipynb`
- Prepárate para el modelado en Día 3

---

## 📞 ¿NECESITAS AYUDA?

Recuerda que esto es un programa de auto-aprendizaje, pero:
- Revisa la documentación en `docs/`
- Consulta ejemplos en los notebooks
- Google es tu amigo
- Stack Overflow para errores específicos

---

**¡Vamos a crear algo increíble! 🚀**

**Tiempo total estimado para hoy: 2-3 horas**

¡Éxito! 💪
