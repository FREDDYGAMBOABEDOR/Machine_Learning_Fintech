# 🔍 Proyecto 1: Sistema de Detección de Fraude en Transacciones

![Status](https://img.shields.io/badge/Status-En%20Desarrollo-yellow)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![ML](https://img.shields.io/badge/ML-Fraud%20Detection-red)

## 📊 Descripción del Proyecto

Sistema de Machine Learning para detectar transacciones fraudulentas en tarjetas de crédito en tiempo real. Este proyecto simula un sistema real de fintech que debe identificar fraudes con alta precisión minimizando falsos positivos.

### 🎯 Objetivos de Aprendizaje
- Manejar datasets altamente desbalanceados (99.8% legítimas vs 0.2% fraude)
- Feature engineering para transacciones financieras
- Métricas especializadas: Precision-Recall, F1, ROC-AUC
- Técnicas de balanceo: SMOTE, undersampling
- Implementar pipeline de producción con FastAPI
- Dockerizar el modelo para deployment

### 💼 Valor de Negocio
- **Prevención de pérdidas:** Detección temprana de fraudes
- **Experiencia del cliente:** Minimizar falsos positivos que bloquean compras legítimas
- **Cumplimiento:** Regulaciones financieras (PCI DSS)
- **Costo:** Cada transacción fraudulenta no detectada = pérdida directa

---

## 📁 Estructura del Proyecto

```
01-fraud-detection/
│
├── data/
│   ├── raw/                    # Datos originales (no modificar)
│   │   └── creditcard.csv      # Dataset de Kaggle
│   └── processed/              # Datos procesados
│       ├── train.csv
│       ├── test.csv
│       └── validation.csv
│
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb     # EDA completo
│   ├── 02_feature_engineering.ipynb      # Creación de features
│   ├── 03_model_training.ipynb           # Entrenamiento de modelos
│   └── 04_model_evaluation.ipynb         # Evaluación y comparación
│
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline.py         # Modelo baseline (Logistic Regression)
│   │   ├── random_forest.py    # Random Forest Classifier
│   │   └── xgboost_model.py    # XGBoost (mejor modelo)
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py             # FastAPI app
│   │   └── schemas.py          # Pydantic models
│   │
│   └── utils/
│       ├── __init__.py
│       ├── preprocessing.py    # Funciones de preprocesamiento
│       ├── feature_engineering.py
│       └── metrics.py          # Métricas personalizadas
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_api.py
│
├── models/                     # Modelos entrenados guardados
│   ├── baseline_model.pkl
│   ├── best_model.pkl
│   └── scaler.pkl
│
├── docs/
│   ├── SPRINT_1.md            # Guía Sprint 1
│   ├── SPRINT_2.md            # Guía Sprint 2
│   ├── SPRINT_3.md            # Guía Sprint 3
│   └── INTERVIEW_PREP.md      # Preguntas de entrevista
│
├── Dockerfile                  # Docker para deployment
├── requirements.txt            # Dependencias
├── .gitignore
└── README.md                   # Este archivo
```

---

## 📦 Dataset

### Credit Card Fraud Detection
**Fuente:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

**Características:**
- **284,807 transacciones** (Septiembre 2013, tarjetas europeas)
- **492 fraudes (0.172%)** - Altamente desbalanceado
- **30 features:**
  - `Time`: Segundos desde la primera transacción
  - `V1-V28`: Features anónimas (PCA de datos originales por privacidad)
  - `Amount`: Monto de la transacción
  - `Class`: 0 = Legítima, 1 = Fraude

**Descarga:**
1. Crear cuenta en Kaggle
2. Instalar Kaggle API: `pip install kaggle`
3. Configurar credenciales: `~/.kaggle/kaggle.json`
4. Ejecutar: `kaggle datasets download -d mlg-ulb/creditcardfraud`

---

## 🗓️ Plan de Implementación (3 Semanas)

### 📅 Sprint 1: Setup + EDA (Semana 1)
**Objetivo:** Entender los datos y crear baseline

#### Día 1-2: Setup y Exploración Inicial
- [ ] Configurar entorno virtual
- [ ] Descargar dataset
- [ ] Análisis exploratorio básico
- [ ] Visualizaciones clave

#### Día 3-4: Feature Engineering
- [ ] Análisis de distribuciones
- [ ] Detección de outliers
- [ ] Correlaciones
- [ ] Creación de nuevas features

#### Día 5-7: Baseline Model
- [ ] Split estratificado (train/val/test)
- [ ] Modelo baseline (Logistic Regression)
- [ ] Métricas iniciales
- [ ] Documentación de resultados

**Entregables:**
- Notebook EDA completo
- Baseline model con métricas
- Informe de hallazgos

---

### 📅 Sprint 2: Modelado Avanzado (Semana 2)
**Objetivo:** Implementar y comparar múltiples algoritmos

#### Día 1-3: Random Forest
- [ ] Implementar Random Forest
- [ ] Cross-validation
- [ ] Feature importance
- [ ] Hyperparameter tuning (GridSearchCV)

#### Día 4-5: XGBoost + Balanceo
- [ ] Implementar XGBoost
- [ ] SMOTE para balanceo
- [ ] Undersampling
- [ ] Comparar estrategias

#### Día 6-7: Evaluación y Selección
- [ ] Comparar todos los modelos
- [ ] Análisis de errores
- [ ] Selección del mejor modelo
- [ ] Optimización de threshold

**Entregables:**
- 3+ modelos entrenados
- Comparación de métricas
- Modelo final seleccionado

---

### 📅 Sprint 3: Deployment + Portfolio (Semana 3)
**Objetivo:** API en producción y portfolio profesional

#### Día 1-3: FastAPI
- [ ] Crear API REST
- [ ] Endpoints: /predict, /batch_predict, /health
- [ ] Validación de inputs
- [ ] Logging
- [ ] Testing de API

#### Día 4-5: Docker + Testing
- [ ] Dockerfile
- [ ] Docker-compose
- [ ] Tests unitarios
- [ ] Tests de integración
- [ ] CI/CD básico

#### Día 6-7: Documentación
- [ ] README completo
- [ ] Swagger docs automático
- [ ] Ejemplos de uso
- [ ] Métricas y resultados
- [ ] Publicar en GitHub

**Entregables:**
- API funcional dockerizada
- Tests con >80% coverage
- Repositorio GitHub profesional

---

## 📈 Métricas de Evaluación

### Métricas Principales
- **Precision:** De las predichas como fraude, ¿cuántas son realmente fraude?
- **Recall:** De todos los fraudes reales, ¿cuántos detectamos?
- **F1-Score:** Balance entre precision y recall
- **ROC-AUC:** Capacidad de discriminación del modelo
- **PR-AUC:** Precision-Recall AUC (mejor para datos desbalanceados)

### Métricas de Negocio
- **Cost-sensitive accuracy:** Costo de falsos negativos vs falsos positivos
- **Fraud detection rate:** % de fraudes detectados
- **False positive rate:** % de transacciones legítimas bloqueadas

### Objetivos del Proyecto
- ✅ **Recall > 85%**: Detectar la mayoría de fraudes
- ✅ **Precision > 90%**: Minimizar falsos positivos
- ✅ **F1-Score > 0.87**
- ✅ **Latencia < 100ms**: Respuesta en tiempo real

---

## 🚀 Quick Start (¡Empieza HOY!)

```bash
# 1. Clonar/navegar al proyecto
cd 01-fraud-detection

# 2. Crear entorno virtual
conda create -n fraud-detection python=3.9
conda activate fraud-detection

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Descargar datos (necesitas Kaggle API configurado)
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/raw/

# 5. Abrir primer notebook
jupyter notebook notebooks/01_exploratory_analysis.ipynb
```

---

## 🎓 Conceptos Clave para Entrevistas

### Preguntas Técnicas Comunes
1. **¿Cómo manejas el desbalanceo de clases?**
2. **¿Por qué usaste ROC-AUC y no solo accuracy?**
3. **¿Qué es SMOTE y cuándo no deberías usarlo?**
4. **¿Cómo seleccionaste el threshold de clasificación?**
5. **¿Qué features son más importantes y por qué?**

### Trade-offs de Negocio
- **Falso Positivo:** Cliente frustrado, pérdida de venta legítima
- **Falso Negativo:** Pérdida financiera directa, daño reputacional
- **Threshold óptimo:** Depende del costo relativo de cada error

Ver `docs/INTERVIEW_PREP.md` para respuestas detalladas.

---

## 📚 Recursos Adicionales

- [Handling Imbalanced Data](https://machinelearningmastery.com/tactics-to-combat-imbalanced-classes-in-your-machine-learning-dataset/)
- [SMOTE for Imbalanced Classification](https://machinelearningmastery.com/smote-oversampling-for-imbalanced-classification/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [XGBoost for Imbalanced Data](https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html)

---

## 🤝 Contribución

Este es tu proyecto personal de portfolio. Personalízalo:
- Añade tu foto y LinkedIn en el README
- Agrega análisis únicos que te diferencien
- Documenta tus decisiones y aprendizajes

---

## 📝 Notas

- Este proyecto está diseñado para mostrar habilidades de ML Engineering, no solo Data Science
- Enfócate en código limpio, reproducible y bien documentado
- Piensa siempre en el valor de negocio, no solo en métricas
