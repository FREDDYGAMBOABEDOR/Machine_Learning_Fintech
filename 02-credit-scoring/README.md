# 💳 Proyecto 2: Sistema de Credit Scoring Predictivo

![Status](https://img.shields.io/badge/Status-Ready-green)
![Python](https://img.shields.io/badge/Python-3.9+-blue)
![ML](https://img.shields.io/badge/ML-Credit%20Scoring-purple)

## 📊 Descripción del Proyecto

Sistema de Machine Learning para evaluar el riesgo crediticio de solicitantes de préstamos. Este proyecto simula un sistema real de fintech que debe predecir la probabilidad de default (incumplimiento) y **explicar** las decisiones del modelo para cumplir con regulaciones financieras.

### 🎯 Objetivos de Aprendizaje
- Clasificación binaria/multiclase de riesgo crediticio
- Interpretabilidad de modelos (SHAP values, LIME)
- Fairness y ética en ML (evitar sesgos demográficos)
- Feature engineering financiero
- Manejo de datos faltantes y outliers
- Calibración de probabilidades
- Deployment con explicaciones

### 💼 Valor de Negocio
- **Automatización:** Evaluación de préstamos en minutos vs días
- **Precisión:** Reducir tasas de default en 20-30%
- **Escalabilidad:** Procesar miles de solicitudes diarias
- **Compliance:** Explicaciones para reguladores (Basel III, Fair Lending)
- **Revenue:** Aprobar más buenos clientes, rechazar más malos

---

## 📁 Estructura del Proyecto

```
02-credit-scoring/
│
├── data/
│   ├── raw/                           # Datos originales
│   │   ├── lending_club.csv           # Dataset principal (Lending Club)
│   │   └── german_credit.csv          # Dataset alternativo
│   └── processed/                     # Datos procesados
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # EDA y análisis de riesgo
│   ├── 02_feature_engineering.ipynb   # Ingeniería de features financieras
│   ├── 03_model_training.ipynb        # Entrenamiento de modelos
│   ├── 04_interpretability.ipynb      # SHAP, LIME, feature importance
│   └── 05_fairness_analysis.ipynb     # Análisis de sesgos
│
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── logistic_model.py          # Logistic Regression (baseline)
│   │   ├── lightgbm_model.py          # LightGBM (mejor performance)
│   │   └── ensemble.py                # Ensemble de modelos
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                    # FastAPI con explicaciones
│   │   ├── schemas.py                 # Pydantic models
│   │   └── explainer.py               # SHAP explainer wrapper
│   │
│   └── utils/
│       ├── __init__.py
│       ├── preprocessing.py           # Preprocesamiento financiero
│       ├── feature_engineering.py     # Features de crédito
│       ├── metrics.py                 # Métricas de credit scoring
│       └── fairness.py                # Análisis de fairness
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_fairness.py
│   └── test_api.py
│
├── models/                            # Modelos guardados
│   ├── best_model.pkl
│   ├── explainer.pkl
│   └── calibrator.pkl
│
├── docs/
│   ├── SPRINT_1.md                   # Semana 4: EDA + Feature Engineering
│   ├── SPRINT_2.md                   # Semana 5: Modelado + Interpretabilidad
│   ├── SPRINT_3.md                   # Semana 6: Fairness + Deployment
│   ├── INTERVIEW_PREP.md             # Preguntas de entrevista
│   └── BUSINESS_METRICS.md           # KPIs de negocio
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📦 Datasets

### Opción 1: Lending Club Loan Data (Recomendado)
**Fuente:** [Kaggle - Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

**Características:**
- **2.26M préstamos** (2007-2018)
- **150+ features** incluyendo:
  - Información del solicitante: ingresos, empleo, historial
  - Detalles del préstamo: monto, tasa, plazo, propósito
  - Historial crediticio: score FICO, utilización, delinquencias
  - Outcome: Fully Paid, Charged Off, Default, Current
- **Clases desbalanceadas:** ~80% pagados, ~20% default
- **Datos reales** de plataforma P2P lending

**Descarga:**
```bash
kaggle datasets download -d wordsforthewise/lending-club
unzip lending-club.zip -d data/raw/
```

### Opción 2: German Credit Data (Dataset clásico)
**Fuente:** [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))

**Características:**
- **1,000 préstamos**
- **20 features** categóricas y numéricas
- **70% buenos, 30% malos** pagadores
- Perfecto para aprendizaje y testing rápido

---

## 🗓️ Plan de Implementación (3 Semanas)

### 📅 Sprint 1: EDA + Feature Engineering (Semana 4)
**Objetivo:** Entender el riesgo crediticio y crear features predictivas

#### Día 1-2: Exploración de Datos
- [ ] Análisis de distribución de default
- [ ] Correlación de features con riesgo
- [ ] Análisis de datos faltantes
- [ ] Identificación de outliers
- [ ] Análisis temporal (si aplica)

#### Día 3-5: Feature Engineering Financiero
- [ ] Ratios financieros (DTI, utilización crédito)
- [ ] Features de historial crediticio
- [ ] Agregaciones por categorías
- [ ] Encoding de categóricas
- [ ] Binning de variables continuas

#### Día 6-7: Preparación de Datos
- [ ] Manejo de missing values
- [ ] Detección y tratamiento de outliers
- [ ] Split temporal (si aplica)
- [ ] Normalización
- [ ] Documentación

**Entregables:**
- Notebook EDA completo
- Pipeline de feature engineering
- Análisis de missing data
- Dataset limpio y procesado

---

### 📅 Sprint 2: Modelado + Interpretabilidad (Semana 5)
**Objetivo:** Modelos precisos e interpretables

#### Día 1-3: Modelado Baseline
- [ ] Logistic Regression (baseline interpretable)
- [ ] Random Forest
- [ ] LightGBM (mejor performance)
- [ ] Hyperparameter tuning
- [ ] Cross-validation estratificada

#### Día 4-5: Interpretabilidad
- [ ] SHAP values (global y local)
- [ ] Feature importance
- [ ] Partial dependence plots
- [ ] LIME para casos individuales
- [ ] Documentar decisiones del modelo

#### Día 6-7: Calibración y Threshold
- [ ] Calibración de probabilidades
- [ ] Selección de threshold óptimo
- [ ] Cost-sensitive learning
- [ ] Análisis de errores
- [ ] Comparación de modelos

**Entregables:**
- 3+ modelos entrenados y comparados
- SHAP plots y explicaciones
- Modelo calibrado
- Análisis de threshold óptimo

---

### 📅 Sprint 3: Fairness + Deployment (Semana 6)
**Objetivo:** Sistema ético y production-ready

#### Día 1-3: Análisis de Fairness
- [ ] Detección de sesgos demográficos
- [ ] Métricas de fairness (disparate impact)
- [ ] Análisis por grupos protegidos
- [ ] Mitigación de sesgos
- [ ] Documentación de fairness

#### Día 4-5: API con Explicaciones
- [ ] FastAPI con predicción + SHAP
- [ ] Endpoint de explicaciones
- [ ] Validación de inputs
- [ ] Rate limiting
- [ ] Logging y monitoring

#### Día 6-7: Testing y Documentación
- [ ] Tests unitarios e integración
- [ ] Docker + docker-compose
- [ ] CI/CD pipeline
- [ ] README profesional
- [ ] Deployment documentation

**Entregables:**
- API funcional con explicaciones
- Análisis de fairness completo
- Tests con >80% coverage
- Sistema dockerizado
- Repositorio GitHub profesional

---

## 📈 Métricas de Evaluación

### Métricas Técnicas
- **AUC-ROC:** Capacidad de discriminación
- **Precision/Recall:** Balance de errores
- **F1-Score:** Métrica general
- **Log Loss:** Calidad de probabilidades
- **Brier Score:** Calibración

### Métricas de Negocio
- **Default Rate:** % de defaults predichos vs reales
- **Approval Rate:** % de solicitudes aprobadas
- **Profit:** Ganancia esperada del portfolio
- **Bad Rate:** % de malos en aprobados
- **KS Statistic:** Separación entre buenos y malos

### Métricas de Fairness
- **Disparate Impact:** Ratio de aprobación entre grupos
- **Equal Opportunity:** TPR similar entre grupos
- **Demographic Parity:** Tasa de aprobación similar
- **Calibration by Group:** Probabilidades bien calibradas

### Objetivos del Proyecto
- ✅ **AUC > 0.75**: Buena discriminación
- ✅ **Precision > 70%**: Minimizar falsos positivos
- ✅ **Recall > 60%**: Detectar la mayoría de defaults
- ✅ **Disparate Impact > 0.8**: Fairness aceptable
- ✅ **Latencia < 200ms**: Respuesta rápida

---

## 🚀 Quick Start

```bash
# 1. Navegar al proyecto
cd 02-credit-scoring

# 2. Activar entorno (o crear uno nuevo)
conda activate fraud-detection  # Mismo del Proyecto 1
# O crear nuevo: conda create -n credit-scoring python=3.9

# 3. Instalar dependencias adicionales
pip install -r requirements.txt

# 4. Descargar datos
# Opción A: Lending Club (recomendado)
kaggle datasets download -d wordsforthewise/lending-club
unzip lending-club.zip -d data/raw/

# Opción B: German Credit (más pequeño, rápido)
wget https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data -O data/raw/german_credit.csv

# 5. Abrir notebook
jupyter notebook notebooks/01_data_exploration.ipynb
```

---

## 🎓 Conceptos Clave para Entrevistas

### Preguntas Técnicas Comunes
1. **¿Qué es credit scoring y cómo funciona?**
2. **¿Por qué es crítica la interpretabilidad en lending?**
3. **¿Cómo defines "default" en tus datos?**
4. **¿Qué features son más predictivas de default?**
5. **¿Cómo manejas datos faltantes en variables financieras?**
6. **¿Qué es SHAP y cómo lo usas para explicar decisiones?**
7. **¿Cómo garantizas fairness en el modelo?**
8. **¿Cuál es el trade-off entre aprobar más clientes vs reducir defaults?**
9. **¿Cómo calibras probabilidades del modelo?**
10. **¿Qué métricas de negocio usarías para evaluar el sistema?**

Ver `docs/INTERVIEW_PREP.md` para respuestas detalladas.

---

## 🔑 Conceptos Financieros Importantes

### Credit Score
- Score FICO: 300-850
- Factores: historial de pagos (35%), utilización (30%), antigüedad (15%), nuevas cuentas (10%), mix de crédito (10%)

### Default
- Falta de pago por 90+ días
- Charge-off: préstamo dado de baja
- En Lending Club: "Charged Off", "Default", "Late (31-120 days)"

### Features Clave
- **DTI (Debt-to-Income):** Deudas / Ingresos
- **Utilization:** Saldo / Límite de crédito
- **Delinquencies:** Pagos atrasados históricos
- **Inquiries:** Consultas crediticias recientes
- **Public Records:** Bancarrotas, gravámenes

---

## 📊 Diferencias con Proyecto 1 (Fraud Detection)

| Aspecto | Fraud Detection | Credit Scoring |
|---------|----------------|----------------|
| **Objetivo** | Detectar transacción fraudulenta | Predecir probabilidad de default |
| **Horizonte temporal** | Tiempo real (milisegundos) | Decisión por adelantado |
| **Desbalanceo** | Extremo (0.17%) | Moderado (20-30%) |
| **Interpretabilidad** | Opcional | **Crítica** (regulaciones) |
| **Fairness** | Menos crítico | **Muy crítico** (Fair Lending) |
| **Costo de error** | FN > FP | Depende del negocio |
| **Features** | Anónimas (PCA) | Interpretables (ingresos, DTI) |
| **Regulación** | PCI-DSS | ECOA, FCRA, Basel III |

---

## 🎯 Habilidades que Desarrollarás

### Technical Skills
- ✅ Feature engineering financiero
- ✅ Interpretabilidad (SHAP, LIME)
- ✅ Fairness analysis
- ✅ Probability calibration
- ✅ Cost-sensitive learning
- ✅ LightGBM para tabular data

### Business Skills
- ✅ Entender métricas de lending
- ✅ Comunicar decisiones de ML a reguladores
- ✅ Balancear riesgo vs growth
- ✅ Compliance y ética

### Engineering Skills
- ✅ API con explicaciones en tiempo real
- ✅ Model monitoring y drift detection
- ✅ A/B testing de modelos
- ✅ Production ML pipelines

---

## 📚 Recursos Adicionales

### Regulaciones y Compliance
- [Fair Lending Laws](https://www.consumerfinance.gov/compliance/compliance-resources/other-applicable-requirements/fair-lending/)
- [ECOA Regulation B](https://www.consumerfinance.gov/rules-policy/regulations/1002/)
- [Model Risk Management SR 11-7](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm)

### Papers y Artículos
- "Fairness in Machine Learning for Credit Scoring" - Kozodoi et al.
- "Explainable AI for Credit Scoring" - Bussmann et al.
- "The Scorecard Approach" - Anderson (2007)

### Herramientas
- [SHAP Documentation](https://shap.readthedocs.io/)
- [Fairlearn](https://fairlearn.org/)
- [LightGBM](https://lightgbm.readthedocs.io/)

---

## 🤝 Contribución al Portfolio

Este proyecto demuestra:
- **Domain expertise en fintech:** Conoces métricas de lending
- **Responsible AI:** Fairness y explicabilidad
- **Regulatory awareness:** Compliance consciente
- **Production ML:** Sistema deployable con explicaciones

**Diferenciador clave:** La mayoría de portafolios solo tienen accuracy. Tú tienes fairness + explicabilidad.

---

## ⚠️ Consideraciones Éticas

- **Bias:** Cuidado con protected classes (raza, género, edad)
- **Transparency:** Clientes tienen derecho a saber por qué fueron rechazados
- **Feedback loops:** Modelo puede perpetuar desigualdades históricas
- **Human review:** Decisiones de alto impacto deben tener oversight humano

**Principio:** "With great power comes great responsibility" - Tu modelo afecta vidas reales.

---

## 📝 Notas Importantes

1. **Usa datos reales responsablemente:** No expongas información sensible
2. **Documenta assumptions:** Por qué definiste default de cierta manera
3. **Versiona todo:** Datos, código, modelos, decisiones
4. **Piensa en el cliente:** No solo en métricas, en impacto humano

---

## 🎉 Siguiente Paso

Lee `QUICK_START.md` para comenzar HOY con el setup e EDA.

**¡Construyamos un sistema de credit scoring ético y efectivo! 🚀**



--true
{
  "loan_amnt": 30000,
  "annual_inc": 60000,
  "dti": 18.5,
  "fico_score": 900,
  "int_rate": 12.5,
  "grade": "C",
  "emp_length_years": 5,
  "revol_util": 45,
  "installment": 450
}
--
--false 
{
  "loan_amnt": 15000,
  "annual_inc": 60000,
  "dti": 18.5,
  "fico_score": 720,
  "int_rate": 12.5,
  "grade": "C",
  "emp_length_years": 5,
  "revol_util": 45,
  "installment": 450
}



# Descarga datos reales
kaggle datasets download -d wordsforthewise/lending-club
unzip lending-club.zip -d data/raw/

# Entrena
jupyter notebook notebooks/02_train_model.ipynb



uvicorn api.main:app --reload --app-dir src

