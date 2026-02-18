# 🎓 Preguntas de Entrevista - Credit Scoring

## Índice
1. [Fundamentos de Credit Scoring](#fundamentos-de-credit-scoring)
2. [Feature Engineering Financiero](#feature-engineering-financiero)
3. [Interpretabilidad y SHAP](#interpretabilidad-y-shap)
4. [Fairness y Ética](#fairness-y-ética)
5. [Métricas de Negocio](#métricas-de-negocio)
6. [Deployment y Compliance](#deployment-y-compliance)

---

## Fundamentos de Credit Scoring

### 1. ¿Qué es credit scoring y cómo funciona?

**Respuesta:**
"Credit scoring es un sistema que predice la probabilidad de que un solicitante de préstamo incumpla con sus pagos (default). Funciona así:

**Input:**
- Información del solicitante: ingresos, empleo, edad
- Historial crediticio: FICO score, utilización, delinquencias
- Detalles del préstamo: monto, plazo, propósito

**Output:**
- Score crediticio (ej: 300-850)
- Probabilidad de default (ej: 15%)
- Decisión: Aprobar/Rechazar

**Proceso:**
1. **Feature engineering:** DTI, loan-to-income, ratios financieros
2. **Modelo ML:** Predice probabilidad de default
3. **Threshold:** Si P(default) < 20% → Aprobar
4. **Risk-based pricing:** Mayor riesgo = mayor tasa de interés"

**Por qué es importante:**
- Democratiza acceso al crédito
- Reduce sesgo humano (si está bien diseñado)
- Decisiones más rápidas y consistentes

---

### 2. ¿Cuál es la diferencia entre credit scoring y fraud detection?

**Respuesta:**

| Aspecto | Fraud Detection | Credit Scoring |
|---------|----------------|----------------|
| **Objetivo** | Detectar transacción fraudulenta EN EL MOMENTO | Predecir default en 6-36 meses |
| **Horizonte temporal** | Milisegundos | Meses/años |
| **Datos** | Transaccionales (Amount, Time, Location) | Financieros (Income, DTI, FICO) |
| **Interpretabilidad** | Nice to have | **CRÍTICA** (regulaciones) |
| **Fairness** | Menos regulado | **MUY REGULADO** (ECOA, FCRA) |
| **Desbalanceo** | Extremo (0.17%) | Moderado (20-30%) |
| **Costo de error** | Pérdida inmediata | Pérdida futura |

**Lección clave:** Credit scoring requiere **explicabilidad** y **fairness** por regulaciones financieras.

---

### 3. ¿Qué es "default" y cómo lo defines en tu dataset?

**Respuesta:**

**Definición de Default:**
Falta de pago por un período determinado (típicamente 90+ días).

**En Lending Club:**
```python
def categorize_loan_status(status):
    # Good (0)
    good = ['Fully Paid', 'Current']
    
    # Bad (1) - Default
    bad = ['Charged Off', 'Default', 'Late (31-120 days)']
    
    # Exclude (demasiado reciente para saber)
    exclude = ['Issued', 'In Grace Period']
    
    if status in good: return 0
    elif status in bad: return 1
    else: return np.nan  # Excluir del entrenamiento
```

**Trade-offs de definición:**

**Opción 1: Solo "Charged Off" = Default**
- ✅ Muy conservador, alta precisión
- ❌ Ignora warnings tempranos (Late 31-60)

**Opción 2: "Late 31+" = Default**
- ✅ Detecta problemas temprano
- ❌ Puede sobre-penalizar pagos atrasados ocasionales

**Mi elección:** Opción 2, porque:
1. "Late 31-120" es fuerte indicador de problemas
2. Prefiero prevención temprana
3. Documentado y justificado para stakeholders

---

## Feature Engineering Financiero

### 4. ¿Qué features son más predictivas de default?

**Respuesta basada en análisis:**

**Top 5 Features (por correlación/SHAP):**

1. **Grade/Sub-grade (0.4-0.5 corr)**
   - Evaluación de riesgo de Lending Club
   - A = bajo riesgo, G = alto riesgo
   - Composite de muchas variables

2. **Interest Rate (0.35-0.4 corr)**
   - Directamente relacionado con riesgo percibido
   - Mayores tasas → mayor probabilidad de default
   - *Cuidado:* Puede ser proxy de Grade

3. **FICO Score (-0.25 a -0.3 corr)**
   - Score de crédito tradicional
   - Menor score → mayor riesgo
   - Range típico: 650-800 para aprobados

4. **DTI - Debt-to-Income (0.15-0.2 corr)**
   - % de ingresos dedicados a deudas
   - DTI > 35% = alto riesgo
   - Formula: `monthly_debt / monthly_income`

5. **Revolving Utilization (0.10-0.15 corr)**
   - % de crédito utilizado
   - High utilization (>70%) = señal de estrés financiero
   - Formula: `revol_balance / revol_limit`

**Features engineeradas importantes:**
```python
# Ratios
loan_to_income = loan_amnt / annual_inc
installment_to_income = (installment * 12) / annual_inc

# Antigüedad
credit_history_years = (issue_date - earliest_cr_line) / 365

# Interacciones
grade_x_amount = grade_numeric * loan_amnt  # Alto riesgo + préstamo grande
```

---

### 5. ¿Cómo manejas missing data en variables financieras?

**Respuesta estratégica:**

**1. Análisis de Missingness:**
```python
# Verificar patrón de missing
missing_corr = df.isnull().corr()

# ¿Es Missing At Random (MAR) o Not At Random (MNAR)?
# MNAR: Missing indica algo (ej: no reportar ingresos = bajo ingreso)
```

**2. Estrategias por tipo de variable:**

**Income (annual_inc):**
```python
# Opción A: Imputar con mediana por grupo
df['annual_inc_filled'] = df.groupby('emp_length')['annual_inc'].transform(
    lambda x: x.fillna(x.median())
)

# Opción B: Crear flag + imputar
df['annual_inc_missing'] = df['annual_inc'].isnull().astype(int)
df['annual_inc_filled'] = df['annual_inc'].fillna(df['annual_inc'].median())
```

**Employment Length:**
```python
# Missing puede significar desempleado
df['emp_length_years'] = df['emp_length_years'].fillna(0)
df['emp_length_missing'] = df['emp_length'].isnull().astype(int)
```

**Revolving Balance:**
```python
# Missing podría ser "sin crédito revolvente"
df['revol_bal_filled'] = df['revol_bal'].fillna(0)
df['has_revol_bal'] = (df['revol_bal'].notnull() & (df['revol_bal'] > 0)).astype(int)
```

**3. Validación:**
```python
# Comparar performance con/sin missing features
model_with = train_model(df_with_missing_features)
model_without = train_model(df_without_missing_features)

# Si similar → eliminar features con >50% missing
```

**Regla de oro:** 
- < 5% missing → Imputar con mediana/moda
- 5-30% missing → Crear flag + imputar
- \> 50% missing → Considerar eliminar (a menos que sea muy predictiva)

---

## Interpretabilidad y SHAP

### 6. ¿Qué es SHAP y por qué es importante en lending?

**Respuesta:**

**SHAP (SHapley Additive exPlanations):**
Método para explicar predicciones de ML basado en teoría de juegos.

**Cómo funciona:**
```python
import shap

# Entrenar modelo
model = lgb.LGBMClassifier()
model.fit(X_train, y_train)

# Crear explainer
explainer = shap.TreeExplainer(model)

# Explicar predicción individual
shap_values = explainer.shap_values(X_test[0])

# Interpretación:
# shap_values[feature] = contribución de ese feature a la predicción
```

**Ejemplo:**
```
Cliente A: P(default) = 25%

SHAP values:
- Base prediction: 20%
- FICO Score (720): -5%  ← Reduce riesgo
- DTI (35%): +8%          ← Aumenta riesgo
- Loan Amount ($15k): +2%
= 25% total
```

**Por qué es crítico en lending:**

1. **Regulaciones (Reg B, ECOA):**
   - Cliente tiene derecho a saber por qué fue rechazado
   - "Adverse Action Notice" debe dar razones específicas

2. **Model Risk Management (SR 11-7):**
   - Reguladores exigen entender decisiones del modelo
   - SHAP documenta qué features importan

3. **Confianza del negocio:**
   - Loan officers entienden las decisiones
   - Puede overrride el modelo si hay contexto adicional

4. **Debugging:**
   - Detectar si el modelo usa proxies de grupos protegidos
   - Identificar data leakage

**Ventajas de SHAP sobre otros métodos:**
- ✅ Consistente (property from game theory)
- ✅ Funciona con cualquier modelo (model-agnostic)
- ✅ Explicaciones locales (cada predicción) y globales (feature importance general)
- ✅ Visualizaciones claras

---

### 7. ¿Cómo explicarías una decisión de rechazo a un cliente?

**Respuesta (ejemplo real):**

**Escenario:**
Cliente rechazado con P(default) = 35%

**Adverse Action Notice (requerido por ley):**

```
Estimado [Cliente],

Lamentamos informar que su solicitud de préstamo ha sido denegada.

RAZONES PRINCIPALES (en orden de impacto):

1. Debt-to-Income Ratio Alto (42%)
   → Su ratio deuda/ingreso excede nuestro umbral de 35%
   → Mejora: Reducir deudas existentes o aumentar ingresos

2. Historial de Pagos Tardíos
   → 3 pagos tardíos en los últimos 24 meses
   → Mejora: Mantener pagos puntuales por 12+ meses

3. Alta Utilización de Crédito (85%)
   → Está usando 85% de su límite de crédito disponible
   → Mejora: Reducir saldos a <30% del límite

Su FICO score (680) está dentro del rango aceptable.

PRÓXIMOS PASOS:
- Puede re-aplicar en 6 meses
- Considere un co-solicitante
- Contacte [número] para asesoría financiera gratuita

Fuente: Decisión basada en modelo estadístico validado
```

**Código para generar explicación:**
```python
def generate_adverse_action_notice(customer_features, shap_values, threshold=0.3):
    """
    Genera razones específicas de rechazo
    """
    # Top 3 features que aumentan riesgo
    risk_factors = sorted(
        [(feat, val) for feat, val in zip(feature_names, shap_values) if val > 0],
        key=lambda x: x[1],
        reverse=True
    )[:3]
    
    reasons = []
    for feature, impact in risk_factors:
        reason = {
            'feature': feature,
            'impact': impact,
            'value': customer_features[feature],
            'recommendation': get_improvement_recommendation(feature)
        }
        reasons.append(reason)
    
    return reasons
```

---

## Fairness y Ética

### 8. ¿Cómo garantizas fairness en tu modelo?

**Respuesta completa:**

**1. Análisis de Disparate Impact (80% Rule):**
```python
# Comparar approval rates entre grupos
approval_rate_male = y_pred[gender == 'male'].mean()
approval_rate_female = y_pred[gender == 'female'].mean()

disparate_impact = approval_rate_female / approval_rate_male

# Pasar si DI >= 0.8
assert disparate_impact >= 0.8, "Fails 80% rule"
```

**2. Métricas de Fairness:**

**Demographic Parity:**
- P(Y=1 | Male) ≈ P(Y=1 | Female)
- Tasas de aprobación similares entre grupos

**Equal Opportunity:**
- TPR_male ≈ TPR_female
- Entre buenos pagadores, probabilidad de aprobación similar

**Equalized Odds:**
- TPR_male ≈ TPR_female AND FPR_male ≈ FPR_female
- Errores balanceados entre grupos

**3. Técnicas de Mitigación:**

**Pre-processing:**
```python
# Reweighting: dar más peso a grupos subrepresentados
from aif360.algorithms.preprocessing import Reweighing

reweigher = Reweighing(unprivileged_groups=[{'gender': 0}],
                       privileged_groups=[{'gender': 1}])
dataset_transformed = reweigher.fit_transform(dataset)
```

**In-processing:**
```python
# Adversarial debiasing
from aif360.algorithms.inprocessing import AdversarialDebiasing

model = AdversarialDebiasing(
    unprivileged_groups=[{'gender': 0}],
    privileged_groups=[{'gender': 1}],
    debias=True
)
```

**Post-processing:**
```python
# Threshold optimization por grupo
threshold_male = 0.5
threshold_female = 0.45  # Ajustado para igualar approval rate

y_pred_male = (y_proba[gender == 'male'] > threshold_male).astype(int)
y_pred_female = (y_proba[gender == 'female'] > threshold_female).astype(int)
```

**4. Documentación de Compliance:**
```python
from src.utils.fairness import FairnessAnalyzer

analyzer = FairnessAnalyzer(protected_attributes=['gender', 'race', 'age'])
fairness_report = analyzer.fairness_report(y_true, y_pred, y_proba, demographics)

# Genera reporte para reguladores
compliance_doc = analyzer.compliance_summary(fairness_report)
```

**5. Ongoing Monitoring:**
- Dashboards de fairness en producción
- Alertas si DI < 0.8
- A/B testing de mitigaciones
- Auditorías trimestrales

**Trade-off crítico:**
Optimizar fairness puede reducir accuracy. Ejemplo:
- Modelo original: AUC=0.78, DI=0.72 ❌
- Modelo debiased: AUC=0.75, DI=0.82 ✅

**Decisión:** Aceptar 3% de accuracy loss por compliance.

---

### 9. ¿Qué features NO debes usar y por qué?

**Respuesta:**

**Atributos Protegidos (PROHIBIDOS por ECOA):**
- ❌ Race / Ethnicity
- ❌ Gender
- ❌ Religion
- ❌ National Origin
- ❌ Marital Status
- ❌ Age (con excepciones limitadas)

**Proxies de Atributos Protegidos:**
Features que correlacionan fuertemente con protected attributes:

1. **ZIP Code:**
   ```python
   # Problema: ZIP code correlaciona con race (redlining histórico)
   # Solución: Usar city-level aggregates o eliminar
   ```

2. **First Name:**
   ```python
   # Problema: Nombres como "Jamal" vs "Greg" correlacionan con race
   # Solución: No usar nombres
   ```

3. **Specific Occupations:**
   ```python
   # Problema: "Nurse" correlaciona con gender
   # Solución: Agrupar en categorías amplias
   ```

**Features con Data Leakage:**
- ❌ `loan_status` (es el target)
- ❌ `total_payment` (conocido solo después)
- ❌ `recoveries` (conocido solo en default)

**Features de Baja Calidad:**
- ❌ IDs, URLs, descriptions (no predictivos)
- ❌ Features con >70% missing
- ❌ Features constantes o casi-constantes

**Validación:**
```python
# Detectar proxies automáticamente
from aif360.metrics import BinaryLabelDatasetMetric

def check_for_proxies(X, protected_attr):
    """
    Detecta features que correlacionan fuertemente con atributo protegido
    """
    correlations = X.corrwith(protected_attr)
    high_corr = correlations[abs(correlations) > 0.3]
    
    if len(high_corr) > 0:
        print(f"⚠️ Posibles proxies detectados:")
        print(high_corr)
    
    return high_corr
```

---

## Métricas de Negocio

### 10. ¿Qué métricas de negocio usarías para evaluar el modelo?

**Respuesta (adaptada a stakeholders):**

**Para CEO/CFO:**

1. **Expected Profit:**
```python
# Profit = (Intereses de buenos - Pérdidas de malos)
approved_loans = y_pred == 1

# Buenos aprobados
good_approved = ((y_true == 0) & approved_loans).sum()
profit_from_good = good_approved * avg_interest_revenue

# Malos aprobados (defaults)
bad_approved = ((y_true == 1) & approved_loans).sum()
loss_from_bad = bad_approved * avg_loan_amount * (1 - recovery_rate)

total_profit = profit_from_good - loss_from_bad
```

2. **Default Rate en Aprobados:**
```python
# % de préstamos aprobados que entran en default
default_rate = y_true[approved_loans].mean()

# Target: <15% (varía por risk appetite)
```

3. **Approval Rate:**
```python
# % de solicitudes aprobadas
approval_rate = approved_loans.mean()

# Balancear: Mayor approval = más revenue, pero más riesgo
```

**Para Product Manager:**

4. **Bad Rate at Target Volume:**
```python
# Si aprobamos 70% de solicitudes, ¿qué % son malos?
target_approval_rate = 0.70
threshold = np.quantile(y_proba, 1 - target_approval_rate)

y_pred_at_target = (y_proba > threshold).astype(int)
bad_rate = y_true[y_pred_at_target == 1].mean()
```

5. **Revenue vs Risk Curve:**
```python
# Variar threshold y plotear trade-off
for threshold in np.arange(0.1, 0.9, 0.05):
    y_pred_t = (y_proba > threshold).astype(int)
    
    volume = y_pred_t.sum()
    default_rate = y_true[y_pred_t == 1].mean()
    revenue = volume * avg_loan_amount * avg_interest_rate
    losses = volume * default_rate * avg_loan_amount
    
    profit = revenue - losses
    
    # Plot: X=default_rate, Y=profit
```

**Para Risk Team:**

6. **KS Statistic (Kolmogorov-Smirnov):**
```python
# Mide separación entre distribuciones de buenos y malos
from scipy.stats import ks_2samp

good_scores = y_proba[y_true == 0]
bad_scores = y_proba[y_true == 1]

ks_stat, p_value = ks_2samp(good_scores, bad_scores)

# KS > 0.3 = buena separación
# KS > 0.5 = excelente separación
```

7. **Gini Coefficient:**
```python
# Relacionado con AUC: Gini = 2*AUC - 1
gini = 2 * roc_auc - 1

# Gini > 0.4 = aceptable
# Gini > 0.6 = muy bueno
```

---

## Deployment y Compliance

### 11. ¿Cómo deployarías este modelo cumpliendo regulaciones?

**Respuesta:**

**1. API con Explicaciones:**
```python
from fastapi import FastAPI
from pydantic import BaseModel
import shap

app = FastAPI()

class LoanApplication(BaseModel):
    annual_inc: float
    dti: float
    fico_score: int
    loan_amnt: float
    # ... más features

class PredictionResponse(BaseModel):
    approved: bool
    default_probability: float
    risk_category: str  # Low, Medium, High
    explanations: List[Dict]  # Top factors
    adverse_action_code: Optional[str]

@app.post("/predict", response_model=PredictionResponse)
async def predict_credit_risk(application: LoanApplication):
    # Preprocesar
    features = preprocess(application)
    
    # Predecir
    proba = model.predict_proba([features])[0][1]
    approved = proba < THRESHOLD
    
    # SHAP explanations
    shap_values = explainer.shap_values([features])
    top_factors = get_top_shap_factors(shap_values, features, n=5)
    
    # Adverse action si rechazado
    adverse_code = None if approved else generate_adverse_action_code(top_factors)
    
    return PredictionResponse(
        approved=approved,
        default_probability=proba,
        risk_category=categorize_risk(proba),
        explanations=top_factors,
        adverse_action_code=adverse_code
    )
```

**2. Model Governance:**

```python
# Model Card (documenta todo sobre el modelo)
model_card = {
    "model_details": {
        "name": "Credit Scoring Model v2.1",
        "version": "2.1",
        "date": "2024-01-15",
        "type": "LightGBM Classifier",
        "author": "Data Science Team"
    },
    "intended_use": {
        "primary": "Assess credit risk for unsecured personal loans",
        "out_of_scope": "Small business loans, mortgages"
    },
    "training_data": {
        "source": "Lending Club 2007-2018",
        "size": "2.2M loans",
        "time_period": "2007-2018",
        "preprocessing": "See preprocessing.py v2.1"
    },
    "performance": {
        "AUC": 0.76,
        "KS": 0.45,
        "Gini": 0.52,
        "Calibration": "Isotonic regression applied"
    },
    "fairness": {
        "disparate_impact_gender": 0.88,
        "disparate_impact_age": 0.92,
        "mitigation": "Threshold optimization by group"
    },
    "limitations": {
        "performance_degrades": "For loan amounts > $40k",
        "cold_start": "New credit users (thin file)"
    },
    "monitoring": {
        "drift_detection": "Monthly PSI check",
        "retraining": "Quarterly with new data",
        "a_b_testing": "20% shadow mode"
    }
}
```

**3. Monitoring & Alerting:**
```python
# Dashboard metrics (actualizados diariamente)
monitoring_metrics = {
    # Performance
    "approval_rate_7d": 0.68,
    "default_rate_approved_30d": 0.12,
    "avg_default_probability": 0.18,
    
    # Fairness
    "disparate_impact_gender_7d": 0.86,
    "demographic_parity_diff_age": 0.05,
    
    # Drift
    "psi_fico_score": 0.08,  # < 0.1 = no drift
    "psi_dti": 0.15,         # 0.1-0.25 = moderate drift
    
    # Business
    "revenue_impact_vs_baseline": "+$2.3M",
    "false_negative_cost_7d": "$180K"
}

# Alertas automáticas
if monitoring_metrics["disparate_impact_gender_7d"] < 0.8:
    send_alert("⚠️ Disparate Impact below threshold!")
    
if monitoring_metrics["psi_dti"] > 0.25:
    send_alert("⚠️ Significant drift detected in DTI feature")
```

**4. Audit Trail:**
```python
# Loguear CADA decisión
def log_decision(application_id, features, prediction, explanation):
    log_entry = {
        "timestamp": datetime.now(),
        "application_id": application_id,
        "features": features,
        "model_version": "2.1",
        "default_probability": prediction,
        "approved": prediction < THRESHOLD,
        "shap_values": explanation,
        "threshold_used": THRESHOLD,
        "user_id": current_user_id
    }
    
    # Guardar en database inmutable (para auditorías)
    audit_db.insert(log_entry)
```

**5. Human-in-the-Loop:**
```python
# Casos que requieren revisión manual
def requires_manual_review(proba, features):
    """
    Decisiones cerca del threshold necesitan review
    """
    if abs(proba - THRESHOLD) < 0.05:  # Zona gris
        return True
    
    if features['loan_amnt'] > 35000:  # Préstamos grandes
        return True
    
    if features['credit_history_years'] < 1:  # Thin file
        return True
    
    return False

# En producción
if requires_manual_review(proba, features):
    send_to_underwriter_queue(application)
else:
    auto_decision(proba < THRESHOLD)
```

---

## 💡 Tips para la Entrevista

### Demuestra que entiendes el negocio:
✅ "El objetivo no es maximizar AUC, es maximizar profit mientras cumplimos regulaciones"
✅ "Un modelo con 75% AUC pero fair es mejor que uno de 80% AUC con sesgo"
✅ "Fairness no es solo ético, es legal - violaciones cuestan millones en multas"

### Menciona regulaciones específicas:
- ECOA (Equal Credit Opportunity Act)
- FCRA (Fair Credit Reporting Act)
- Regulation B (12 CFR 1002)
- SR 11-7 (Model Risk Management)

### Habla de trade-offs:
- Approval rate vs Default rate
- Accuracy vs Fairness
- Interpretability vs Performance
- Automation vs Human review

---

**¡Prepárate para brillar en entrevistas de fintech! 🌟**
