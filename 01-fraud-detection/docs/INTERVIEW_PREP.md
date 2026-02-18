# 🎓 Preguntas de Entrevista - Detección de Fraude

## Índice
1. [Conceptos Fundamentales](#conceptos-fundamentales)
2. [Feature Engineering](#feature-engineering)
3. [Desbalanceo de Clases](#desbalanceo-de-clases)
4. [Métricas y Evaluación](#métricas-y-evaluación)
5. [Deployment y Producción](#deployment-y-producción)
6. [Casos de Negocio](#casos-de-negocio)

---

## Conceptos Fundamentales

### 1. ¿Cómo explicarías el problema de detección de fraude a un stakeholder no técnico?

**Respuesta:**
"La detección de fraude es como tener un guardia de seguridad que analiza cada transacción en milisegundos. Nuestro sistema usa patrones históricos para identificar transacciones sospechosas antes de que se completen. Por ejemplo, si una tarjeta se usa en Madrid a las 10am y luego en Nueva York a las 11am, el sistema detecta que esto es físicamente imposible y bloquea la transacción."

**Por qué es buena:**
- Usa analogías claras
- Da ejemplos concretos
- Explica el valor de negocio

---

### 2. ¿Por qué no usamos simplemente accuracy como métrica principal?

**Respuesta:**
"Con 99.8% de transacciones legítimas, un modelo que prediga 'legítimo' para TODO tendría 99.8% de accuracy pero sería completamente inútil - no detectaría ningún fraude. Necesitamos métricas que evalúen específicamente qué tan bien identificamos fraudes (recall) y cuántas de nuestras alertas son correctas (precision)."

**Profundización técnica:**
```python
# Ejemplo de "modelo tonto"
predictions = [0] * len(y_test)  # Predecir todo como legítimo
accuracy = accuracy_score(y_test, predictions)  # ~0.998
recall = recall_score(y_test, predictions)      # 0.0 ❌
```

**Trade-off clave:**
- Accuracy es engañosa en datos desbalanceados
- Precision-Recall balance es crítico
- ROC-AUC y PR-AUC son más informativos

---

### 3. ¿Qué es más costoso: un falso positivo o un falso negativo?

**Respuesta:**
"Depende del contexto de negocio:

**Falso Positivo** (bloquear transacción legítima):
- Costo: ~$1-5 por transacción
- Impacto: Cliente frustrado, llamada al call center, posible pérdida del cliente
- Recuperable: Sí, el cliente puede intentar de nuevo

**Falso Negativo** (dejar pasar fraude):
- Costo: ~$10-100+ por transacción (monto completo)
- Impacto: Pérdida financiera directa, daño reputacional
- Recuperable: Difícil, puede requerir proceso legal

En fintech típicamente FN cuesta 5-10x más que FP, por eso optimizamos recall manteniendo precision aceptable."

**Implementación:**
```python
# Costo total en producción
cost_fp = 2  # USD
cost_fn = 50  # USD
total_cost = (fp * cost_fp) + (fn * cost_fn)
```

---

## Feature Engineering

### 4. ¿Qué features creaste y por qué?

**Respuesta organizada:**

**1. Features Temporales:**
- `Hour`, `Day`: Fraudes tienen patrones horarios distintos
- `Hour_sin`, `Hour_cos`: Captura naturaleza cíclica del tiempo
- `Time_period`: night/morning/afternoon/evening

**2. Features de Amount:**
- `Amount_log`: Normaliza distribución sesgada
- `Amount_bin`: Categorías de riesgo
- Fraudes tienden a ser montos menores

**3. Features Agregadas de V1-V28:**
- `V_magnitude`: √(V1² + V2² + ... + V28²)
- `V_mean`, `V_std`: Estadísticas de comportamiento
- `V_negative_count`: Conteo de valores atípicos

**Razón:** Queremos que el modelo capture patrones complejos que las features individuales no revelan.

---

### 5. ¿Por qué las features V1-V28 están anónimas?

**Respuesta:**
"Por regulaciones de privacidad (GDPR, PCI-DSS). Los datos originales fueron transformados usando PCA (Principal Component Analysis) para:
1. Proteger información sensible del cliente
2. Reducir dimensionalidad
3. Mantener información predictiva

Las features originales probablemente incluían: ubicación de compra, tipo de comercio, historial de transacciones, características del dispositivo, etc."

---

## Desbalanceo de Clases

### 6. ¿Cómo manejaste el desbalanceo de clases (0.172% fraudes)?

**Respuesta completa:**

**Técnicas aplicadas:**

1. **Estratificación en Split:**
```python
train_test_split(..., stratify=y)  # Mantiene proporción
```

2. **Class Weight:**
```python
LogisticRegression(class_weight='balanced')
# Penaliza más los errores en clase minoritaria
```

3. **SMOTE (Synthetic Minority Oversampling):**
```python
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

4. **Threshold Tuning:**
```python
# En vez de 0.5, usamos threshold óptimo
optimal_threshold = 0.3  # Más sensible a fraudes
```

**⚠️ CUIDADO con SMOTE:**
- ✅ Aplicar SOLO en train (nunca en val/test)
- ✅ Validar que no genera overfitting
- ❌ No crear samples sintéticos de datos reales

---

### 7. ¿Por qué SMOTE puede ser problemático?

**Respuesta:**
"SMOTE crea samples sintéticos interpolando entre fraudes reales. Problemas:

1. **Overfitting:** Puede crear patrones artificiales
2. **Ruido:** Si hay outliers, SMOTE los amplifica
3. **Realismo:** Los fraudes sintéticos pueden no representar fraudes reales
4. **Interpretabilidad:** Dificulta explicar decisiones del modelo

**Alternativas:**
- Random undersampling de mayoría
- Class weights (preferido en producción)
- Anomaly detection (Isolation Forest, Autoencoders)
- Ensemble methods balanceados"

---

## Métricas y Evaluación

### 8. ¿Cuál es la diferencia entre ROC-AUC y PR-AUC?

**Respuesta técnica:**

**ROC-AUC (Receiver Operating Characteristic):**
- Grafica TPR vs FPR
- Buena para datasets balanceados
- Valor: 0.5 (random) a 1.0 (perfecto)
- Insensible a desbalanceo de clases

**PR-AUC (Precision-Recall):**
- Grafica Precision vs Recall
- **Mejor para datos desbalanceados** ← Nuestro caso
- Más estricta: penaliza falsos positivos
- Valor típico en fraud: 0.7-0.9

**Ejemplo:**
```python
# Mismo modelo, métricas diferentes
roc_auc = 0.97  # Parece excelente
pr_auc = 0.75   # Más realista para fraud detection
```

**Regla:** Para fraud detection, **PR-AUC es más confiable** que ROC-AUC.

---

### 9. ¿Cómo seleccionaste el threshold de clasificación?

**Respuesta estructurada:**

**1. Análisis de Trade-offs:**
```python
# Probar múltiples thresholds
for threshold in [0.3, 0.4, 0.5, 0.6]:
    y_pred = (y_proba >= threshold)
    print(f"Threshold {threshold}:")
    print(f"  Precision: {precision_score(y_true, y_pred)}")
    print(f"  Recall: {recall_score(y_true, y_pred)}")
```

**2. Optimización según objetivo:**
- **Max F1-Score:** Balance precision-recall
- **Min Cost:** Según costos FP/FN de negocio
- **Max Recall con Precision >= 0.8:** Detectar fraudes sin saturar call center

**3. Validación en datos reales:**
```python
# Threshold óptimo en validación
optimal_threshold = 0.35

# Verificar en test set
y_test_pred = (y_test_proba >= optimal_threshold)
```

**Respuesta corta para entrevista:**
"Analicé la curva precision-recall para diferentes thresholds y seleccioné 0.35 porque maximiza F1-score mientras mantiene precision > 85%, minimizando falsos positivos que molestan a clientes."

---

### 10. ¿Qué métricas presentarías a un Product Manager?

**Respuesta (adaptada al negocio):**

**Para PM:**
1. **Fraud Detection Rate:** 87% de fraudes detectados
2. **False Alert Rate:** Solo 2% de transacciones legítimas bloqueadas
3. **Savings:** $500K/mes en fraudes prevenidos
4. **Customer Impact:** 1,500 alertas/día requieren revisión manual

**Para Executives:**
- ROI: Cada $1 invertido ahorra $15 en fraudes
- Comparación con competencia
- Reducción en chargebacks

**Para Data Science Team:**
- ROC-AUC: 0.97
- PR-AUC: 0.78
- F1-Score: 0.85
- Model latency: 45ms

**Lección:** Adapta métricas a tu audiencia - mismo modelo, diferentes lenguajes.

---

## Deployment y Producción

### 11. ¿Cómo llevarías este modelo a producción?

**Respuesta completa:**

**1. API REST con FastAPI:**
```python
@app.post("/predict")
async def predict_fraud(transaction: Transaction):
    # Preprocesar
    features = preprocess(transaction)
    
    # Predecir
    fraud_prob = model.predict_proba([features])[0][1]
    
    # Decisión
    is_fraud = fraud_prob >= THRESHOLD
    
    return {
        "fraud_probability": fraud_prob,
        "is_fraud": is_fraud,
        "latency_ms": latency
    }
```

**2. Dockerización:**
```dockerfile
FROM python:3.9-slim
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . /app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0"]
```

**3. Monitoreo:**
- Latencia < 100ms
- Model drift detection
- A/B testing vs baseline
- Alertas si precision/recall degradan

**4. CI/CD:**
- Tests automáticos
- Validation set metrics como gates
- Rollback automático si fallan checks

---

### 12. ¿Qué es model drift y cómo lo detectarías?

**Respuesta:**

**Model Drift:** Degradación del modelo porque los patrones de fraude cambian.

**Tipos:**
1. **Data Drift:** Distribución de features cambia
2. **Concept Drift:** Relación X→Y cambia (nuevos tipos de fraude)

**Detección:**
```python
# Monitorear métricas en producción
if current_month_precision < baseline_precision - 0.05:
    alert("Model degradation detected")
    
# Comparar distribuciones
from scipy.stats import ks_2samp
stat, p_value = ks_2samp(train_amounts, production_amounts)
if p_value < 0.05:
    alert("Data drift in Amount feature")
```

**Soluciones:**
- Reentrenamiento periódico (mensual)
- Online learning
- Ensemble con modelo nuevo + viejo
- Human-in-the-loop para casos ambiguos

---

## Casos de Negocio

### 13. Un ejecutivo pregunta: "¿Por qué no bloqueamos simplemente todas las transacciones sospechosas?"

**Respuesta diplomática:**

"Entiendo la preocupación por prevenir fraudes. El desafío es que 'sospechoso' es un espectro, no binario. Si bloqueamos demasiado:

**Escenario actual (threshold 0.35):**
- ✅ Detectamos 87% de fraudes
- ⚠️ Bloqueamos 2% de transacciones legítimas = 5,700 clientes/día frustrados

**Si bajamos threshold a 0.1 (más agresivo):**
- ✅ Detectamos 95% de fraudes (+8%)
- ❌ Bloqueamos 15% de legítimas = 42,750 clientes/día
- ❌ Call center saturado
- ❌ Pérdida de clientes

**Recomendación:**
- Threshold actual balanceado
- Sistema de scoring: Alto riesgo → bloqueo automático, Medio riesgo → revisión manual, Bajo riesgo → aprobado
- ML + reglas de negocio + human review"

---

### 14. ¿Cómo validarías que el modelo funciona en producción antes de full rollout?

**Respuesta (experiencia real):**

**Fase 1: Shadow Mode (2 semanas)**
- Modelo corre en paralelo sin bloquear transacciones
- Comparamos predicciones vs sistema actual
- Validamos latencia y estabilidad

**Fase 2: A/B Test (4 semanas)**
- 10% de tráfico al nuevo modelo
- Comparar: Fraud detection rate, False positive rate, Revenue impact
- Métricas: Conversion rate, Customer complaints

**Fase 3: Gradual Rollout**
- Si A/B exitoso: 25% → 50% → 100%
- Rollback automático si métricas degradan
- Monitoreo 24/7

**Métricas de éxito:**
- ✅ Precision >= baseline
- ✅ Recall >= baseline + 5%
- ✅ Latency < 100ms p95
- ✅ No aumento en customer complaints

---

### 15. Un fraudster está adaptándose al modelo. ¿Qué haces?

**Respuesta estratégica:**

**Detección de adaptación:**
```python
# Monitorear fraudes que el modelo NO detectó
recent_missed_frauds = get_false_negatives(last_30_days)
patterns = analyze_patterns(recent_missed_frauds)

# ¿Nuevo modus operandi?
if patterns['similarity'] < 0.5:  # Fraudes muy diferentes
    alert("Possible adversarial adaptation")
```

**Contramedidas:**

1. **Reentrenamiento urgente:**
   - Incluir nuevos fraudes en training
   - Re-tune threshold

2. **Ensemble con reglas:**
   - ML model + reglas específicas
   - Ejemplo: "Si monto > $5000 Y país != usual → revisar"

3. **Anomaly detection:**
   - Isolation Forest para comportamientos nuevos
   - Autoencoders para patrones no vistos

4. **Human-in-the-loop:**
   - Casos ambiguos → revisión manual
   - Feedback mejora modelo

5. **Adversarial training:**
   - Entrenar con fraudes simulados
   - Red Team testing

**Lección:** Fraud detection es un juego de gato y ratón - requiere iteración constante.

---

## 🎯 Tips para la Entrevista

### Estructura STAR para respuestas
- **S**ituation: Contexto del problema
- **T**ask: Tu objetivo
- **A**ction: Qué hiciste
- **R**esult: Resultados con números

### Ejemplo:
"En mi proyecto de fraud detection (S), necesitaba mejorar recall sin saturar el call center (T). Implementé threshold tuning con análisis de costos y un sistema de scoring (A), logrando +12% en fraud detection con solo +1% en false positives (R)."

### Lo que buscan los entrevistadores
1. ✅ Pensamiento crítico sobre trade-offs
2. ✅ Conocimiento de negocio, no solo técnico
3. ✅ Capacidad de explicar conceptos complejos simple
4. ✅ Experiencia con producción, no solo notebooks
5. ✅ Humildad y ganas de aprender

### Red Flags a evitar
- ❌ "Mi modelo tiene 99% accuracy" (sin contexto)
- ❌ Solo hablar de algoritmos, no de valor de negocio
- ❌ No conocer limitaciones del approach
- ❌ No mencionar monitoreo en producción

---

## 📚 Estudio Adicional

**Papers:**
- "Learning from Imbalanced Data" - He & Garcia (2009)
- "Cost-Sensitive Learning" - Elkan (2001)

**Casos reales:**
- Stripe fraud detection pipeline
- PayPal ML for fraud prevention
- Airbnb trust & safety

---

**¡Prepárate bien y confía en tu proyecto! 💪**

Tu proyecto de fraud detection muestra habilidades de:
- ML Engineering
- Business understanding
- Production readiness
- Problem solving

**Eso es exactamente lo que buscan en fintechs. 🚀**
