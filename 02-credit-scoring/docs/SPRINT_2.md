# 📅 Sprint 2: Modelado + Interpretabilidad (Semana 5)

## 🎯 Objetivos del Sprint
- Entrenar múltiples modelos (Logistic Regression, LightGBM)
- Hyperparameter tuning
- Implementar SHAP para explicabilidad
- Calibración de probabilidades
- Selección del mejor modelo

---

## Día 1-3: Modelado Baseline y Avanzado

### ✅ Checklist de Tareas

#### 1. Modelo Baseline: Logistic Regression

**¿Por qué empezar con Logistic Regression?**
- ✅ Interpretable por naturaleza (coefficients = importancia)
- ✅ Rápido de entrenar
- ✅ Establece baseline sólido
- ✅ Requerido por reguladores (simple = explicable)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

# Entrenar baseline
baseline_model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',  # Maneja desbalanceo
    random_state=42
)

baseline_model.fit(X_train_scaled, y_train)

# Evaluar
y_val_pred = baseline_model.predict(X_val_scaled)
y_val_proba = baseline_model.predict_proba(X_val_scaled)[:, 1]

print("Logistic Regression - Baseline:")
print(f"ROC-AUC: {roc_auc_score(y_val, y_val_proba):.4f}")
print(classification_report(y_val, y_val_pred, target_names=['Good', 'Bad']))
```

**Resultados esperados:**
- ROC-AUC: 0.65-0.70
- Interpretable pero performance limitado

---

#### 2. LightGBM: Modelo Principal

**¿Por qué LightGBM para credit scoring?**
- ✅ Excelente con datos tabulares
- ✅ Rápido entrenamiento
- ✅ Feature importance nativo
- ✅ Compatible con SHAP
- ✅ Maneja categóricas directamente

```python
from src.models.lightgbm_model import CreditScoringLGBM

# Crear modelo
lgbm_model = CreditScoringLGBM(params={
    'num_leaves': 31,
    'learning_rate': 0.05,
    'scale_pos_weight': 4.0,  # Ajustar según default rate
    'min_child_samples': 20
})

# Entrenar
evals_result = lgbm_model.train(
    X_train, y_train,
    X_val, y_val,
    num_boost_round=1000,
    early_stopping_rounds=50
)

# Evaluar
metrics = lgbm_model.evaluate(X_test, y_test, dataset_name="Test")

# Feature importance
lgbm_model.plot_feature_importance(top_n=20)
```

**Resultados esperados:**
- ROC-AUC: 0.75-0.78
- Mejor que baseline en todas las métricas

---

#### 3. Hyperparameter Tuning

```python
from sklearn.model_selection import RandomizedSearchCV
import lightgbm as lgb

# Grid de hiperparámetros
param_grid = {
    'num_leaves': [31, 50, 63],
    'max_depth': [-1, 10, 20],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 500, 1000],
    'min_child_samples': [20, 50, 100],
    'scale_pos_weight': [3.0, 4.0, 5.0]
}

# LightGBM classifier
lgb_estimator = lgb.LGBMClassifier(
    objective='binary',
    boosting_type='gbdt',
    random_state=42
)

# Random search
random_search = RandomizedSearchCV(
    lgb_estimator,
    param_distributions=param_grid,
    n_iter=20,
    scoring='roc_auc',
    cv=3,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print("Mejores hiperparámetros:")
print(random_search.best_params_)
print(f"Mejor ROC-AUC: {random_search.best_score_:.4f}")

# Entrenar con mejores parámetros
best_model = CreditScoringLGBM(params=random_search.best_params_)
best_model.train(X_train, y_train, X_val, y_val)
```

---

## Día 4-5: Interpretabilidad con SHAP

### 🔍 ¿Por qué SHAP es crítico en lending?

**Regulaciones que requieren explicabilidad:**
- **ECOA (Equal Credit Opportunity Act):** Cliente tiene derecho a saber por qué fue rechazado
- **FCRA (Fair Credit Reporting Act):** Adverse action notice debe incluir razones específicas
- **Regulation B:** Requiere disclosure de factores principales

### Implementación de SHAP

```python
import shap

# 1. Crear explainer
lgbm_model.explain_with_shap(X_train, n_samples=100)

# 2. SHAP Summary Plot (importancia global)
lgbm_model.plot_shap_summary(X_test, max_display=20)

# 3. Explicación individual
sample_good = X_test[y_test == 0].sample(1, random_state=42)
sample_bad = X_test[y_test == 1].sample(1, random_state=42)

# Good loan
print("\\nExplicación - Good Loan:")
explanation_good = lgbm_model.explain_prediction(sample_good)
print(f"Predicted probability: {explanation_good['probability']:.2%}")
print("\\nTop factors:")
for factor in explanation_good['top_factors'][:5]:
    print(f"  {factor['feature']}: {factor['value']:.2f} -> {factor['impact']}")

# Bad loan
print("\\nExplicación - Bad Loan:")
explanation_bad = lgbm_model.explain_prediction(sample_bad)
print(f"Predicted probability: {explanation_bad['probability']:.2%}")
print("\\nTop factors:")
for factor in explanation_bad['top_factors'][:5]:
    print(f"  {factor['feature']}: {factor['value']:.2f} -> {factor['impact']}")

# 4. Waterfall plot
lgbm_model.plot_shap_waterfall(sample_bad)
```

### Interpretación de SHAP Values

```python
# SHAP value positivo → aumenta riesgo de default
# SHAP value negativo → disminuye riesgo de default

# Ejemplo:
# Feature: grade_numeric = 5 (Grade E)
# SHAP value: +0.15
# Interpretación: "Grade E aumenta la probabilidad de default en ~15%"

# Feature: fico_score = 720
# SHAP value: -0.08
# Interpretación: "FICO de 720 reduce probabilidad de default en ~8%"
```

---

## Día 6-7: Calibración y Threshold

### 📊 Calibración de Probabilidades

**¿Por qué calibrar?**
- Modelo puede ser discriminativo (AUC alto) pero mal calibrado
- Probabilidades calibradas = confianza real en predicciones
- Importante para pricing (tasa de interés basada en probabilidad)

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

# Evaluar calibración antes
y_val_proba_uncalibrated = lgbm_model.predict_proba(X_val)

prob_true, prob_pred = calibration_curve(
    y_val, y_val_proba_uncalibrated, n_bins=10
)

plt.figure(figsize=(10, 6))
plt.plot(prob_pred, prob_true, marker='o', label='LightGBM (uncalibrated)')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect calibration')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title('Calibration Curve', fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Calibrar con Isotonic Regression
from sklearn.isotonic import IsotonicRegression

calibrator = IsotonicRegression(out_of_bounds='clip')
calibrator.fit(y_val_proba_uncalibrated, y_val)

# Aplicar calibración
y_test_proba_calibrated = calibrator.transform(lgbm_model.predict_proba(X_test))

# Evaluar
from sklearn.metrics import brier_score_loss

brier_uncalibrated = brier_score_loss(y_test, lgbm_model.predict_proba(X_test))
brier_calibrated = brier_score_loss(y_test, y_test_proba_calibrated)

print(f"Brier Score (uncalibrated): {brier_uncalibrated:.4f}")
print(f"Brier Score (calibrated): {brier_calibrated:.4f}")
print(f"Improvement: {((brier_uncalibrated - brier_calibrated)/brier_uncalibrated)*100:.1f}%")
```

### 🎯 Threshold Optimization

```python
# Encontrar threshold óptimo según objetivo de negocio

from sklearn.metrics import precision_recall_curve, f1_score

# Opción 1: Maximizar F1
precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_proba_calibrated)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

optimal_idx = np.argmax(f1_scores)
optimal_threshold_f1 = thresholds[optimal_idx]

print(f"Optimal threshold (F1): {optimal_threshold_f1:.3f}")
print(f"F1-Score: {f1_scores[optimal_idx]:.4f}")
print(f"Precision: {precisions[optimal_idx]:.4f}")
print(f"Recall: {recalls[optimal_idx]:.4f}")

# Opción 2: Minimizar costo de negocio
def business_cost(y_true, y_pred_proba, threshold, 
                  cost_fp=1, cost_fn=5, revenue_tp=10):
    """
    Calcula costo de negocio.
    
    - FP (false positive): Aprobamos préstamo que debería rechazarse
      → Cliente default, perdemos dinero
    - FN (false negative): Rechazamos préstamo que deberíamos aprobar
      → Perdemos intereses potenciales
    - TP (true positive): Rechazamos correctamente
      → Ahorramos pérdida
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    
    # Costo total
    total_cost = (fp * cost_fp) + (fn * cost_fn)
    
    # Revenue de aprobaciones correctas
    total_revenue = tn * revenue_tp
    
    # Profit = Revenue - Cost
    profit = total_revenue - total_cost
    
    return profit, {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}

# Probar diferentes thresholds
thresholds_to_test = np.arange(0.1, 0.9, 0.01)
results = []

for threshold in thresholds_to_test:
    profit, confusion = business_cost(
        y_val, y_val_proba_calibrated, threshold,
        cost_fp=100,    # Costo de aprobar mal préstamo
        cost_fn=500,    # Costo de rechazar buen préstamo
        revenue_tp=50   # Revenue por préstamo aprobado correctamente
    )
    
    results.append({
        'threshold': threshold,
        'profit': profit,
        **confusion
    })

results_df = pd.DataFrame(results)
optimal_threshold_business = results_df.loc[results_df['profit'].idxmax(), 'threshold']

print(f"\\nOptimal threshold (Business): {optimal_threshold_business:.3f}")
print(f"Max profit: ${results_df['profit'].max():,.0f}")

# Visualizar
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Profit vs threshold
axes[0].plot(results_df['threshold'], results_df['profit'], linewidth=2)
axes[0].axvline(optimal_threshold_business, color='red', linestyle='--', 
               label=f'Optimal: {optimal_threshold_business:.3f}')
axes[0].set_xlabel('Threshold')
axes[0].set_ylabel('Profit ($)')
axes[0].set_title('Business Profit vs Threshold', fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Confusion matrix components
axes[1].plot(results_df['threshold'], results_df['tn'], label='TN (approve good)', linewidth=2)
axes[1].plot(results_df['threshold'], results_df['fp'], label='FP (approve bad)', linewidth=2)
axes[1].plot(results_df['threshold'], results_df['fn'], label='FN (reject good)', linewidth=2)
axes[1].plot(results_df['threshold'], results_df['tp'], label='TP (reject bad)', linewidth=2)
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('Count')
axes[1].set_title('Confusion Matrix Components', fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 🎯 Objetivos Alcanzados - Checklist Final

Al terminar Sprint 2 debes tener:

- [ ] ✅ Baseline model (Logistic Regression) entrenado
- [ ] ✅ LightGBM model entrenado y optimizado
- [ ] ✅ Hyperparameter tuning completado
- [ ] ✅ Feature importance analizada
- [ ] ✅ SHAP values implementados (global y local)
- [ ] ✅ Explicaciones individuales generadas
- [ ] ✅ Modelo calibrado
- [ ] ✅ Threshold óptimo seleccionado
- [ ] ✅ Modelos guardados
- [ ] ✅ Documentación de decisiones

---

## 📊 Resultados Esperados

**Métricas típicas:**
- **Logistic Regression:** AUC 0.65-0.70
- **LightGBM:** AUC 0.75-0.78, Gini 0.50-0.56
- **Calibración:** Brier score ~0.15-0.18
- **Threshold:** 0.25-0.35 (dependiendo de objetivos de negocio)

**Features más importantes (típicamente):**
1. grade_numeric / subgrade_numeric
2. int_rate_clean
3. fico_score
4. dti
5. revol_util_clean

---

## 🚀 Próximos Pasos

En **Sprint 3** (Semana 6):
1. Análisis de fairness (Disparate Impact)
2. Mitigación de sesgos
3. API con explicaciones SHAP
4. Testing y deployment
5. Documentación final

---

## 💡 Tips Importantes

1. **SHAP es esencial:** No es opcional en credit scoring, es requerido
2. **Calibración importa:** Probabilidades mal calibradas = decisiones incorrectas
3. **Threshold ≠ 0.5:** Optimiza según negocio, no defaults
4. **Documenta todo:** Cada decisión debe ser justificable ante reguladores
5. **Balance interpretabilidad:** LightGBM + SHAP = mejor de ambos mundos

---

¡Sprint 2 completado! 🎉 
**Tienes modelos performantes Y explicables. Eso es lo que separa a los buenos de los excelentes ML Engineers.**
