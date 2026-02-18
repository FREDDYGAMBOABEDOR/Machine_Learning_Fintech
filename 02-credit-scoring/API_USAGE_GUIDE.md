# 🚀 Guía de Uso de la API de Credit Scoring

## 📋 Tabla de Contenidos
1. [Iniciar la API](#iniciar-la-api)
2. [Documentación Interactiva (Swagger)](#documentación-interactiva)
3. [Hacer Predicciones](#hacer-predicciones)
4. [Ejemplos Prácticos](#ejemplos-prácticos)
5. [Testing](#testing)
6. [Deployment](#deployment)

---

## 1. Iniciar la API

### Opción A: Desarrollo Local

```bash
# 1. Navegar a la carpeta del proyecto
cd 02-credit-scoring

# 2. Activar entorno
conda activate fraud-detection

# 3. Asegurarte que FastAPI está instalado
pip install fastapi uvicorn python-multipart

# 4. Iniciar servidor
cd src/api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Output esperado:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Started server process
INFO:     Waiting for application startup.
✅ Modelo y preprocessor cargados exitosamente
INFO:     Application startup complete.
```

⚠️ **IMPORTANTE:** La API intentará cargar modelos de `models/`. Si no tienes modelos entrenados aún, verás un error. **Salta a la sección "Sin modelos entrenados" abajo.**

---

### Opción B: Con Docker

```bash
# 1. Build imagen
docker build -t credit-scoring-api .

# 2. Ejecutar contenedor
docker run -p 8000:8000 credit-scoring-api
```

---

## 2. Documentación Interactiva (Swagger)

Una vez que la API está corriendo, abre tu navegador:

### 🌐 URLs Importantes:

1. **Swagger UI (Recomendado):** http://localhost:8000/docs
   - Documentación interactiva
   - Puedes probar la API directamente desde el navegador
   - Ve todos los endpoints y schemas

2. **ReDoc:** http://localhost:8000/redoc
   - Documentación alternativa (más limpia para leer)

3. **Root:** http://localhost:8000/
   - Info básica de la API

4. **Health Check:** http://localhost:8000/health
   - Verifica que la API está funcionando

---

## 3. Hacer Predicciones

### A. Desde Swagger UI (Más Fácil)

1. Ve a http://localhost:8000/docs
2. Click en **POST /predict**
3. Click en **"Try it out"**
4. Modifica el JSON de ejemplo:

```json
{
  "loan_amnt": 15000.0,
  "annual_inc": 60000.0,
  "dti": 18.5,
  "fico_score": 720.0,
  "int_rate": 12.5,
  "grade": "C",
  "emp_length_years": 5.0,
  "revol_util": 45.0,
  "installment": 450.0
}
```

5. Click en **"Execute"**
6. Ve la respuesta abajo

---

### B. Con curl (Terminal)

```bash
# Request de ejemplo
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 15000.0,
    "annual_inc": 60000.0,
    "dti": 18.5,
    "fico_score": 720.0,
    "int_rate": 12.5,
    "grade": "C",
    "emp_length_years": 5.0,
    "revol_util": 45.0,
    "installment": 450.0
  }'
```

**Respuesta esperada:**
```json
{
  "application_id": "a3f2b8c1",
  "approved": true,
  "default_probability": 0.18,
  "risk_category": "Medium",
  "confidence": 0.80,
  "top_factors": [
    {
      "feature": "grade_numeric",
      "value": 3.0,
      "shap_value": 0.05,
      "impact": "increases_risk"
    },
    {
      "feature": "fico_score",
      "value": 720.0,
      "shap_value": -0.08,
      "impact": "decreases_risk"
    },
    {
      "feature": "dti",
      "value": 18.5,
      "shap_value": 0.02,
      "impact": "increases_risk"
    }
  ],
  "adverse_action_reasons": null,
  "model_version": "1.0.0",
  "timestamp": "2024-02-17T13:30:00.123456"
}
```

---

### C. Con Python (Programático)

Crea un archivo `test_api.py`:

```python
import requests
import json

# URL de la API
API_URL = "http://localhost:8000"

# 1. Health check
response = requests.get(f"{API_URL}/health")
print("Health Check:")
print(json.dumps(response.json(), indent=2))

# 2. Predicción - Cliente de BAJO riesgo
good_client = {
    "loan_amnt": 10000.0,
    "annual_inc": 80000.0,
    "dti": 10.0,
    "fico_score": 750.0,
    "int_rate": 8.5,
    "grade": "B",
    "emp_length_years": 8.0,
    "revol_util": 20.0,
    "installment": 300.0
}

response = requests.post(f"{API_URL}/predict", json=good_client)
print("\n" + "="*60)
print("PREDICCIÓN - Cliente de Bajo Riesgo:")
print("="*60)
result = response.json()
print(f"Aprobado: {result['approved']}")
print(f"Probabilidad de default: {result['default_probability']:.2%}")
print(f"Categoría de riesgo: {result['risk_category']}")

print("\nTop 3 factores:")
for i, factor in enumerate(result['top_factors'][:3], 1):
    print(f"{i}. {factor['feature']}: {factor['impact']}")

# 3. Predicción - Cliente de ALTO riesgo
bad_client = {
    "loan_amnt": 25000.0,
    "annual_inc": 35000.0,
    "dti": 35.0,
    "fico_score": 620.0,
    "int_rate": 18.5,
    "grade": "F",
    "emp_length_years": 1.0,
    "revol_util": 85.0,
    "installment": 800.0
}

response = requests.post(f"{API_URL}/predict", json=bad_client)
print("\n" + "="*60)
print("PREDICCIÓN - Cliente de Alto Riesgo:")
print("="*60)
result = response.json()
print(f"Aprobado: {result['approved']}")
print(f"Probabilidad de default: {result['default_probability']:.2%}")
print(f"Categoría de riesgo: {result['risk_category']}")

if result['adverse_action_reasons']:
    print("\nRazones de rechazo:")
    for i, reason in enumerate(result['adverse_action_reasons'], 1):
        print(f"{i}. {reason}")
```

**Ejecutar:**
```bash
python test_api.py
```

---

## 4. Ejemplos Prácticos

### Ejemplo 1: Batch Processing (Múltiples solicitudes)

```python
import requests
import pandas as pd
from tqdm import tqdm

API_URL = "http://localhost:8000/predict"

# Leer CSV con solicitudes
applications = pd.read_csv('loan_applications.csv')

results = []

for _, row in tqdm(applications.iterrows(), total=len(applications)):
    application = {
        "loan_amnt": row['loan_amnt'],
        "annual_inc": row['annual_inc'],
        "dti": row['dti'],
        "fico_score": row['fico_score'],
        "int_rate": row['int_rate'],
        "grade": row['grade'],
        "emp_length_years": row['emp_length_years'],
        "revol_util": row['revol_util'],
        "installment": row['installment']
    }
    
    response = requests.post(API_URL, json=application)
    
    if response.status_code == 200:
        result = response.json()
        results.append({
            'application_id': result['application_id'],
            'approved': result['approved'],
            'probability': result['default_probability'],
            'risk_category': result['risk_category']
        })

# Guardar resultados
results_df = pd.DataFrame(results)
results_df.to_csv('predictions.csv', index=False)

print(f"\n✅ Procesadas {len(results)} solicitudes")
print(f"Aprobadas: {results_df['approved'].sum()}")
print(f"Rechazadas: {(~results_df['approved']).sum()}")
```

---

### Ejemplo 2: Dashboard Streamlit

Crea `dashboard.py`:

```python
import streamlit as st
import requests
import json

st.title("🏦 Credit Scoring Dashboard")

API_URL = "http://localhost:8000/predict"

# Sidebar con inputs
st.sidebar.header("Información del Solicitante")

loan_amnt = st.sidebar.number_input("Monto del Préstamo ($)", 1000, 50000, 15000)
annual_inc = st.sidebar.number_input("Ingreso Anual ($)", 20000, 200000, 60000)
dti = st.sidebar.slider("DTI (%)", 0.0, 50.0, 18.5)
fico_score = st.sidebar.slider("FICO Score", 300, 850, 720)
int_rate = st.sidebar.slider("Tasa de Interés (%)", 5.0, 30.0, 12.5)
grade = st.sidebar.selectbox("Grade", ["A", "B", "C", "D", "E", "F", "G"])
emp_length = st.sidebar.number_input("Años de Empleo", 0.0, 20.0, 5.0)
revol_util = st.sidebar.slider("Utilización Revolving (%)", 0.0, 100.0, 45.0)
installment = st.sidebar.number_input("Pago Mensual ($)", 50, 2000, 450)

if st.sidebar.button("🔍 Evaluar Solicitud"):
    
    application = {
        "loan_amnt": loan_amnt,
        "annual_inc": annual_inc,
        "dti": dti,
        "fico_score": fico_score,
        "int_rate": int_rate,
        "grade": grade,
        "emp_length_years": emp_length,
        "revol_util": revol_util,
        "installment": installment
    }
    
    with st.spinner("Evaluando..."):
        response = requests.post(API_URL, json=application)
    
    if response.status_code == 200:
        result = response.json()
        
        # Decisión
        if result['approved']:
            st.success(f"✅ APROBADO (ID: {result['application_id']})")
        else:
            st.error(f"❌ RECHAZADO (ID: {result['application_id']})")
        
        # Métricas
        col1, col2, col3 = st.columns(3)
        col1.metric("Probabilidad de Default", f"{result['default_probability']:.1%}")
        col2.metric("Categoría de Riesgo", result['risk_category'])
        col3.metric("Confianza", f"{result['confidence']:.1%}")
        
        # Explicaciones SHAP
        st.subheader("📊 Factores Principales")
        
        for factor in result['top_factors'][:5]:
            impact_color = "🔴" if factor['impact'] == "increases_risk" else "🟢"
            st.write(f"{impact_color} **{factor['feature']}**: {factor['value']:.2f} ({factor['impact']})")
        
        # Adverse action
        if result['adverse_action_reasons']:
            st.subheader("⚠️ Razones de Rechazo")
            for reason in result['adverse_action_reasons']:
                st.warning(reason)
    else:
        st.error(f"Error: {response.status_code}")
```

**Ejecutar dashboard:**
```bash
pip install streamlit
streamlit run dashboard.py
```

---

## 5. Testing

### Test Unitario de la API

Crea `tests/test_api.py`:

```python
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_root():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "name" in response.json()

def test_health():
    """Test health check"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data

def test_predict_good_client():
    """Test prediction for good client"""
    application = {
        "loan_amnt": 10000.0,
        "annual_inc": 80000.0,
        "dti": 10.0,
        "fico_score": 750.0,
        "int_rate": 8.5,
        "grade": "B",
        "emp_length_years": 8.0,
        "revol_util": 20.0,
        "installment": 300.0
    }
    
    response = client.post("/predict", json=application)
    assert response.status_code == 200
    
    data = response.json()
    assert "approved" in data
    assert "default_probability" in data
    assert data['approved'] == True  # Debería aprobar
    assert data['default_probability'] < 0.3  # Bajo riesgo

def test_predict_bad_client():
    """Test prediction for high-risk client"""
    application = {
        "loan_amnt": 30000.0,
        "annual_inc": 30000.0,
        "dti": 40.0,
        "fico_score": 600.0,
        "int_rate": 22.0,
        "grade": "G",
        "emp_length_years": 0.5,
        "revol_util": 95.0,
        "installment": 900.0
    }
    
    response = client.post("/predict", json=application)
    assert response.status_code == 200
    
    data = response.json()
    assert data['approved'] == False  # Debería rechazar
    assert data['adverse_action_reasons'] is not None

def test_invalid_input():
    """Test validation"""
    invalid_application = {
        "loan_amnt": "invalid",  # Debería ser float
        "annual_inc": 60000.0
    }
    
    response = client.post("/predict", json=invalid_application)
    assert response.status_code == 422  # Validation error
```

**Ejecutar tests:**
```bash
pytest tests/test_api.py -v
```

---

## 6. Deployment

### Opción A: Heroku

```bash
# 1. Crear Procfile
echo "web: uvicorn src.api.main:app --host 0.0.0.0 --port \$PORT" > Procfile

# 2. Deploy
heroku create credit-scoring-api
git push heroku main

# 3. Escalar
heroku ps:scale web=1
```

### Opción B: AWS Lambda (Serverless)

```python
# main.py adaptado para Lambda
from mangum import Mangum
from src.api.main import app

handler = Mangum(app)
```

---

## 🚨 Sin Modelos Entrenados Aún

Si aún no has entrenado modelos, la API no funcionará. Opciones:

### Opción 1: Modo Mock (Para testing)

Modifica `src/api/main.py`:

```python
# Al inicio del archivo, añade:
MOCK_MODE = True  # Cambiar a False cuando tengas modelos

@app.on_event("startup")
async def load_model():
    global model, preprocessor, explainer
    
    if MOCK_MODE:
        print("⚠️ Modo MOCK activado - usando predicciones dummy")
        model = None
        preprocessor = {'feature_names': []}
        explainer = None
        return
    
    # ... resto del código original
```

Y en la función `predict_credit_risk`:

```python
if MOCK_MODE:
    # Predicción dummy para testing
    probability = 0.15 + (hash(str(application)) % 100) / 500
    # ... resto del mock
```

### Opción 2: Entrenar Modelo Primero

```bash
# 1. Completa los notebooks en orden:
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/02_model_training.ipynb

# 2. Guarda los modelos
# En el notebook, al final:
lgbm_model.save_model('../models/lightgbm_credit_model.pkl')

# 3. Ahora sí, inicia la API
uvicorn src.api.main:app --reload
```

---

## 📚 Resumen de Comandos

```bash
# Iniciar API
uvicorn src.api.main:app --reload --port 8000

# Ver documentación
open http://localhost:8000/docs

# Test simple
curl http://localhost:8000/health

# Test con Python
python test_api.py

# Tests unitarios
pytest tests/test_api.py

# Dashboard
streamlit run dashboard.py
```

---

## 🎯 Próximos Pasos

1. ✅ Inicia la API en modo desarrollo
2. ✅ Prueba en Swagger UI
3. ✅ Crea script de testing en Python
4. ✅ Opcional: Dashboard con Streamlit
5. ✅ Deploy a Heroku/AWS

---

¡La API está lista para usar! 🚀
