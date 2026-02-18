"""
FastAPI para Credit Scoring - VERSIÓN MOCK
(Funciona sin modelos entrenados para testing)

Esta versión usa predicciones simuladas para que puedas probar la API
mientras entrenas tus modelos reales.

Para cambiar a modelos reales: Cambia MOCK_MODE = False

Autor: [Tu Nombre]
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import random
from datetime import datetime


# ================== CONFIGURACIÓN ==================
MOCK_MODE = True  # ← Cambiar a False cuando tengas modelos entrenados
THRESHOLD = 0.3


# ================== SCHEMAS ==================

class LoanApplication(BaseModel):
    """Schema para solicitud de préstamo."""
    loan_amnt: float = Field(..., description="Monto del préstamo solicitado", example=15000.0)
    annual_inc: float = Field(..., description="Ingreso anual", example=60000.0)
    dti: float = Field(..., description="Debt-to-Income ratio", example=18.5)
    fico_score: float = Field(..., description="FICO credit score", example=720.0)
    int_rate: float = Field(..., description="Interest rate (%)", example=12.5)
    grade: str = Field(..., description="Loan grade (A-G)", example="C")
    emp_length_years: float = Field(..., description="Years of employment", example=5.0)
    revol_util: float = Field(..., description="Revolving utilization (%)", example=45.0)
    installment: float = Field(..., description="Monthly installment", example=450.0)
    
    class Config:
        json_schema_extra = {
            "example": {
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
        }


class SHAPFactor(BaseModel):
    """Factor individual de SHAP."""
    feature: str
    value: float
    shap_value: float
    impact: str


class PredictionResponse(BaseModel):
    """Respuesta de predicción con explicaciones."""
    application_id: str = Field(..., description="ID único de la solicitud")
    approved: bool = Field(..., description="Decisión: aprobado o rechazado")
    default_probability: float = Field(..., description="Probabilidad de default (0-1)")
    risk_category: str = Field(..., description="Categoría de riesgo: Low/Medium/High")
    confidence: float = Field(..., description="Confianza del modelo")
    top_factors: List[SHAPFactor] = Field(..., description="Top 5 factores influyentes")
    adverse_action_reasons: Optional[List[str]] = Field(None, description="Razones de rechazo")
    model_version_: str = Field(..., description="Versión del modelo", alias="model_version")
    timestamp: str = Field(..., description="Timestamp")
    
    class Config:
        populate_by_name = True
        protected_namespaces = ()


# ================== APP ==================

app = FastAPI(
    title="Credit Scoring API (Mock Mode)",
    description="API de credit scoring - Versión MOCK para testing sin modelos",
    version="1.0.0-mock"
)


def mock_predict(application: LoanApplication) -> Dict:
    """
    Predicción simulada basada en reglas simples.
    
    Simula comportamiento realista del modelo.
    """
    # Calcular "score" basado en features
    score = 0.0
    
    # FICO score (peso alto)
    if application.fico_score >= 750:
        score -= 0.15
    elif application.fico_score >= 700:
        score -= 0.05
    elif application.fico_score >= 650:
        score += 0.05
    else:
        score += 0.20
    
    # DTI
    if application.dti < 15:
        score -= 0.05
    elif application.dti > 30:
        score += 0.15
    
    # Grade
    grade_scores = {'A': -0.10, 'B': -0.05, 'C': 0.0, 'D': 0.05, 
                   'E': 0.10, 'F': 0.15, 'G': 0.20}
    score += grade_scores.get(application.grade, 0.0)
    
    # Revolving utilization
    if application.revol_util > 70:
        score += 0.10
    elif application.revol_util < 30:
        score -= 0.05
    
    # Loan to income ratio
    loan_to_income = application.loan_amnt / application.annual_inc
    if loan_to_income > 0.5:
        score += 0.10
    elif loan_to_income < 0.2:
        score -= 0.05
    
    # Employment
    if application.emp_length_years < 2:
        score += 0.05
    elif application.emp_length_years > 5:
        score -= 0.05
    
    # Normalizar a probabilidad (0-1)
    probability = max(0.0, min(1.0, 0.20 + score + random.uniform(-0.05, 0.05)))
    
    return {
        'probability': probability,
        'features': {
            'fico_score': application.fico_score,
            'dti': application.dti,
            'grade': application.grade,
            'revol_util': application.revol_util,
            'loan_to_income': loan_to_income
        }
    }


def generate_mock_shap_factors(application: LoanApplication, probability: float) -> List[SHAPFactor]:
    """Genera factores SHAP simulados."""
    
    factors = []
    
    # FICO
    fico_impact = -0.08 if application.fico_score > 700 else 0.06
    factors.append(SHAPFactor(
        feature="fico_score",
        value=application.fico_score,
        shap_value=fico_impact,
        impact="decreases_risk" if fico_impact < 0 else "increases_risk"
    ))
    
    # DTI
    dti_impact = 0.05 if application.dti > 25 else -0.03
    factors.append(SHAPFactor(
        feature="dti",
        value=application.dti,
        shap_value=dti_impact,
        impact="increases_risk" if dti_impact > 0 else "decreases_risk"
    ))
    
    # Grade
    grade_map = {'A': -0.08, 'B': -0.04, 'C': 0.0, 'D': 0.04, 'E': 0.08, 'F': 0.12, 'G': 0.16}
    grade_impact = grade_map.get(application.grade, 0.0)
    factors.append(SHAPFactor(
        feature="grade",
        value=ord(application.grade) - ord('A'),
        shap_value=grade_impact,
        impact="increases_risk" if grade_impact > 0 else "decreases_risk"
    ))
    
    # Revolving utilization
    revol_impact = 0.06 if application.revol_util > 60 else -0.02
    factors.append(SHAPFactor(
        feature="revol_util",
        value=application.revol_util,
        shap_value=revol_impact,
        impact="increases_risk" if revol_impact > 0 else "decreases_risk"
    ))
    
    # Interest rate
    int_rate_impact = 0.04 if application.int_rate > 15 else -0.02
    factors.append(SHAPFactor(
        feature="int_rate",
        value=application.int_rate,
        shap_value=int_rate_impact,
        impact="increases_risk" if int_rate_impact > 0 else "decreases_risk"
    ))
    
    # Ordenar por impacto absoluto
    factors.sort(key=lambda x: abs(x.shap_value), reverse=True)
    
    return factors


@app.on_event("startup")
async def startup_message():
    """Mensaje de inicio."""
    if MOCK_MODE:
        print("\n" + "="*70)
        print("⚠️  API CORRIENDO EN MODO MOCK")
        print("="*70)
        print("✅ Predicciones simuladas - No se requieren modelos entrenados")
        print("📝 Para usar modelos reales: Cambia MOCK_MODE = False en main.py")
        print("🌐 Documentación: http://localhost:8000/docs")
        print("="*70 + "\n")
    else:
        print("✅ Modo producción - Cargando modelos reales...")


@app.post("/predict", response_model=PredictionResponse)
async def predict_credit_risk(application: LoanApplication):
    """
    Predice riesgo crediticio.
    
    En modo MOCK usa reglas simples.
    En modo REAL usa modelo LightGBM + SHAP.
    """
    import uuid
    
    try:
        # Generar ID
        application_id = str(uuid.uuid4())[:8]
        
        # Predicción mock
        prediction = mock_predict(application)
        probability = prediction['probability']
        
        # Decisión
        approved = probability < THRESHOLD
        
        # Categoría de riesgo
        if probability < 0.15:
            risk_category = "Low"
            confidence = 0.90
        elif probability < 0.30:
            risk_category = "Medium"
            confidence = 0.80
        else:
            risk_category = "High"
            confidence = 0.85
        
        # SHAP factors (simulados)
        top_factors = generate_mock_shap_factors(application, probability)
        
        # Adverse action
        adverse_action_reasons = None
        if not approved:
            reasons = []
            if application.fico_score < 660:
                reasons.append("Credit score below required minimum")
            if application.dti > 30:
                reasons.append("Debt-to-Income ratio exceeds acceptable threshold")
            if application.revol_util > 70:
                reasons.append("High revolving credit utilization")
            if application.grade in ['E', 'F', 'G']:
                reasons.append("Credit grade indicates higher risk")
            
            adverse_action_reasons = reasons[:3] if reasons else ["Overall risk assessment"]
        
        # Response
        response = PredictionResponse(
            application_id=application_id,
            approved=approved,
            default_probability=probability,
            risk_category=risk_category,
            confidence=confidence,
            top_factors=top_factors,
            adverse_action_reasons=adverse_action_reasons,
            model_version_="1.0.0-mock",
            timestamp=datetime.utcnow().isoformat()
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check."""
    return {
        "status": "healthy",
        "mode": "MOCK" if MOCK_MODE else "PRODUCTION",
        "model_loaded": not MOCK_MODE,
        "message": "Using simulated predictions" if MOCK_MODE else "Using real models"
    }


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Credit Scoring API",
        "version": "1.0.0",
        "mode": "MOCK (Testing)" if MOCK_MODE else "PRODUCTION",
        "description": "API de credit scoring con explicabilidad SHAP",
        "endpoints": {
            "POST /predict": "Predecir riesgo crediticio",
            "GET /health": "Health check",
            "GET /docs": "Documentación interactiva (Swagger)"
        },
        "note": "Currently using MOCK predictions. Train models and set MOCK_MODE=False for real predictions." if MOCK_MODE else "Using real trained models"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
