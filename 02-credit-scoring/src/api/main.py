"""
FastAPI para Credit Scoring con Explicaciones SHAP

Esta API proporciona:
- Predicciones de credit risk
- Explicaciones SHAP para cada predicción
- Adverse action notices
- Health checks

Autor: [Franklin Gamboa]
Fecha: [17/02/2026]
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import joblib
import pandas as pd
import numpy as np
from pathlib import Path


# ================== SCHEMAS ==================

class LoanApplication(BaseModel):
    """
    Schema para solicitud de préstamo.
    """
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
        schema_extra = {
            "example": {
                "loan_amnt": 16000.0,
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
    """
    Factor individual de SHAP.
    """
    feature: str
    value: float
    shap_value: float
    impact: str  # "increases_risk" or "decreases_risk"


class PredictionResponse(BaseModel):
    """
    Respuesta de predicción con explicaciones.
    """
    application_id: str = Field(..., description="ID único de la solicitud")
    approved: bool = Field(..., description="Decisión: aprobado o rechazado")
    default_probability: float = Field(..., description="Probabilidad de default (0-1)")
    risk_category: str = Field(..., description="Categoría de riesgo: Low/Medium/High")
    confidence: float = Field(..., description="Confianza del modelo")
    
    # Explicaciones SHAP
    top_factors: List[SHAPFactor] = Field(..., description="Top 5 factores que influyen en la decisión")
    
    # Adverse action (si rechazado)
    adverse_action_reasons: Optional[List[str]] = Field(None, description="Razones específicas de rechazo")
    
    # Metadata
    model_version: str = Field(..., description="Versión del modelo")
    timestamp: str = Field(..., description="Timestamp de la predicción")


# ================== APP ==================

app = FastAPI(
    title="Credit Scoring API",
    description="API de credit scoring con explicaciones SHAP y compliance con ECOA/FCRA",
    version="1.0.0"
)

# Global variables para modelo
model = None
preprocessor = None
explainer = None
threshold = 0.15  # Threshold óptimo (ajustar según negocio)


@app.on_event("startup")
async def load_model():
    """
    Carga modelo y preprocessor al iniciar.
    """
    global model, preprocessor, explainer
    
    try:
        # Cargar modelo
        model_path = Path("models/lightgbm_credit_model.pkl")
        model_data = joblib.load(model_path)
        model = model_data['model']
        explainer = model_data.get('explainer')
        
        # Cargar preprocessor
        prep_path = Path("models/credit_preprocessor.pkl")
        preprocessor_data = joblib.load(prep_path)
        preprocessor = preprocessor_data
        
        print("✅ Modelo y preprocessor cargados exitosamente")
        
    except Exception as e:
        print(f"❌ Error cargando modelo: {e}")
        # En producción, falla aquí
        raise
        
def preprocess_application(application: LoanApplication) -> pd.DataFrame:
    """Preprocesa solicitud de préstamo."""
    
    # Convertir a DataFrame
    data = {
        'loan_amnt': application.loan_amnt,
        'funded_amnt': application.loan_amnt,
        'int_rate': f"{application.int_rate}%",
        'installment': application.installment,
        'grade': application.grade,
        'sub_grade': f"{application.grade}1",
        'emp_length': f"{int(application.emp_length_years)} years" if application.emp_length_years >= 1 else "< 1 year",
        'annual_inc': application.annual_inc,
        'dti': application.dti,
        'fico_range_low': application.fico_score - 10,
        'fico_range_high': application.fico_score + 10,
        'revol_bal': application.annual_inc * 0.1,
        'revol_util': f"{application.revol_util}%",
        'loan_status': 'Current',
        'issue_d': '2024-01-01',
        'earliest_cr_line': '2010-01-01'
    }
    
    df = pd.DataFrame([data])
    
    # Transformaciones
    df['int_rate_clean'] = df['int_rate'].str.rstrip('%').astype('float')
    df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2
    df['loan_to_income'] = df['loan_amnt'] / df['annual_inc']
    df['installment_to_income'] = (df['installment'] * 12) / df['annual_inc']
    
    grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
    df['grade_numeric'] = df['grade'].map(grade_map)
    
    expected_features = preprocessor['feature_names']
    final_df = pd.DataFrame(0, index=[0], columns=expected_features)
    
    for col in df.columns:
        if col in final_df.columns:
            final_df[col] = df[col].values[0]
    
    final_df = final_df.fillna(0)
    
    scaler = preprocessor.get('scaler')
    if scaler is not None:
        final_df = pd.DataFrame(scaler.transform(final_df), columns=final_df.columns)
    
    return final_df


def generate_shap_explanation(X: pd.DataFrame, probability: float) -> List[SHAPFactor]:
    """
    Genera explicación SHAP.
    
    Args:
        X: Features procesadas
        probability: Probabilidad predicha
        
    Returns:
        Lista de factores SHAP
    """
    if explainer is None:
        return []
    
    try:
        # Calcular SHAP values
        shap_values = explainer.shap_values(X)
        
        # Crear lista de factores
        factors = []
        for i, feature in enumerate(X.columns):
            shap_val = shap_values[0][i]
            
            factor = SHAPFactor(
                feature=feature,
                value=float(X.iloc[0][i]),
                shap_value=float(shap_val),
                impact="increases_risk" if shap_val > 0 else "decreases_risk"
            )
            factors.append(factor)
        
        # Ordenar por impacto absoluto
        factors.sort(key=lambda x: abs(x.shap_value), reverse=True)
        
        # Top 5
        return factors[:5]
        
    except Exception as e:
        print(f"Error generando SHAP: {e}")
        return []


def generate_adverse_action_notice(top_factors: List[SHAPFactor]) -> List[str]:
    """
    Genera adverse action notice (requerido por ECOA).
    
    Args:
        top_factors: Factores SHAP principales
        
    Returns:
        Lista de razones de rechazo
    """
    reasons = []
    
    # Mapeo de features a razones humanamente entendibles
    feature_to_reason = {
        'grade_numeric': 'Credit grade indicates higher risk',
        'int_rate': 'Interest rate reflects elevated risk profile',
        'dti': 'Debt-to-Income ratio exceeds acceptable threshold',
        'fico_score': 'Credit score below required minimum',
        'revol_util': 'High revolving credit utilization',
        'loan_to_income': 'Loan amount relative to income is too high',
        'emp_length_years': 'Insufficient employment history'
    }
    
    # Tomar solo factores que aumentan riesgo
    risk_factors = [f for f in top_factors if f.impact == "increases_risk"]
    
    for factor in risk_factors[:3]:  # Top 3 razones
        reason = feature_to_reason.get(
            factor.feature,
            f"{factor.feature} contributes to higher risk assessment"
        )
        reasons.append(reason)
    
    return reasons


@app.post("/predict", response_model=PredictionResponse)
async def predict_credit_risk(application: LoanApplication):
    """
    Predice riesgo crediticio con explicaciones.
    
    Args:
        application: Datos de la solicitud
        
    Returns:
        Predicción con explicaciones SHAP y adverse action si aplica
    """
    from datetime import datetime
    import uuid
    
    try:
        # Generar application ID
        application_id = str(uuid.uuid4())[:8]
        
        # Preprocesar
        X = preprocess_application(application)
        
        # Predecir probabilidad
        #  probability = float(model.predict(X)[0])
        # Después:
        probability = float(model.predict_proba(X)[0][1])  # ← Usar predict_proba
        
        # Decisión
        approved = probability < threshold
        
        # Categoría de riesgo
        if probability < 0.15:
            risk_category = "Low"
            confidence = 0.95
        elif probability < 0.30:
            risk_category = "Medium"
            confidence = 0.80
        else:
            risk_category = "High"
            confidence = 0.85
        
        # SHAP explanation
        top_factors = generate_shap_explanation(X, probability)
        
        # Adverse action notice (si rechazado)
        adverse_action_reasons = None
        if not approved:
            adverse_action_reasons = generate_adverse_action_notice(top_factors)
        
        # Response
        response = PredictionResponse(
            application_id=application_id,
            approved=approved,
            default_probability=probability,
            risk_category=risk_category,
            confidence=confidence,
            top_factors=top_factors,
            adverse_action_reasons=adverse_action_reasons,
            model_version="1.0.0",
            timestamp=datetime.utcnow().isoformat()
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "explainer_loaded": explainer is not None
    }


@app.get("/")
async def root():
    """
    Root endpoint con información de la API.
    """
    return {
        "name": "Credit Scoring API",
        "version": "1.0.0",
        "description": "API de credit scoring con explicabilidad SHAP",
        "endpoints": {
            "POST /predict": "Predecir riesgo crediticio",
            "GET /health": "Health check",
            "GET /docs": "Documentación interactiva (Swagger)"
        },
        "compliance": ["ECOA", "FCRA", "Regulation B"],
        "features": [
            "SHAP explanations",
            "Adverse action notices",
            "Real-time predictions",
            "Model versioning"
        ]
    }


# ================== EJEMPLO DE USO ==================

if __name__ == "__main__":
    import uvicorn
    
    # Iniciar servidor
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
    
    # Acceder a:
    # - API: http://localhost:8000
    # - Swagger Docs: http://localhost:8000/docs
    # - ReDoc: http://localhost:8000/redoc
