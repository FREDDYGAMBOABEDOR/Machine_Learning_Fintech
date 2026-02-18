"""
Script de Ejemplo para Testear la API de Credit Scoring

Este script demuestra cómo usar la API programáticamente.

Uso:
    python test_api_example.py

Requisitos:
    pip install requests

Autor: [Tu Nombre]
"""

import requests
import json
from datetime import datetime


# Configuración
API_URL = "http://localhost:8000"


def print_separator(title=""):
    """Imprime separador visual."""
    print("\n" + "="*70)
    if title:
        print(f"  {title}")
        print("="*70)
    else:
        print("="*70)


def test_health_check():
    """Test 1: Health Check"""
    print_separator("TEST 1: Health Check")
    
    try:
        response = requests.get(f"{API_URL}/health")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ API está funcionando correctamente")
            print(f"   Status: {data['status']}")
            print(f"   Modelo cargado: {data.get('model_loaded', False)}")
            print(f"   Preprocessor cargado: {data.get('preprocessor_loaded', False)}")
            print(f"   Explainer cargado: {data.get('explainer_loaded', False)}")
            return True
        else:
            print(f"❌ Error: Status code {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ No se puede conectar a la API")
        print("   ¿La API está corriendo en http://localhost:8000?")
        print("   Iniciar con: uvicorn src.api.main:app --reload")
        return False


def test_root_endpoint():
    """Test 2: Root Endpoint"""
    print_separator("TEST 2: Root Endpoint (Información de la API)")
    
    response = requests.get(f"{API_URL}/")
    
    if response.status_code == 200:
        data = response.json()
        print("✅ Información de la API:")
        print(f"   Nombre: {data['name']}")
        print(f"   Versión: {data['version']}")
        print(f"   Compliance: {', '.join(data['compliance'])}")
        print(f"\n   Features:")
        for feature in data['features']:
            print(f"     • {feature}")
        return True
    else:
        print(f"❌ Error: {response.status_code}")
        return False


def test_prediction_good_client():
    """Test 3: Predicción para Cliente de BAJO Riesgo"""
    print_separator("TEST 3: Predicción - Cliente de BAJO Riesgo")
    
    # Cliente con buen perfil crediticio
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
    
    print("\n📋 Datos del solicitante:")
    print(f"   Préstamo solicitado: ${good_client['loan_amnt']:,.0f}")
    print(f"   Ingreso anual: ${good_client['annual_inc']:,.0f}")
    print(f"   FICO Score: {good_client['fico_score']:.0f}")
    print(f"   DTI: {good_client['dti']:.1f}%")
    print(f"   Grade: {good_client['grade']}")
    
    response = requests.post(f"{API_URL}/predict", json=good_client)
    
    if response.status_code == 200:
        result = response.json()
        
        print("\n📊 RESULTADO:")
        
        if result['approved']:
            print("   ✅ PRÉSTAMO APROBADO")
        else:
            print("   ❌ PRÉSTAMO RECHAZADO")
        
        print(f"\n   Application ID: {result['application_id']}")
        print(f"   Probabilidad de default: {result['default_probability']:.1%}")
        print(f"   Categoría de riesgo: {result['risk_category']}")
        print(f"   Confianza del modelo: {result['confidence']:.1%}")
        
        print(f"\n   🔍 Top 5 Factores (SHAP):")
        for i, factor in enumerate(result['top_factors'], 1):
            impact_symbol = "↑" if factor['impact'] == "increases_risk" else "↓"
            impact_text = "aumenta riesgo" if factor['impact'] == "increases_risk" else "reduce riesgo"
            print(f"      {i}. {factor['feature']}: {factor['value']:.2f} {impact_symbol} {impact_text}")
        
        return True
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)
        return False


def test_prediction_bad_client():
    """Test 4: Predicción para Cliente de ALTO Riesgo"""
    print_separator("TEST 4: Predicción - Cliente de ALTO Riesgo")
    
    # Cliente con perfil crediticio riesgoso
    bad_client = {
        "loan_amnt": 25000.0,
        "annual_inc": 35000.0,
        "dti": 38.0,
        "fico_score": 620.0,
        "int_rate": 19.5,
        "grade": "F",
        "emp_length_years": 1.0,
        "revol_util": 88.0,
        "installment": 750.0
    }
    
    print("\n📋 Datos del solicitante:")
    print(f"   Préstamo solicitado: ${bad_client['loan_amnt']:,.0f}")
    print(f"   Ingreso anual: ${bad_client['annual_inc']:,.0f}")
    print(f"   FICO Score: {bad_client['fico_score']:.0f}")
    print(f"   DTI: {bad_client['dti']:.1f}%")
    print(f"   Grade: {bad_client['grade']}")
    print(f"   Utilización revolving: {bad_client['revol_util']:.0f}%")
    
    response = requests.post(f"{API_URL}/predict", json=bad_client)
    
    if response.status_code == 200:
        result = response.json()
        
        print("\n📊 RESULTADO:")
        
        if result['approved']:
            print("   ✅ PRÉSTAMO APROBADO")
        else:
            print("   ❌ PRÉSTAMO RECHAZADO")
        
        print(f"\n   Application ID: {result['application_id']}")
        print(f"   Probabilidad de default: {result['default_probability']:.1%}")
        print(f"   Categoría de riesgo: {result['risk_category']}")
        print(f"   Confianza del modelo: {result['confidence']:.1%}")
        
        print(f"\n   🔍 Top 5 Factores (SHAP):")
        for i, factor in enumerate(result['top_factors'], 1):
            impact_symbol = "↑" if factor['impact'] == "increases_risk" else "↓"
            impact_text = "aumenta riesgo" if factor['impact'] == "increases_risk" else "reduce riesgo"
            print(f"      {i}. {factor['feature']}: {factor['value']:.2f} {impact_symbol} {impact_text}")
        
        # Adverse Action Notice (si fue rechazado)
        if result['adverse_action_reasons']:
            print(f"\n   ⚠️ Razones de Rechazo (Adverse Action Notice):")
            for i, reason in enumerate(result['adverse_action_reasons'], 1):
                print(f"      {i}. {reason}")
        
        return True
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)
        return False


def test_batch_predictions():
    """Test 5: Múltiples Predicciones (Batch)"""
    print_separator("TEST 5: Batch Processing (Múltiples Solicitudes)")
    
    applications = [
        {
            "name": "Cliente A - Excelente",
            "data": {
                "loan_amnt": 8000.0,
                "annual_inc": 90000.0,
                "dti": 8.0,
                "fico_score": 780.0,
                "int_rate": 7.5,
                "grade": "A",
                "emp_length_years": 10.0,
                "revol_util": 15.0,
                "installment": 250.0
            }
        },
        {
            "name": "Cliente B - Bueno",
            "data": {
                "loan_amnt": 12000.0,
                "annual_inc": 65000.0,
                "dti": 15.0,
                "fico_score": 720.0,
                "int_rate": 10.5,
                "grade": "C",
                "emp_length_years": 5.0,
                "revol_util": 35.0,
                "installment": 380.0
            }
        },
        {
            "name": "Cliente C - Regular",
            "data": {
                "loan_amnt": 18000.0,
                "annual_inc": 50000.0,
                "dti": 25.0,
                "fico_score": 670.0,
                "int_rate": 14.5,
                "grade": "D",
                "emp_length_years": 3.0,
                "revol_util": 60.0,
                "installment": 550.0
            }
        },
        {
            "name": "Cliente D - Riesgoso",
            "data": {
                "loan_amnt": 22000.0,
                "annual_inc": 40000.0,
                "dti": 35.0,
                "fico_score": 610.0,
                "int_rate": 18.0,
                "grade": "F",
                "emp_length_years": 1.5,
                "revol_util": 85.0,
                "installment": 680.0
            }
        }
    ]
    
    results = []
    
    print(f"\n📊 Procesando {len(applications)} solicitudes...\n")
    
    for app in applications:
        response = requests.post(f"{API_URL}/predict", json=app['data'])
        
        if response.status_code == 200:
            result = response.json()
            results.append({
                'name': app['name'],
                'approved': result['approved'],
                'probability': result['default_probability'],
                'risk_category': result['risk_category']
            })
            
            status = "✅ APROBADO" if result['approved'] else "❌ RECHAZADO"
            print(f"   {app['name']:25s} → {status:15s} (P={result['default_probability']:.1%}, Risk={result['risk_category']})")
    
    print(f"\n📈 RESUMEN:")
    approved = sum(1 for r in results if r['approved'])
    rejected = len(results) - approved
    print(f"   Total procesadas: {len(results)}")
    print(f"   Aprobadas: {approved} ({approved/len(results)*100:.0f}%)")
    print(f"   Rechazadas: {rejected} ({rejected/len(results)*100:.0f}%)")
    
    return True


def main():
    """Ejecuta todos los tests."""
    print("\n")
    print("🏦 CREDIT SCORING API - SUITE DE TESTS")
    print(f"⏰ Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("🌐 API URL: http://localhost:8000")
    
    # Ejecutar tests en orden
    tests = [
        test_health_check,
        test_root_endpoint,
        test_prediction_good_client,
        test_prediction_bad_client,
        test_batch_predictions
    ]
    
    results = []
    
    for test_func in tests:
        try:
            success = test_func()
            results.append((test_func.__name__, success))
        except Exception as e:
            print(f"\n❌ Error en {test_func.__name__}: {e}")
            results.append((test_func.__name__, False))
    
    # Resumen final
    print_separator("RESUMEN DE TESTS")
    
    total = len(results)
    passed = sum(1 for _, success in results if success)
    failed = total - passed
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {test_name:40s} {status}")
    
    print(f"\n   Total: {total} | Passed: {passed} | Failed: {failed}")
    
    if failed == 0:
        print("\n   🎉 ¡Todos los tests pasaron exitosamente!")
    else:
        print(f"\n   ⚠️ {failed} test(s) fallaron")
    
    print_separator()


if __name__ == "__main__":
    main()
