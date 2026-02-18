"""
Módulo de Preprocesamiento de Datos para Detección de Fraude

Este módulo contiene funciones para:
- Carga de datos
- Limpieza
- Feature engineering
- Split de datos
- Normalización

Autor: [Tu Nombre]
Fecha: [Fecha]
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Tuple, Optional


class FraudDataPreprocessor:
    """
    Clase para preprocesar datos de detección de fraude.
    
    Attributes:
        scaler: StandardScaler para normalización
        feature_names: Lista de nombres de features
    """
    
    def __init__(self):
        self.scaler = None
        self.feature_names = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Carga el dataset de transacciones.
        
        Args:
            filepath: Ruta al archivo CSV
            
        Returns:
            DataFrame con los datos cargados
        """
        data_path = Path(filepath)
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset no encontrado: {filepath}")
            
        df = pd.read_csv(data_path)
        print(f"✅ Dataset cargado: {df.shape[0]:,} filas, {df.shape[1]} columnas")
        
        return df
    
    def check_data_quality(self, df: pd.DataFrame) -> dict:
        """
        Verifica la calidad de los datos.
        
        Args:
            df: DataFrame a verificar
            
        Returns:
            Diccionario con métricas de calidad
        """
        quality_metrics = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'null_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum(),
            'fraud_count': df['Class'].sum(),
            'fraud_percentage': (df['Class'].sum() / len(df)) * 100,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
        
        print("\n" + "="*60)
        print("📊 CALIDAD DE DATOS")
        print("="*60)
        for key, value in quality_metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.2f}")
            else:
                print(f"{key}: {value:,}")
        print("="*60 + "\n")
        
        return quality_metrics
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea features basadas en tiempo.
        
        Args:
            df: DataFrame con columna 'Time'
            
        Returns:
            DataFrame con nuevas features temporales
        """
        df = df.copy()
        
        # Convertir Time a horas y días
        df['Hour'] = (df['Time'] / 3600) % 24
        df['Day'] = (df['Time'] / 86400).astype(int)
        
        # Período del día
        def get_time_period(hour):
            if 0 <= hour < 6:
                return 'night'
            elif 6 <= hour < 12:
                return 'morning'
            elif 12 <= hour < 18:
                return 'afternoon'
            else:
                return 'evening'
        
        df['Time_period'] = df['Hour'].apply(get_time_period)
        
        # Features cíclicas (para capturar naturaleza circular del tiempo)
        df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
        df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
        
        print("✅ Features temporales creadas: Hour, Day, Time_period, Hour_sin, Hour_cos")
        
        return df
    
    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea features basadas en Amount.
        
        Args:
            df: DataFrame con columna 'Amount'
            
        Returns:
            DataFrame con nuevas features de Amount
        """
        df = df.copy()
        
        # Log transformation
        df['Amount_log'] = np.log1p(df['Amount'])
        
        # Binning de Amount
        bins = [0, 10, 50, 100, 500, np.inf]
        labels = ['very_low', 'low', 'medium', 'high', 'very_high']
        df['Amount_bin'] = pd.cut(df['Amount'], bins=bins, labels=labels)
        
        # Estadísticas por bins (one-hot encoding)
        df = pd.concat([df, pd.get_dummies(df['Amount_bin'], prefix='Amount_cat')], axis=1)
        
        print("✅ Features de Amount creadas: Amount_log, Amount_bin, Amount_cat_*")
        
        return df
    
    def create_v_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea features agregadas de V1-V28.
        
        Args:
            df: DataFrame con columnas V1-V28
            
        Returns:
            DataFrame con nuevas features agregadas
        """
        df = df.copy()
        
        v_features = [f'V{i}' for i in range(1, 29)]
        
        # Magnitud euclidiana
        df['V_magnitude'] = np.sqrt((df[v_features]**2).sum(axis=1))
        
        # Estadísticas
        df['V_mean'] = df[v_features].mean(axis=1)
        df['V_std'] = df[v_features].std(axis=1)
        df['V_min'] = df[v_features].min(axis=1)
        df['V_max'] = df[v_features].max(axis=1)
        df['V_range'] = df['V_max'] - df['V_min']
        
        # Conteo de valores extremos
        df['V_negative_count'] = (df[v_features] < 0).sum(axis=1)
        df['V_positive_count'] = (df[v_features] > 0).sum(axis=1)
        
        print("✅ Features agregadas de V1-V28 creadas: V_magnitude, V_mean, V_std, etc.")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Pipeline completo de feature engineering.
        
        Args:
            df: DataFrame original
            
        Returns:
            DataFrame con todas las features engineered
        """
        print("\n" + "="*60)
        print("🔧 FEATURE ENGINEERING")
        print("="*60)
        
        df = self.create_time_features(df)
        df = self.create_amount_features(df)
        df = self.create_v_features(df)
        
        print(f"\n✅ Feature engineering completado")
        print(f"Features totales: {df.shape[1]}")
        print("="*60 + "\n")
        
        return df
    
    def prepare_features(self, df: pd.DataFrame, 
                        drop_original_time: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara features para modelado.
        
        Args:
            df: DataFrame con todas las features
            drop_original_time: Si eliminar la columna Time original
            
        Returns:
            Tupla (X, y) con features y target
        """
        df = df.copy()
        
        # Separar target
        y = df['Class']
        
        # Columnas a eliminar
        cols_to_drop = ['Class', 'Amount_bin', 'Time_period']
        if drop_original_time:
            cols_to_drop.append('Time')
        
        X = df.drop(cols_to_drop, axis=1)
        
        # Guardar nombres de features
        self.feature_names = X.columns.tolist()
        
        print(f"✅ Features preparadas: {X.shape[1]} columnas")
        print(f"   Target: {y.sum()} fraudes de {len(y)} transacciones")
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = 0.2,
                   val_size: float = 0.25,
                   random_state: int = 42) -> Tuple:
        """
        Divide datos en train/val/test con estratificación.
        
        Args:
            X: Features
            y: Target
            test_size: Proporción para test
            val_size: Proporción de train para validation
            random_state: Semilla para reproducibilidad
            
        Returns:
            Tupla (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Split train+val / test (estratificado)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Split train / val (estratificado)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
        )
        
        print("\n" + "="*60)
        print("📊 SPLIT DE DATOS (Estratificado)")
        print("="*60)
        print(f"Train: {X_train.shape[0]:,} samples ({y_train.sum()} fraudes)")
        print(f"Val:   {X_val.shape[0]:,} samples ({y_val.sum()} fraudes)")
        print(f"Test:  {X_test.shape[0]:,} samples ({y_test.sum()} fraudes)")
        print(f"\nProporción de fraudes:")
        print(f"  Train: {(y_train.sum()/len(y_train))*100:.3f}%")
        print(f"  Val:   {(y_val.sum()/len(y_val))*100:.3f}%")
        print(f"  Test:  {(y_test.sum()/len(y_test))*100:.3f}%")
        print("="*60 + "\n")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train: pd.DataFrame, 
                      X_val: pd.DataFrame, 
                      X_test: pd.DataFrame) -> Tuple:
        """
        Normaliza features usando StandardScaler.
        
        IMPORTANTE: Fit solo en train, transform en val y test.
        
        Args:
            X_train: Features de entrenamiento
            X_val: Features de validación
            X_test: Features de test
            
        Returns:
            Tupla (X_train_scaled, X_val_scaled, X_test_scaled)
        """
        self.scaler = StandardScaler()
        
        # Fit solo en train
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Transform en val y test
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convertir de vuelta a DataFrame
        X_train_scaled = pd.DataFrame(X_train_scaled, 
                                      columns=X_train.columns, 
                                      index=X_train.index)
        X_val_scaled = pd.DataFrame(X_val_scaled, 
                                    columns=X_val.columns, 
                                    index=X_val.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, 
                                     columns=X_test.columns, 
                                     index=X_test.index)
        
        print("✅ Features normalizadas con StandardScaler")
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def save_preprocessor(self, filepath: str = '../models/preprocessor.pkl'):
        """
        Guarda el preprocessor (scaler y feature names).
        
        Args:
            filepath: Ruta donde guardar el preprocessor
        """
        preprocessor_data = {
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        
        Path(filepath).parent.mkdir(exist_ok=True, parents=True)
        joblib.dump(preprocessor_data, filepath)
        print(f"✅ Preprocessor guardado en: {filepath}")
    
    def load_preprocessor(self, filepath: str = '../models/preprocessor.pkl'):
        """
        Carga un preprocessor guardado.
        
        Args:
            filepath: Ruta del preprocessor guardado
        """
        preprocessor_data = joblib.load(filepath)
        self.scaler = preprocessor_data['scaler']
        self.feature_names = preprocessor_data['feature_names']
        print(f"✅ Preprocessor cargado desde: {filepath}")


# Ejemplo de uso
if __name__ == "__main__":
    # Crear preprocessor
    preprocessor = FraudDataPreprocessor()
    
    # Cargar datos
    df = preprocessor.load_data('../data/raw/creditcard.csv')
    
    # Verificar calidad
    quality = preprocessor.check_data_quality(df)
    
    # Feature engineering
    df_engineered = preprocessor.engineer_features(df)
    
    # Preparar features
    X, y = preprocessor.prepare_features(df_engineered)
    
    # Split
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    # Normalizar
    X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.scale_features(
        X_train, X_val, X_test
    )
    
    # Guardar preprocessor
    preprocessor.save_preprocessor()
    
    print("\n✅ Preprocesamiento completado!")
