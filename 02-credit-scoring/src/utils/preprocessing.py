"""
Módulo de Preprocesamiento para Credit Scoring

Este módulo contiene funciones para:
- Feature engineering financiero (DTI, ratios)
- Manejo de missing data
- Encoding de variables categóricas
- Preparación de datos para modelado

Autor: [Tu Nombre]
Fecha: [Fecha]
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Tuple, Dict


class CreditScoringPreprocessor:
    """
    Preprocesador especializado para credit scoring.
    """
    
    def __init__(self):
        self.scaler = None
        self.feature_names = None
        self.categorical_mappings = {}
        
    def categorize_loan_status(self, status: str) -> float:
        """
        Categoriza loan_status en Good (0) o Bad (1).
        
        Args:
            status: loan_status value
            
        Returns:
            0 (Good), 1 (Bad), or np.nan (Exclude)
        """
        good_statuses = ['Fully Paid', 'Current']
        bad_statuses = ['Charged Off', 'Default', 
                       'Late (31-120 days)', 'Late (16-30 days)']
        
        if status in good_statuses:
            return 0
        elif status in bad_statuses:
            return 1
        else:
            return np.nan
    
    def create_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea target variable y elimina préstamos sin target.
        
        Args:
            df: DataFrame con loan_status
            
        Returns:
            DataFrame con target definido
        """
        df = df.copy()
        df['target'] = df['loan_status'].apply(self.categorize_loan_status)
        
        initial_size = len(df)
        df = df.dropna(subset=['target'])
        
        print(f"✅ Target creado:")
        print(f"   Inicial: {initial_size:,} préstamos")
        print(f"   Con target: {len(df):,} préstamos")
        print(f"   Default rate: {df['target'].mean():.2%}")
        
        return df
    
    def clean_financial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Limpia features financieras.
        
        Args:
            df: DataFrame
            
        Returns:
            DataFrame con features limpias
        """
        df = df.copy()
        
        # Interest rate: remover '%'
        if df['int_rate'].dtype == 'object':
            df['int_rate_clean'] = df['int_rate'].str.rstrip('%').astype('float')
        else:
            df['int_rate_clean'] = df['int_rate']
        
        # Revolving utilization
        if 'revol_util' in df.columns:
            if df['revol_util'].dtype == 'object':
                df['revol_util_clean'] = df['revol_util'].str.rstrip('%').astype('float')
            else:
                df['revol_util_clean'] = df['revol_util']
        
        # Employment length
        def clean_emp_length(emp):
            if pd.isna(emp):
                return np.nan
            elif emp == '10+ years':
                return 10
            elif emp == '< 1 year':
                return 0.5
            else:
                try:
                    return float(emp.split()[0])
                except:
                    return np.nan
        
        if 'emp_length' in df.columns:
            df['emp_length_years'] = df['emp_length'].apply(clean_emp_length)
        
        # FICO score (promedio de rango)
        df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2
        
        print("✅ Features financieras limpiadas")
        
        return df
    
    def create_financial_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea ratios financieros predictivos.
        
        Args:
            df: DataFrame
            
        Returns:
            DataFrame con nuevos ratios
        """
        df = df.copy()
        
        # Loan-to-Income
        df['loan_to_income'] = df['funded_amnt'] / df['annual_inc'].replace(0, np.nan)
        
        # Installment-to-Income (annual)
        df['installment_to_income'] = (df['installment'] * 12) / df['annual_inc'].replace(0, np.nan)
        
        # Debt Service Coverage (cuánto le queda después de pagar deudas)
        # DSC = (1 - DTI/100) - installment_to_income
        df['debt_service_coverage'] = (1 - df['dti']/100) - df['installment_to_income']
        
        # Revolving balance to annual income
        if 'revol_bal' in df.columns:
            df['revol_bal_to_income'] = df['revol_bal'] / df['annual_inc'].replace(0, np.nan)
        
        # Total accounts utilization
        if 'total_acc' in df.columns and 'open_acc' in df.columns:
            df['acc_utilization'] = df['open_acc'] / df['total_acc'].replace(0, np.nan)
        
        print(f"✅ Ratios financieros creados: {5} nuevas features")
        
        return df
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea features temporales.
        
        Args:
            df: DataFrame
            
        Returns:
            DataFrame con features temporales
        """
        df = df.copy()
        
        # Convertir fechas
        df['issue_d'] = pd.to_datetime(df['issue_d'], errors='coerce')
        df['earliest_cr_line'] = pd.to_datetime(df['earliest_cr_line'], errors='coerce')
        
        # Antigüedad del historial crediticio
        df['credit_history_days'] = (df['issue_d'] - df['earliest_cr_line']).dt.days
        df['credit_history_years'] = df['credit_history_days'] / 365.25
        
        # Features de fecha de emisión
        df['issue_year'] = df['issue_d'].dt.year
        df['issue_month'] = df['issue_d'].dt.month
        df['issue_quarter'] = df['issue_d'].dt.quarter
        
        print("✅ Features temporales creadas")
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode variables categóricas.
        
        Args:
            df: DataFrame
            
        Returns:
            DataFrame con categóricas encoded
        """
        df = df.copy()
        
        # Grade: A=1, B=2, ..., G=7
        grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
        df['grade_numeric'] = df['grade'].map(grade_map)
        
        # Sub-grade: A1=1, A2=2, ..., G5=35
        def subgrade_to_numeric(subgrade):
            if pd.isna(subgrade):
                return np.nan
            letter = subgrade[0]
            number = int(subgrade[1])
            base = (ord(letter) - ord('A')) * 5
            return base + number
        
        df['subgrade_numeric'] = df['sub_grade'].apply(subgrade_to_numeric)
        
        # Home ownership: ONE-HOT
        if 'home_ownership' in df.columns:
            df = pd.get_dummies(df, columns=['home_ownership'], 
                              prefix='home', drop_first=True)
        
        # Purpose: ONE-HOT
        if 'purpose' in df.columns:
            df = pd.get_dummies(df, columns=['purpose'], 
                              prefix='purpose', drop_first=True)
        
        # Verification status: ONE-HOT
        if 'verification_status' in df.columns:
            df = pd.get_dummies(df, columns=['verification_status'], 
                              prefix='verified', drop_first=True)
        
        # Term: convertir a numérico (36 months -> 36)
        if 'term' in df.columns:
            df['term_months'] = df['term'].str.extract('(\d+)').astype(float)
        
        print("✅ Variables categóricas encoded")
        
        return df
    
    def handle_missing_data(self, df: pd.DataFrame, 
                           missing_threshold: float = 0.5) -> pd.DataFrame:
        """
        Maneja missing data.
        
        Strategy:
        - Elimina columnas con >50% missing
        - Imputa según tipo de variable
        
        Args:
            df: DataFrame
            missing_threshold: Umbral para eliminar columnas
            
        Returns:
            DataFrame con missing data manejado
        """
        df = df.copy()
        
        # Identificar columnas con alto missing
        missing_pct = df.isnull().sum() / len(df)
        high_missing_cols = missing_pct[missing_pct > missing_threshold].index.tolist()
        
        print(f"\n🗑️ Eliminando {len(high_missing_cols)} columnas con >{missing_threshold*100}% missing")
        
        df = df.drop(columns=high_missing_cols)
        
        # Imputación de features importantes
        # Annual income: mediana por emp_length
        if 'annual_inc' in df.columns and 'emp_length_years' in df.columns:
            df['annual_inc'] = df.groupby('emp_length_years')['annual_inc'].transform(
                lambda x: x.fillna(x.median())
            )
            # Si aún hay nulls, usar mediana global
            df['annual_inc'].fillna(df['annual_inc'].median(), inplace=True)
        
        # Employment length: 0 (desempleado o sin info)
        if 'emp_length_years' in df.columns:
            df['emp_length_years'].fillna(0, inplace=True)
            df['emp_length_missing'] = df['emp_length'].isnull().astype(int)
        
        # Revolving balance: 0
        if 'revol_bal' in df.columns:
            df['revol_bal'].fillna(0, inplace=True)
        
        # DTI: mediana
        if 'dti' in df.columns:
            df['dti'].fillna(df['dti'].median(), inplace=True)
        
        print("✅ Missing data manejado")
        
        return df
    
    def select_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Selecciona features relevantes y elimina irrelevantes.
        
        Args:
            df: DataFrame
            
        Returns:
            DataFrame con features seleccionadas
        """
        df = df.copy()
        
        # Columnas a eliminar (irrelevantes o leakage)
        cols_to_drop = [
            # IDs
            'id', 'member_id', 'url',
            # Text
            'desc', 'title', 'emp_title',
            # Geographic (proxies de protected attributes)
            'zip_code', 'addr_state',
            # Fechas originales (ya creamos features)
            'issue_d', 'earliest_cr_line',
            # Original loan_status (es el target)
            'loan_status',
            # Features ya procesadas
            'int_rate', 'revol_util', 'emp_length', 'term',
            'grade', 'sub_grade',  # Usamos versiones numéricas
            # Leakage (conocidos solo después)
            'funded_amnt', 'funded_amnt_inv',  # Usar loan_amnt
            'total_pymnt', 'total_pymnt_inv', 'total_rec_prncp',
            'total_rec_int', 'total_rec_late_fee', 'recoveries',
            'collection_recovery_fee', 'last_pymnt_d', 'last_pymnt_amnt',
            'next_pymnt_d', 'last_credit_pull_d',
            'out_prncp', 'out_prncp_inv',
        ]
        
        # Eliminar solo las que existen
        cols_to_drop = [col for col in cols_to_drop if col in df.columns]
        df = df.drop(columns=cols_to_drop)
        
        print(f"✅ Features seleccionadas: {df.shape[1]} columnas restantes")
        
        return df
    
    def prepare_for_modeling(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separa features y target y asegura que todas las columnas sean numéricas.
        
        Args:
            df: DataFrame procesado
            
        Returns:
            Tupla (X, y)
        """
        y = df['target']
        X = df.drop(columns=['target']).copy()
        
        # Convertir todas las columnas a numéricas, strings inválidos se vuelven NaN
        X = X.apply(pd.to_numeric, errors='coerce')
        
        # Imputar NaN con la media de la columna
        X = X.fillna(X.mean())
        
        # Guardar nombres de features
        self.feature_names = X.columns.tolist()
        
        print(f"✅ Datos preparados para modelado:")
        print(f"   Features: {X.shape[1]}")
        print(f"   Samples: {X.shape[0]:,}")
        print(f"   Default rate: {y.mean():.2%}")
        
        return X, y

    
    def split_data(self, X: pd.DataFrame, y: pd.Series,
                  test_size: float = 0.2,
                  val_size: float = 0.25,
                  random_state: int = 42) -> Tuple:
        """
        Split con estratificación.
        
        Args:
            X: Features
            y: Target
            test_size: Proporción para test
            val_size: Proporción de train para validation
            random_state: Seed
            
        Returns:
            Tupla (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Split train+val / test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Split train / val
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, 
            random_state=random_state, stratify=y_temp
        )
        
        print("\n📊 Split completado (estratificado):")
        print(f"   Train: {X_train.shape[0]:,} ({y_train.sum():,} defaults)")
        print(f"   Val:   {X_val.shape[0]:,} ({y_val.sum():,} defaults)")
        print(f"   Test:  {X_test.shape[0]:,} ({y_test.sum():,} defaults)")
        print(f"\n   Default rates:")
        print(f"   Train: {y_train.mean():.2%}")
        print(f"   Val:   {y_val.mean():.2%}")
        print(f"   Test:  {y_test.mean():.2%}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train, X_val, X_test) -> Tuple:
        """
        Normaliza features numéricas.
        
        Args:
            X_train, X_val, X_test: DataFrames
            
        Returns:
            Tupla (X_train_scaled, X_val_scaled, X_test_scaled)
        """
        self.scaler = StandardScaler()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convertir a DataFrame
        X_train_scaled = pd.DataFrame(X_train_scaled, 
                                      columns=X_train.columns,
                                      index=X_train.index)
        X_val_scaled = pd.DataFrame(X_val_scaled,
                                    columns=X_val.columns,
                                    index=X_val.index)
        X_test_scaled = pd.DataFrame(X_test_scaled,
                                     columns=X_test.columns,
                                     index=X_test.index)
        
        print("✅ Features normalizadas")
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def full_pipeline(self, df: pd.DataFrame) -> Tuple:
        """
        Pipeline completo de preprocesamiento.
        
        Args:
            df: DataFrame raw
            
        Returns:
            Tupla (X_train, X_val, X_test, y_train, y_val, y_test) scaled
        """
        print("\n" + "="*70)
        print("CREDIT SCORING PREPROCESSING PIPELINE")
        print("="*70 + "\n")
        
        # 1. Create target
        df = self.create_target(df)
        
        # 2. Clean financial features
        df = self.clean_financial_features(df)
        
        # 3. Create financial ratios
        df = self.create_financial_ratios(df)
        
        # 4. Create temporal features
        df = self.create_temporal_features(df)
        
        # 5. Encode categorical
        df = self.encode_categorical(df)
        
        # 6. Handle missing data
        df = self.handle_missing_data(df)
        
        # 7. Select features
        df = self.select_features(df)
        
        # 8. Prepare for modeling
        X, y = self.prepare_for_modeling(df)
        
        # 9. Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
        
        # 10. Scale
        X_train_scaled, X_val_scaled, X_test_scaled = self.scale_features(
            X_train, X_val, X_test
        )
        
        print("\n" + "="*70)
        print("✅ PIPELINE COMPLETADO")
        print("="*70)
        
        return (X_train_scaled, X_val_scaled, X_test_scaled, 
                y_train, y_val, y_test)
    
    def save_preprocessor(self, filepath: str = '../models/credit_preprocessor.pkl'):
        """
        Guarda preprocessor.
        
        Args:
            filepath: Ruta de guardado
        """
        preprocessor_data = {
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'categorical_mappings': self.categorical_mappings
        }
        
        Path(filepath).parent.mkdir(exist_ok=True, parents=True)
        joblib.dump(preprocessor_data, filepath)
        print(f"✅ Preprocessor guardado: {filepath}")
    
    def load_preprocessor(self, filepath: str = '../models/credit_preprocessor.pkl'):
        """
        Carga preprocessor guardado.
        
        Args:
            filepath: Ruta del archivo
        """
        preprocessor_data = joblib.load(filepath)
        self.scaler = preprocessor_data['scaler']
        self.feature_names = preprocessor_data['feature_names']
        self.categorical_mappings = preprocessor_data['categorical_mappings']
        print(f"✅ Preprocessor cargado: {filepath}")


    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.scaler is None or self.feature_names is None:
            raise ValueError("El preprocessor no está cargado o entrenado.")
    
        df = df.copy()
    
        df = self.clean_financial_features(df)
        df = self.create_financial_ratios(df)
        df = self.create_temporal_features(df)
        df = self.encode_categorical(df)
        df = self.handle_missing_data(df)
        df = self.select_features(df)
    
        df = df.apply(pd.to_numeric, errors='coerce')
        df = df.fillna(df.mean())
    
        # Asegurar mismas columnas
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
    
        # ⚠️ eliminar columnas extras que no existían en training
        df = df[self.feature_names]
    
        df_scaled = self.scaler.transform(df)
    
        return pd.DataFrame(df_scaled, columns=self.feature_names)




# Ejemplo de uso
if __name__ == "__main__":
    # Crear preprocessor
    prep = CreditScoringPreprocessor()
    
    # Cargar datos
    df = pd.read_csv('../data/raw/accepted_2007_to_2018Q4.csv', low_memory=False)
    
    # Pipeline completo
    X_train, X_val, X_test, y_train, y_val, y_test = prep.full_pipeline(df)
    
    # Guardar
    prep.save_preprocessor()
    
    print("\n✅ Preprocesamiento completado!")
