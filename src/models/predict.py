# src/models/predict.py

import numpy as np
import pandas as pd
from typing import Union, List, Dict, Optional
import joblib
from pathlib import Path


class ModelPredictor:
    """Class for making predictions with trained models"""
    
    def __init__(self, model_path: str):
        """
        Initialize predictor with a trained model
        
        Args:
            model_path: Path to the saved model (.pkl or .ubj)
        """
        self.model_path = model_path
        self.model_dict = self.load_model(model_path)
        
        # Extract components
        self.model = self.model_dict.get("model")
        self.preprocessor = self.model_dict.get("preprocessor")
        self.label_encoder = self.model_dict.get("label_encoder")
        self.numeric_features = self.model_dict.get("numeric_features", [])
        self.categorical_features = self.model_dict.get("categorical_features", [])
        self.text_features = self.model_dict.get("text_features", [])
        self.is_binary = self.model_dict.get("is_binary", True)  # 🔥 NUEVO
        
        print(f"✅ Model type: {'Binary' if self.is_binary else 'Multiclass'}")
        
    def load_model(self, model_path: str) -> Dict:
        """Load a saved model"""
        print(f"📂 Loading model from: {model_path}")
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"❌ Model file not found: {model_path}")
        
        model_dict = joblib.load(model_path)
        print("✅ Model loaded successfully")
        
        return model_dict
    
    def preprocess_data(
        self, 
        X: Union[np.ndarray, pd.DataFrame]
    ) -> np.ndarray:
        """
        Preprocess input data using the saved preprocessor
        
        Args:
            X: Input data (DataFrame or array)
            
        Returns:
            Preprocessed data ready for prediction
        """
        if self.preprocessor is None:
            raise ValueError("❌ No preprocessor found in the model")
        
        # 🔥 NUEVO: Si X es DataFrame, asegurar que tenga las columnas correctas
        if isinstance(X, pd.DataFrame):
            all_features = self.numeric_features + self.categorical_features + self.text_features
            
            # Verificar columnas faltantes
            missing_cols = set(all_features) - set(X.columns)
            if missing_cols:
                raise ValueError(f"❌ Missing columns in input data: {missing_cols}")
            
            # Seleccionar solo las columnas necesarias en el orden correcto
            X = X[all_features]
        
        # Aplicar preprocessing
        X_processed = self.preprocessor.transform(X)
        
        return X_processed
    
    def predict(
        self, 
        X: Union[np.ndarray, pd.DataFrame],
        return_labels: bool = True  # 🔥 NUEVO: Retornar labels o encodings
    ) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input data
            return_labels: If True, return original labels (for multiclass).
                          For binary, always returns 0/1.
                          
        Returns:
            Array of predictions
        """
        # Preprocess
        X_processed = self.preprocess_data(X)
        
        # Import xgboost
        import xgboost as xgb
        
        # Create DMatrix
        dtest = xgb.DMatrix(X_processed)
        
        # 🔥 CAMBIO: Predicción según tipo
        if self.is_binary:
            # Binary: predict probabilities and threshold at 0.5
            y_pred_proba = self.model.predict(dtest)
            predictions = (y_pred_proba > 0.5).astype(int)
        else:
            # Multiclass
            y_pred_proba = self.model.predict(dtest)
            y_pred_class = y_pred_proba.argmax(axis=1)
            
            # Decode labels if requested
            if return_labels and self.label_encoder is not None:
                predictions = self.label_encoder.inverse_transform(y_pred_class)
            else:
                predictions = y_pred_class
        
        return predictions
    
    def predict_proba(
        self, 
        X: Union[np.ndarray, pd.DataFrame]
    ) -> np.ndarray:
        """
        Make predictions with probabilities
        
        Args:
            X: Input data
            
        Returns:
            Array of probabilities.
            - Binary: shape (n_samples, 2) with [P(class=0), P(class=1)]
            - Multiclass: shape (n_samples, n_classes)
        """
        # Preprocess
        X_processed = self.preprocess_data(X)
        
        # Import xgboost
        import xgboost as xgb
        
        # Create DMatrix
        dtest = xgb.DMatrix(X_processed)
        
        # 🔥 CAMBIO: Probabilidades según tipo
        if self.is_binary:
            # Binary: XGBoost returns P(class=1), we need [P(0), P(1)]
            y_pred_proba = self.model.predict(dtest)
            probabilities = np.column_stack([1 - y_pred_proba, y_pred_proba])
        else:
            # Multiclass: already returns full probability matrix
            probabilities = self.model.predict(dtest)
        
        return probabilities
    
    def predict_from_parquet(
        self, 
        parquet_path: str,
        return_labels: bool = True
    ) -> np.ndarray:
        """
        Make predictions from a parquet file
        
        Args:
            parquet_path: Path to parquet file
            return_labels: Whether to return original labels (multiclass)
            
        Returns:
            Array of predictions
        """
        print(f"📂 Loading data from: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        
        print(f"📊 Records loaded: {len(df):,}")
        
        predictions = self.predict(df, return_labels=return_labels)
        return predictions
    
    def predict_batch(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        batch_size: int = 10_000,
        return_labels: bool = True
    ) -> np.ndarray:
        """
        Predictions in batches for large datasets
        
        Args:
            X: Input data
            batch_size: Size of each batch
            return_labels: Whether to return original labels
            
        Returns:
            Array of predictions
        """
        n_samples = len(X)
        predictions = []
        
        print(f"🔄 Processing {n_samples:,} samples in batches of {batch_size:,}")
        
        for i in range(0, n_samples, batch_size):
            batch_end = min(i + batch_size, n_samples)
            
            if isinstance(X, pd.DataFrame):
                batch = X.iloc[i:batch_end]
            else:
                batch = X[i:batch_end]
            
            batch_preds = self.predict(batch, return_labels=return_labels)
            predictions.extend(batch_preds)
            
            if ((i // batch_size + 1) % 10 == 0) or (batch_end == n_samples):
                print(f"   Processed: {batch_end:,}/{n_samples:,}")
        
        return np.array(predictions)
    
    def predict_with_confidence(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        confidence_threshold: float = 0.7
    ) -> pd.DataFrame:
        """
        🔥 NUEVO: Make predictions with confidence scores
        
        Args:
            X: Input data
            confidence_threshold: Minimum confidence to consider prediction reliable
            
        Returns:
            DataFrame with predictions and confidence scores
        """
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        
        if self.is_binary:
            # For binary, confidence is max(P(0), P(1))
            confidence = np.max(probabilities, axis=1)
            
            results = pd.DataFrame({
                'prediction': predictions,
                'confidence': confidence,
                'prob_class_0': probabilities[:, 0],
                'prob_class_1': probabilities[:, 1],
                'is_confident': confidence >= confidence_threshold
            })
        else:
            # For multiclass
            confidence = np.max(probabilities, axis=1)
            
            results = pd.DataFrame({
                'prediction': predictions,
                'confidence': confidence,
                'is_confident': confidence >= confidence_threshold
            })
            
            # Add probabilities for each class
            if self.label_encoder is not None:
                for i, class_name in enumerate(self.label_encoder.classes_):
                    results[f'prob_{class_name}'] = probabilities[:, i]
        
        return results
    
    def get_model_info(self) -> Dict:
        """
        🔥 NUEVO: Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        info = {
            "model_path": self.model_path,
            "model_type": "Binary" if self.is_binary else "Multiclass",
            "has_preprocessor": self.preprocessor is not None,
            "has_label_encoder": self.label_encoder is not None,
            "numeric_features": len(self.numeric_features),
            "categorical_features": len(self.categorical_features),
            "text_features": len(self.text_features),
            "total_features": len(self.numeric_features) + len(self.categorical_features) + len(self.text_features)
        }
        
        if not self.is_binary and self.label_encoder is not None:
            info["n_classes"] = len(self.label_encoder.classes_)
            info["classes"] = list(self.label_encoder.classes_)
        
        return info


# 🔥 NUEVO: Función auxiliar para predicciones rápidas
def quick_predict(
    model_path: str,
    data: Union[str, pd.DataFrame],
    return_proba: bool = False
) -> np.ndarray:
    """
    Quick prediction function for convenience
    
    Args:
        model_path: Path to saved model
        data: Path to parquet file or DataFrame
        return_proba: If True, return probabilities
        
    Returns:
        Predictions or probabilities
    """
    predictor = ModelPredictor(model_path)
    
    if isinstance(data, str):
        # It's a file path
        df = pd.read_parquet(data)
    else:
        df = data
    
    if return_proba:
        return predictor.predict_proba(df)
    else:
        return predictor.predict(df)