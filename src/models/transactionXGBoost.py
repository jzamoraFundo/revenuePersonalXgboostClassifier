# src/models/transactionXGBoost.py

from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import numpy as np
import time
from .transactionClassifier import TransactionClassifier


class TransactionXGBoost(TransactionClassifier):
    def __init__(
            self,
            parquet_load_paths, 
            numeric_features,
            categorical_features,
            text_features,
            target_column,
            xgb_params=None,
            is_binary=True  # 🔥 NUEVO: Indicar si es binario
    ):
        super().__init__(
            parquet_load_paths, 
            numeric_features,
            categorical_features,
            text_features,
            target_column,
            is_binary=is_binary  # 🔥 Pasar a la clase padre
        )
        
        # 🔥 XGBoost hyperparameters según tipo de clasificación
        if is_binary:
            default_params = dict(
                tree_method="hist",
                device="cuda",  # o "cpu"
                objective="binary:logistic",  # 🔥 Binario
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss',  # 🔥 Para binario
                scale_pos_weight=1  # 🔥 Ajustar si hay desbalance
            )
        else:
            # Multiclase
            default_params = dict(
                tree_method="hist",
                device="cuda",
                objective="multi:softprob",
                n_estimators=300,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric='mlogloss'
            )
        
        print(f"...Initialized XGBoost ({'Binary' if is_binary else 'Multiclass'} classification)")
        
        # Optuna overwrites here
        if xgb_params:
            default_params.update(xgb_params)
        
        self.xgb_params = default_params
        
        # 🔥 Label encoder solo para multiclase
        if not is_binary:
            self.label_encoder = LabelEncoder()

    # ==========================================
    # FIT (soporta binario y multiclase)
    # ==========================================
    def fit(self):
        if self.preprocessor is None:
            self.preprocess_data()

        # Takes X_train if exists, else use X complete
        if self.X_train is not None:
            X_to_fit = self.X_train
            y_to_fit = self.y_train
        else:
            X_to_fit = self.X
            y_to_fit = self.y

        # 🔥 CAMBIO: Configurar parámetros según tipo
        if self.is_binary:
            # Verificar que y sea 0 o 1
            unique_vals = np.unique(y_to_fit)
            if not set(unique_vals).issubset({0, 1}):
                raise ValueError(f"❌ Binary target must be 0 or 1. Found: {unique_vals}")
            
            # Calcular desbalance para scale_pos_weight
            n_pos = np.sum(y_to_fit == 1)
            n_neg = np.sum(y_to_fit == 0)
            scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1
            
            if 'scale_pos_weight' not in self.xgb_params:
                self.xgb_params['scale_pos_weight'] = scale_pos_weight
            
            print(f"...Training BINARY classifier with {len(X_to_fit):,} samples")
            print(f"   - Class 0: {n_neg:,} ({n_neg/len(y_to_fit)*100:.1f}%)")
            print(f"   - Class 1: {n_pos:,} ({n_pos/len(y_to_fit)*100:.1f}%)")
            print(f"   - scale_pos_weight: {scale_pos_weight:.3f}")
        else:
            # Multiclase: codificar si es necesario
            if not hasattr(y_to_fit.iloc[0] if hasattr(y_to_fit, 'iloc') else y_to_fit[0], '__int__'):
                y_to_fit = self.label_encoder.fit_transform(y_to_fit)
            
            self.xgb_params["num_class"] = len(self.label_encoder.classes_)
            print(f"...Training MULTICLASS classifier with {len(X_to_fit):,} samples, {len(self.label_encoder.classes_)} classes")
        
        print(f"...Preprocessing data...")
        print(f"   - Numeric features: {len(self.numeric_features)}")
        print(f"   - Categorical features: {len(self.categorical_features)}")
        print(f"   - Text features: {len(self.text_features)}")
        
        start = time.time()

        # Preprocessing
        X_processed = self.preprocessor.fit_transform(X_to_fit)
        
        print(f"...Preprocessing completed in {time.time() - start:.1f}s")
        print(f"   - Shape after preprocessing: {X_processed.shape}")

        # DMatrix
        print(f"...Building DMatrix...")
        dtrain = xgb.DMatrix(X_processed, label=y_to_fit)

        # Extract n_estimators
        num_rounds = self.xgb_params.pop("n_estimators", 300)

        print(f"🚀 Training XGBoost: {num_rounds} rounds, device={self.xgb_params.get('device', 'cpu')}")

        # Train
        self.model = xgb.train(
            params=self.xgb_params,
            dtrain=dtrain,
            num_boost_round=num_rounds,
            verbose_eval=50  # Show progress every 50 iterations
        )
        
        # Restore n_estimators
        self.xgb_params["n_estimators"] = num_rounds

        print("✅ Training completed")

    # ==========================================
    # PREDICT (soporta binario y multiclase)
    # ==========================================
    def predict(self, new_data):
        if self.preprocessor is None or self.model is None:
            raise ValueError("❌ The model is not trained")

        # Preprocessing (sparse)
        X_proc = self.preprocessor.transform(new_data)

        # DMatrix for predict
        dtest = xgb.DMatrix(X_proc)

        # 🔥 CAMBIO: Predicción según tipo
        if self.is_binary:
            # Predict probabilities for class 1
            y_pred_proba = self.model.predict(dtest)
            
            # Convert to 0/1 (threshold 0.5)
            y_pred_class = (y_pred_proba > 0.5).astype(int)
            
            return y_pred_class
        else:
            # Multiclass: predict softmax probabilities
            y_pred_proba = self.model.predict(dtest)
            
            # Take the class with highest probability
            y_pred_class = y_pred_proba.argmax(axis=1)
            
            # Decode labels
            return self.label_encoder.inverse_transform(y_pred_class)

    # ==========================================
    # PREDICT_PROBA (útil para métricas como AUC)
    # ==========================================
    def predict_proba(self, new_data):
        """
        Returns prediction probabilities
        - Binary: array of shape (n_samples,) with P(class=1)
        - Multiclass: array of shape (n_samples, n_classes)
        """
        if self.preprocessor is None or self.model is None:
            raise ValueError("❌ The model is not trained")

        # Preprocessing
        X_proc = self.preprocessor.transform(new_data)

        # DMatrix
        dtest = xgb.DMatrix(X_proc)

        # Predict probabilities
        y_pred_proba = self.model.predict(dtest)

        if self.is_binary:
            # Return probabilities for both classes: [[P(0), P(1)], ...]
            return np.column_stack([1 - y_pred_proba, y_pred_proba])
        else:
            return y_pred_proba