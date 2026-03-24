# src/models/train.py
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import xgboost as xgb
import gc
from typing import Dict, Any, Tuple, Union

from .transactionXGBoost import TransactionXGBoost


class ModelTrainer:
    """Class for training models with Optuna"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.best_params = None
        self.best_score = None
        self.is_binary = config.get("is_binary", True)  # 🔥 NUEVO
        
    def objective(
        self, 
        trial: optuna.Trial, 
        X: pd.DataFrame,
        y: pd.Series
    ) -> float:
        """Objective function for Optuna"""
        
        # 🔥 CAMBIO: Parámetros base según tipo de clasificación
        if self.is_binary:
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0, 3),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 10),  # 🔥 Para desbalance
                "tree_method": "hist",
                "device": "cuda",
                "objective": "binary:logistic",  # 🔥 Binario
                "eval_metric": "logloss",
                "random_state": 42,
            }
        else:
            # Multiclase
            params = {
                "max_depth": trial.suggest_int("max_depth", 5, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0, 3),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "tree_method": "hist",
                "device": "cuda",
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "random_state": 42,
            }
        
        n_folds = self.config.get("optuna_n_folds", 3)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        scores = []
        
        # Build the preprocessor
        groups = [f"group_{i+1}" for i in range(self.config["group_columns_number"])]
        categorical_features = self.config["categorical_features"] + groups
        
        transformers = []
        if self.config["numeric_features"]:
            transformers.append(('num', StandardScaler(), self.config["numeric_features"]))
        if categorical_features:
            transformers.append(('cat', OneHotEncoder(
                handle_unknown='ignore',
                max_categories=20,
                sparse_output=True
            ), categorical_features))
        if self.config["text_features"]:
            transformers.append(('txt', TfidfVectorizer(
                max_features=50,
                max_df=0.9,
                min_df=10
            ), self.config["text_features"][0]))
        
        preprocessor = ColumnTransformer(transformers=transformers)
        
        # 🔥 CAMBIO: Label encoder solo para multiclase
        if not self.is_binary:
            label_encoder = LabelEncoder()
        
        for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), start=1):
            print(f"   🚀 Fold {fold}/{n_folds}")
            
            X_train = X.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_train = y.iloc[train_idx]
            y_valid = y.iloc[valid_idx]
            
            try:
                # Preprocessing
                X_train_proc = preprocessor.fit_transform(X_train)
                X_valid_proc = preprocessor.transform(X_valid)
                
                # 🔥 CAMBIO: Encoding según tipo
                if self.is_binary:
                    # Binario: ya es 0/1, no necesita encoding
                    y_train_enc = y_train.values
                    num_rounds = params.pop("n_estimators")
                    
                    dtrain = xgb.DMatrix(X_train_proc, label=y_train_enc)
                    model = xgb.train(params, dtrain, num_boost_round=num_rounds, verbose_eval=False)
                    
                    # Predict probabilities
                    dvalid = xgb.DMatrix(X_valid_proc)
                    y_pred_proba = model.predict(dvalid)
                    y_pred = (y_pred_proba > 0.5).astype(int)
                    
                    # 🔥 Métricas para binario
                    acc = accuracy_score(y_valid, y_pred)
                    auc = roc_auc_score(y_valid, y_pred_proba)
                    f1 = f1_score(y_valid, y_pred)
                    
                    # Usar AUC como métrica principal para binario
                    score = auc
                    
                    print(f"      Acc: {acc:.4f}, AUC: {auc:.4f}, F1: {f1:.4f}")
                    
                else:
                    # Multiclase: encoding necesario
                    y_train_enc = label_encoder.fit_transform(y_train)
                    
                    num_classes = len(label_encoder.classes_)
                    params["num_class"] = num_classes
                    num_rounds = params.pop("n_estimators")
                    
                    dtrain = xgb.DMatrix(X_train_proc, label=y_train_enc)
                    model = xgb.train(params, dtrain, num_boost_round=num_rounds, verbose_eval=False)
                    
                    # Predict
                    dvalid = xgb.DMatrix(X_valid_proc)
                    y_pred_proba = model.predict(dvalid)
                    y_pred_class = y_pred_proba.argmax(axis=1)
                    y_pred = label_encoder.inverse_transform(y_pred_class)
                    
                    acc = accuracy_score(y_valid, y_pred)
                    score = acc
                    
                    print(f"      Accuracy: {acc:.4f}")
                
                scores.append(score)
                params["n_estimators"] = num_rounds  # Restaurar
                
            except Exception as e:
                print(f"      ❌ Error en fold {fold}: {e}")
                import traceback
                traceback.print_exc()
                scores.append(0.0)
            
            del X_train, X_valid, y_train, y_valid
            gc.collect()
        
        mean_score = float(np.mean(scores)) if scores else 0.0
        metric_name = "AUC" if self.is_binary else "Accuracy"
        print(f"   📈 Mean CV {metric_name}: {mean_score:.4f}")
        
        return mean_score
    
    def optimize_hyperparameters(
        self, 
        X: pd.DataFrame,
        y: pd.Series,
        n_trials: int = 3
    ) -> Dict[str, Any]:
        """Optimize xgboost hyperparameters using Optuna"""
        
        print("\n" + "=" * 60)
        print(f"🔍 HYPERPARAMETER OPTIMIZATION ({'BINARY' if self.is_binary else 'MULTICLASS'})")
        print("=" * 60)
        print(f"   Samples: {len(X):,}")
        print(f"   Trials: {n_trials}")
        print(f"   Metric: {'AUC-ROC' if self.is_binary else 'Accuracy'}")
        print("=" * 60 + "\n")
        
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: self.objective(trial, X, y),
            n_trials=n_trials,
            show_progress_bar=True,
            catch=(Exception,)
        )
        
        self.best_params = study.best_params
        self.best_score = study.best_value
        
        print(f"\n{'='*60}")
        print(f"🎯 OPTIMIZATION RESULTS")
        print(f"{'='*60}")
        print(f"Best params: {self.best_params}")
        metric_name = "AUC" if self.is_binary else "Accuracy"
        print(f"Best CV {metric_name}: {self.best_score:.4f}")
        print(f"{'='*60}\n")
        
        return self.best_params
    
    def train_final_model(
        self, 
        parquet_paths: list,
        best_params: Dict[str, Any]
    ) -> TransactionXGBoost:
        """Train the model with the best hyperparameters found"""
        
        print("=" * 60)
        print(f"🚀 FINAL TRAINING ({'BINARY' if self.is_binary else 'MULTICLASS'})")
        print("=" * 60)
        
        groups = [f"group_{i+1}" for i in range(self.config["group_columns_number"])]
        categorical_features = self.config["categorical_features"] + groups
        
        clf = TransactionXGBoost(
            parquet_load_paths=parquet_paths,
            numeric_features=self.config["numeric_features"],
            categorical_features=categorical_features,
            text_features=self.config["text_features"],
            target_column=self.config["target_column"],
            xgb_params=best_params,
            is_binary=self.is_binary  # 🔥 NUEVO
        )
        
        print(f"...Dataset loaded: {len(clf.X):,} rows")
        
        # Generate splits
        clf.split_data()
        
        # Train
        clf.fit()
        print("✅ Final training completed")
        
        return clf
    
    def subsample_data(
        self, 
        X: pd.DataFrame,
        y: pd.Series, 
        sample_size: int
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Stratified subsampled data for Optuna"""
        
        total_samples = len(y)
        
        if total_samples > sample_size:
            print(f"...Subsampling from {total_samples:,} to {sample_size:,}...")
            
            indices = np.arange(total_samples)
            _, sample_indices = train_test_split(
                indices,
                test_size=sample_size,
                stratify=y,
                random_state=42
            )
            
            sample_indices = np.sort(sample_indices)
            
            X_sampled = X.iloc[sample_indices].reset_index(drop=True)
            y_sampled = y.iloc[sample_indices].reset_index(drop=True)
            
            print(f"   ✅ Subsample created: {len(X_sampled):,} rows")
            
            # 🔥 NUEVO: Mostrar distribución si es binario
            if self.is_binary:
                n_class_0 = (y_sampled == 0).sum()
                n_class_1 = (y_sampled == 1).sum()
                print(f"   Distribution:")
                print(f"      Class 0: {n_class_0:,} ({n_class_0/len(y_sampled)*100:.1f}%)")
                print(f"      Class 1: {n_class_1:,} ({n_class_1/len(y_sampled)*100:.1f}%)")
            
            return X_sampled, y_sampled
        
        print(f"...Using all {total_samples:,} samples (smaller than sample_size)")
        return X, y