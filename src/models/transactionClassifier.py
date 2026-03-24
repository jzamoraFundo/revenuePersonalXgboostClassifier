# src/models/transactionClassifier.py
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

class TransactionClassifier:
    def __init__(
            self, 
            parquet_load_paths, 
            numeric_features,
            categorical_features,
            text_features,
            target_column,
            is_binary=True):  # 🔥 NUEVO: Indicador de clasificación binaria

        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.target_column_name = target_column
        self.is_binary = is_binary  # 🔥 NUEVO

        # Preprocessor will be used in TransactionXGBoost (child class)
        self.preprocessor = None
        
        print("...Loading data...")
        try:
            dataset = pd.read_parquet(parquet_load_paths[0])
            self.metadata = pd.read_parquet(parquet_load_paths[1]) if len(parquet_load_paths) > 1 else None

            # Features y target
            self.X = dataset[self.numeric_features + self.categorical_features + self.text_features].copy()
            self.y = dataset[self.target_column_name].copy()
            
            print(f"...Data loaded: {len(dataset):,} rows")
            
        except Exception as e:
            print(f'❌ Error loading files: {e}')
            self.X = None
            self.y = None
            self.metadata = None
            raise
        
        # 🔥 CAMBIO: Para binario, no necesitamos versión sin codificar
        if self.is_binary:
            # Verificar que target sea 0 o 1
            unique_values = self.y.unique()
            if not set(unique_values).issubset({0, 1}):
                raise ValueError(f"❌ Target debe ser 0 o 1. Valores encontrados: {unique_values}")
            
            self.y_unencoded = self.y.copy()  # Para binario, son iguales
            self.label_encoder = None  # No necesario para binario
            print(f"...Binary target detected: {self.y.value_counts().to_dict()}")
        else:
            # Multiclase: guardamos versión sin codificar
            self.y_unencoded = self.y.copy()
            self.label_encoder = LabelEncoder()

        # Splits
        self.X_train = self.X_valid = self.X_test = None
        self.y_train = self.y_valid = self.y_test = None

        # Metadata splits
        self.metadata_train = self.metadata_valid = self.metadata_test = None

        # Original targets
        self.y_train_unencoded = self.y_valid_unencoded = self.y_test_unencoded = None

        # Model (assigned by the child class)
        self.model = None

    # =========================================================
    # PREPROCESSOR
    # =========================================================
    def preprocess_data(self):
        """Build the preprocess pipeline"""
        print("...Building the preprocessor...")
        
        transformers = []
        
        # Numeric features
        if self.numeric_features:
            transformers.append(
                ('num', StandardScaler(), self.numeric_features)
            )
        
        # Categorical features
        if self.categorical_features:
            transformers.append(
                ('cat', OneHotEncoder(
                    handle_unknown='ignore',
                    max_categories=20,
                    sparse_output=True
                ), self.categorical_features)
            )
        
        # Text features 
        if self.text_features:
            transformers.append(
                ('txt', TfidfVectorizer(
                    max_features=125,
                    max_df=0.9,
                    min_df=10,
                    ngram_range=(1, 1)
                ), self.text_features[0])
            )
        
        self.preprocessor = ColumnTransformer(transformers=transformers)
        
        print("...Preprocessor created")

    # =========================================================
    # TRAIN/VALIDATION/TEST SPLIT
    # =========================================================
    def split_data(self, le=None, split_params=None):
        """Split data in train/valid/test with stratified folds"""
        
        print("...Splitting data...")
        
        # 🔥 CAMBIO: Para binario, no codificamos
        if self.is_binary:
            # Target ya es 0/1, no necesita encoding
            self.y = self.y_unencoded.copy()
        else:
            # Multiclase: codificar labels
            if le is None:
                le = LabelEncoder()
            self.y = le.fit_transform(self.y_unencoded)
            self.label_encoder = le

        # Reset index to avoid problems
        self.X = self.X.reset_index(drop=True)
        self.y = self.y.reset_index(drop=True)
        self.y_unencoded = self.y_unencoded.reset_index(drop=True)
        
        if self.metadata is not None:
            self.metadata = self.metadata.reset_index(drop=True)

        # Default split params
        default_params = {
            'test_size': 0.3, 
            'random_state': 74, 
            'stratify': self.y
        }
        
        if split_params:
            default_params.update(split_params)

        # Train vs Temp (70% train, 30% temp)
        X_train, X_temp, y_train, y_temp = train_test_split(
            self.X, 
            self.y,
            test_size=default_params["test_size"],
            stratify=self.y,
            random_state=default_params["random_state"]
        )

        # Valid vs Test (15% valid, 15% test del total)
        X_valid, X_test, y_valid, y_test = train_test_split(
            X_temp, 
            y_temp,
            test_size=0.5,
            stratify=y_temp,
            random_state=default_params["random_state"]
        )

        # Saving the original index
        train_idx = X_train.index
        valid_idx = X_valid.index
        test_idx  = X_test.index

        # Splits with index reset
        self.X_train = self.X.loc[train_idx].reset_index(drop=True)
        self.X_valid = self.X.loc[valid_idx].reset_index(drop=True)
        self.X_test  = self.X.loc[test_idx].reset_index(drop=True)

        self.y_train = pd.Series(self.y, index=self.X.index).loc[train_idx].reset_index(drop=True)
        self.y_valid = pd.Series(self.y, index=self.X.index).loc[valid_idx].reset_index(drop=True)
        self.y_test  = pd.Series(self.y, index=self.X.index).loc[test_idx].reset_index(drop=True)

        # Save unencoded versions
        self.y_train_unencoded = self.y_unencoded.loc[train_idx].reset_index(drop=True)
        self.y_valid_unencoded = self.y_unencoded.loc[valid_idx].reset_index(drop=True)
        self.y_test_unencoded = self.y_unencoded.loc[test_idx].reset_index(drop=True)

        # Metadata splits
        if self.metadata is not None:
            self.metadata_train = self.metadata.loc[train_idx].reset_index(drop=True)
            self.metadata_valid = self.metadata.loc[valid_idx].reset_index(drop=True)
            self.metadata_test  = self.metadata.loc[test_idx].reset_index(drop=True)

        # 🔥 MOSTRAR DISTRIBUCIÓN DE CLASES
        print(f"...Splits created:")
        print(f"   Train: {len(self.X_train):,} ({len(self.X_train)/len(self.X)*100:.1f}%)")
        print(f"   Valid: {len(self.X_valid):,} ({len(self.X_valid)/len(self.X)*100:.1f}%)")
        print(f"   Test:  {len(self.X_test):,} ({len(self.X_test)/len(self.X)*100:.1f}%)")
        
        if self.is_binary:
            print(f"\n...Target distribution:")
            print(f"   Train - Class 0: {(self.y_train == 0).sum():,}, Class 1: {(self.y_train == 1).sum():,}")
            print(f"   Valid - Class 0: {(self.y_valid == 0).sum():,}, Class 1: {(self.y_valid == 1).sum():,}")
            print(f"   Test  - Class 0: {(self.y_test == 0).sum():,}, Class 1: {(self.y_test == 1).sum():,}")

    # =========================================================
    # STRATIFIED CV GENERATOR
    # =========================================================
    def cross_validation_splits(self, n_splits=5, random_state=42):
        """Generates splits for stratified cross validation"""
        
        print(f"...Generating {n_splits} folds for CV...")
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        
        #  Usar self.y en lugar de self.y_unencoded
        stratify_target = self.y if self.is_binary else self.y_unencoded
        
        for fold, (train_idx, valid_idx) in enumerate(skf.split(self.X, stratify_target), start=1):
            X_train = self.X.iloc[train_idx].copy()
            X_valid = self.X.iloc[valid_idx].copy()
            y_train = stratify_target.iloc[train_idx].copy()
            y_valid = stratify_target.iloc[valid_idx].copy()
            
            print(f"   Fold {fold}: Train={len(X_train):,}, Valid={len(X_valid):,}")
            
            yield X_train, X_valid, y_train, y_valid

    # =========================================================
    # SAVE / LOAD MODEL
    # =========================================================
    def save_model(self, path):
        """Saves the preprocessor, label encoder and XGBoost model."""
        
        if self.model is None:
            raise ValueError("❌ The model is not trained.")
        
        if self.preprocessor is None:
            print("⚠️  Preprocessor not found, saving model only")

        save_dict = {
            "model": self.model,
            "label_encoder": self.label_encoder,  # None para binario
            "preprocessor": self.preprocessor,
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "text_features": self.text_features,
            "is_binary": self.is_binary,  #  Guardar tipo de clasificación
        }

        # makes dir if doesn't exist
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(save_dict, path)
        print(f"...Model saved in: {path}")

    def load_model(self, path):
        """Load preprocessor, label encoder and XGBoost model."""
        
        print(f"...Loading model from: {path}")
        
        loaded = joblib.load(path)
        
        self.model = loaded["model"]
        self.label_encoder = loaded.get("label_encoder", None)
        self.preprocessor = loaded.get("preprocessor", None)
        self.numeric_features = loaded.get("numeric_features", self.numeric_features)
        self.categorical_features = loaded.get("categorical_features", self.categorical_features)
        self.text_features = loaded.get("text_features", self.text_features)
        self.is_binary = loaded.get("is_binary", False)  # 🔥 NUEVO

        print(f"...Model loaded successfully ({'Binary' if self.is_binary else 'Multiclass'})")

    # =========================================================
    # SAVE / LOAD SPLITS
    # =========================================================
    def save_splits(self, split_save_paths):
        """Save splits in CSV files"""
        
        print("...Saving splits...")
        
        for filepath in split_save_paths:
            name = Path(filepath).stem
            dataset = getattr(self, name, None)
            
            if dataset is None:
                print(f"❌ Split '{name}' not found, skipping...")
                continue
            
            # makes dir if doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            # Saving depending the type
            if isinstance(dataset, pd.DataFrame): 
                dataset.to_csv(filepath, index=False, encoding="utf-8")
            elif isinstance(dataset, pd.Series):
                dataset.to_csv(filepath, index=False, encoding="utf-8", header=True)
            else:
                # Converting to Series if it is numpy or other file type
                pd.Series(dataset).to_csv(filepath, index=False, encoding="utf-8", header=True)
            
            print(f"   ...{name} saved in: {filepath}")
        
        print("...Splits saved successfully")

    def load_splits(self, split_save_paths):
        """Load the splits from CSV files"""
        
        print("...Loading splits...")
        
        for filepath in split_save_paths:
            name = Path(filepath).stem
            
            if not Path(filepath).exists():
                print(f"❌ File '{filepath}' not found, skipping...")
                continue
            
            df = pd.read_csv(filepath)

            # Convert to Series if it is one column
            if df.shape[1] == 1:
                df = df.iloc[:, 0]

            setattr(self, name, df)
            print(f"   ...{name} loaded: {len(df):,} rows")
        
        print("...Splits loaded successfully")