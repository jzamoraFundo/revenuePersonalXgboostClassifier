# train_model.py
import yaml
import json
from .train import ModelTrainer
from .evaluate import ModelEvaluator
from .transactionXGBoost import TransactionXGBoost


def train_model(path):
    with open(path, "r") as file:
        config = yaml.safe_load(file)
    
    OPTUNA_SAMPLE_SIZE = config.get("optuna_sample_size", 500_000)
    OPTUNA_N_TRIALS = config.get("optuna_n_trials", 20)
    IS_BINARY = config.get("is_binary", True)
    
    print(f"\n{'='*60}")
    print(f"🎯 {'BINARY' if IS_BINARY else 'MULTICLASS'} CLASSIFICATION TRAINING")
    print(f"{'='*60}\n")
    
    trainer = ModelTrainer(config)  # 🔥 is_binary se lee del config aquí
    
    # Stage 1: Optuna optimization
    groups = [f"group_{i+1}" for i in range(config["group_columns_number"])]
    categorical_features = config["categorical_features"] + groups
    
    print("...Loading data for optimization...")
    base_clf = TransactionXGBoost(
        parquet_load_paths=config["parquet_load_paths"],
        numeric_features=config["numeric_features"],
        categorical_features=categorical_features,
        text_features=config["text_features"],
        target_column=config["target_column"],
        xgb_params={},
        is_binary=IS_BINARY
    )
    
    # Mostrar distribución de clases
    if IS_BINARY:
        y_values = base_clf.y_unencoded
        n_class_0 = (y_values == 0).sum()
        n_class_1 = (y_values == 1).sum()
        print(f"\n📊 Target distribution:")
        print(f"   Class 0: {n_class_0:,} ({n_class_0/len(y_values)*100:.1f}%)")
        print(f"   Class 1: {n_class_1:,} ({n_class_1/len(y_values)*100:.1f}%)")
        
        # Advertencia si hay desbalance severo
        imbalance_ratio = max(n_class_0, n_class_1) / min(n_class_0, n_class_1)
        if imbalance_ratio > 10:
            print(f"   ⚠️  WARNING: Severe class imbalance (ratio: {imbalance_ratio:.1f}:1)")
            print(f"   ⚠️  scale_pos_weight will be optimized by Optuna")
    
    # Subsampling
    X_sample, y_sample = trainer.subsample_data(
        base_clf.X,
        base_clf.y_unencoded,
        OPTUNA_SAMPLE_SIZE
    )
    
    # 🔥 CAMBIO: NO pasar is_binary (ya está en self)
    best_params = trainer.optimize_hyperparameters(
        X_sample,
        y_sample,
        n_trials=OPTUNA_N_TRIALS
        # 🔥 ELIMINAR: is_binary=IS_BINARY
    )
    
    # Cleaning memory
    del base_clf, X_sample, y_sample
    import gc
    gc.collect()
    
    # Stage 2: Final Training with best hyperparameters found
    final_model = trainer.train_final_model(
        parquet_paths=config["parquet_load_paths"],
        best_params=best_params
        # 🔥 ELIMINAR: is_binary=IS_BINARY
    )
    
    # Saving model
    final_model.save_model(config["model_path"])
    
    # Stage 3: Evaluate the model and generate reports
    evaluator = ModelEvaluator(final_model, config)
    metrics = evaluator.full_evaluation()
    
    # Saving results
    results = {
        "best_params": best_params,
        "best_val_score": trainer.best_score,
        "sample_size_optuna": OPTUNA_SAMPLE_SIZE,
        "n_trials": OPTUNA_N_TRIALS,
        "is_binary": IS_BINARY,
        **metrics
    }
    
    with open(config["parameters_path"], "w") as f:
        json.dump(results, f, indent=4)
    
    if config.get("save_splits", 0) == 1:
        final_model.save_splits(config["split_save_paths"])
    
    print("\n" + "="*60)
    print("✅ TRAINING PROCESS COMPLETED")
    print("="*60)
    print(f"📁 Model saved: {config['model_path']}")
    print(f"📁 Parameters saved: {config['parameters_path']}")
    
    if IS_BINARY:
        print(f"\n📊 Final Metrics:")
        print(f"   Accuracy: {metrics.get('validation_accuracy', 'N/A')}")
        print(f"   AUC-ROC: {metrics.get('validation_auc', 'N/A')}")
        print(f"   F1-Score: {metrics.get('validation_f1', 'N/A')}")
    else:
        print(f"\n📊 Final Metrics:")
        print(f"   Accuracy: {metrics.get('validation_accuracy', 'N/A')}")
        print(f"   F1-Score (Macro): {metrics.get('validation_f1_macro', 'N/A')}")