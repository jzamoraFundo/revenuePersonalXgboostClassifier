# scripts/analyze_train_errors.py

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import joblib
import json
import sys
import xgboost as xgb


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from src.models.transactionXGBoost import TransactionXGBoost

def analyze_train_set(config_path: str):
    """
    Analyze the train set with the saved model
    Extract correct and incorrect predictions for binary classification
    """
    
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    is_binary = config.get("is_binary", True)  # 🔥 NUEVO
    
    print("=" * 60)
    print(f"TRAIN SET ANALYSIS ({'BINARY' if is_binary else 'MULTICLASS'})")
    print("=" * 60)
    
    # 1. LOAD DATA
    print("\n📂 Loading data...")
    
    if config["group_columns_number"] > 0:
        groups = [f"group_{i+1}" for i in range(config["group_columns_number"])]
        categorical_features = config["categorical_features"] + groups
    else:
        categorical_features = config["categorical_features"]
    
    # 2. CREATE CLASSIFIER INSTANCE
    print("\n📂 Initializing classifier...")
    clf = TransactionXGBoost(
        parquet_load_paths=config["parquet_load_paths"],
        numeric_features=config["numeric_features"],
        categorical_features=categorical_features,
        text_features=config["text_features"],
        target_column=config["target_column"],
        xgb_params={},
        is_binary=is_binary  # 🔥 NUEVO
    )
    
    # 3. LOAD TRAINED MODEL
    print("\n📂 Loading trained model...")
    clf.load_model(config["model_path"])
    
    print("✅ Model loaded")
    
    # 4. GENERATE SPLITS
    print("\n✂️  Generating splits...")
    clf.split_data()
    
    print(f"✅ Train set: {len(clf.X_train):,} rows")
    
    # 5. MAKE PREDICTIONS ON TRAIN
    print("\n🔮 Predicting on train set...")
    
    # Preprocess train
    if clf.preprocessor is None:
        clf.preprocess_data()
    
    X_train_proc = clf.preprocessor.transform(clf.X_train)
    
    # DMatrix
    dtrain = xgb.DMatrix(X_train_proc)
    
    # 🔥 CAMBIO: Predicción según tipo
    if is_binary:
        # Binary: get probabilities and predictions
        y_pred_proba = clf.model.predict(dtrain)  # Shape: (n_samples,)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # True labels (already 0/1)
        y_train_true = clf.y_train.values if hasattr(clf.y_train, 'values') else clf.y_train
        
    else:
        # Multiclass
        y_pred_proba = clf.model.predict(dtrain)
        y_pred_encoded = y_pred_proba.argmax(axis=1)
        y_pred = clf.label_encoder.inverse_transform(y_pred_encoded)
        y_train_true = clf.label_encoder.inverse_transform(clf.y_train)
    
    print("✅ Predictions completed")
    
    # 6. CONFUSION MATRIX
    print("\n📊 Generating confusion matrix...")
    
    cm = confusion_matrix(y_train_true, y_pred)
    
    # 🔥 CAMBIO: Labels según tipo
    if is_binary:
        labels = ['Class 0', 'Class 1']
        figsize = (8, 6)
    else:
        labels = clf.label_encoder.classes_
        n_classes = len(labels)
        figsize = (max(12, n_classes * 0.8), max(10, n_classes * 0.8))
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Oranges',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix - Train Set', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    output_dir = Path("outputs/train_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cm_path = output_dir / "confusion_matrix_train.png"
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Confusion matrix saved: {cm_path}")
    
    # 7. GENERAL METRICS
    accuracy = accuracy_score(y_train_true, y_pred)
    
    print(f"\n📊 Train set metrics:")
    print(f"   Accuracy: {accuracy:.4f}")
    
    # 🔥 CAMBIO: Métricas según tipo
    if is_binary:
        f1 = f1_score(y_train_true, y_pred)
        
        # AUC with proper probabilities
        if y_pred_proba.ndim == 1:
            # XGBoost binary returns single probability
            auc = roc_auc_score(y_train_true, y_pred_proba)
        else:
            # If it returns matrix, take column 1
            auc = roc_auc_score(y_train_true, y_pred_proba[:, 1])
        
        print(f"   F1-Score: {f1:.4f}")
        print(f"   AUC-ROC: {auc:.4f}")
        
        # 🔥 NUEVO: ROC Curve para binario
        fpr, tpr, thresholds = roc_curve(y_train_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Train Set')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        roc_path = output_dir / "roc_curve_train.png"
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"💾 ROC curve saved: {roc_path}")
        
    else:
        f1_macro = f1_score(y_train_true, y_pred, average='macro')
        f1_weighted = f1_score(y_train_true, y_pred, average='weighted')
        
        print(f"   F1-Score (Macro): {f1_macro:.4f}")
        print(f"   F1-Score (Weighted): {f1_weighted:.4f}")
    
    # 8. DETAILED ANALYSIS
    print("\n" + "=" * 60)
    print("DETAILED ANALYSIS")
    print("=" * 60)

    # Create results DataFrame
    results_df = pd.DataFrame({
        'true_label': y_train_true,
        'predicted_label': y_pred,
        'is_correct': y_train_true == y_pred
    })
    
    # 🔥 NUEVO: Agregar probabilidades
    if is_binary:
        if y_pred_proba.ndim == 1:
            results_df['prob_class_1'] = y_pred_proba
            results_df['prob_class_0'] = 1 - y_pred_proba
        else:
            results_df['prob_class_0'] = y_pred_proba[:, 0]
            results_df['prob_class_1'] = y_pred_proba[:, 1]
        
        results_df['confidence'] = results_df[['prob_class_0', 'prob_class_1']].max(axis=1)

    # Add features from train set
    results_df = pd.concat([results_df.reset_index(drop=True), clf.X_train.reset_index(drop=True)], axis=1)

    # Add metadata if exists
    if clf.metadata_train is not None:
        results_df = pd.concat([results_df, clf.metadata_train.reset_index(drop=True)], axis=1)

    print(f"✅ Results DataFrame created: {len(results_df):,} rows, {len(results_df.columns)} columns")

    def analyze_class_binary(class_label, results_df, output_dir):
        """🔥 NUEVO: Analyze for binary classification"""
        
        print(f"\n{'='*60}")
        print(f"CLASS: {class_label}")
        print(f"{'='*60}")
        
        class_mask = results_df['true_label'] == class_label
        class_data = results_df[class_mask].copy()
        
        if len(class_data) == 0:
            print(f"⚠️  No samples of class {class_label} in train")
            return None
        
        correct = class_data[class_data['is_correct']]
        incorrect = class_data[~class_data['is_correct']]
        
        print(f"\n📊 Summary:")
        print(f"   Total: {len(class_data):,}")
        print(f"   Correct: {len(correct):,} ({len(correct)/len(class_data)*100:.1f}%)")
        print(f"   Incorrect: {len(incorrect):,} ({len(incorrect)/len(class_data)*100:.1f}%)")
        
        if 'confidence' in class_data.columns:
            print(f"   Avg confidence (correct): {correct['confidence'].mean():.3f}")
            print(f"   Avg confidence (incorrect): {incorrect['confidence'].mean():.3f}")
        
        # Save files
        correct_path = output_dir / f"class_{class_label}_correct.csv"
        correct.to_csv(correct_path, index=False)
        print(f"\n💾 Correct predictions saved: {correct_path}")
        
        incorrect_path = output_dir / f"class_{class_label}_incorrect.csv"
        incorrect.to_csv(incorrect_path, index=False)
        print(f"💾 Incorrect predictions saved: {incorrect_path}")
        
        # Confusion analysis
        if len(incorrect) > 0:
            other_class = 1 - class_label  # For binary: 0→1 or 1→0
            print(f"\n❌ Confusion:")
            print(f"   {class_label} → {other_class}: {len(incorrect):,} ({len(incorrect)/len(class_data)*100:.1f}%)")
        
        return {
            'class': int(class_label),
            'total': int(len(class_data)),
            'correct': int(len(correct)),
            'incorrect': int(len(incorrect)),
            'accuracy': float(len(correct) / len(class_data)) if len(class_data) > 0 else 0.0,
            'avg_confidence_correct': float(correct['confidence'].mean()) if 'confidence' in correct.columns and len(correct) > 0 else None,
            'avg_confidence_incorrect': float(incorrect['confidence'].mean()) if 'confidence' in incorrect.columns and len(incorrect) > 0 else None
        }

    def analyze_class_multiclass(class_label, results_df, output_dir):
        """Analyze for multiclass classification"""
        
        print(f"\n{'='*60}")
        print(f"CLASS: {class_label}")
        print(f"{'='*60}")
        
        class_mask = results_df['true_label'] == class_label
        class_data = results_df[class_mask].copy()
        
        if len(class_data) == 0:
            print(f"⚠️  No samples of class {class_label} in train")
            return None
        
        correct = class_data[class_data['is_correct']]
        incorrect = class_data[~class_data['is_correct']]
        
        print(f"\n📊 Summary:")
        print(f"   Total: {len(class_data):,}")
        print(f"   Correct: {len(correct):,} ({len(correct)/len(class_data)*100:.1f}%)")
        print(f"   Incorrect: {len(incorrect):,} ({len(incorrect)/len(class_data)*100:.1f}%)")
        
        correct_path = output_dir / f"class_{class_label}_correct.csv"
        correct.to_csv(correct_path, index=False)
        print(f"\n💾 Correct predictions saved: {correct_path}")
        
        incorrect_path = output_dir / f"class_{class_label}_incorrect.csv"
        incorrect.to_csv(incorrect_path, index=False)
        print(f"💾 Incorrect predictions saved: {incorrect_path}")
        
        if len(incorrect) > 0:
            print(f"\n❌ Most common confusions:")
            confusion_counts = incorrect['predicted_label'].value_counts()
            for pred_label, count in confusion_counts.head(5).items():
                print(f"   {class_label} → {pred_label}: {count:,} ({count/len(incorrect)*100:.1f}%)")
        
        return {
            'class': class_label,
            'total': int(len(class_data)),
            'correct': int(len(correct)),
            'incorrect': int(len(incorrect)),
            'accuracy': float(len(correct) / len(class_data)) if len(class_data) > 0 else 0.0
        }

    # 🔥 CAMBIO: Análisis según tipo
    if is_binary:
        stats_0 = analyze_class_binary(0, results_df, output_dir)
        stats_1 = analyze_class_binary(1, results_df, output_dir)
        
        summary = {
            'model_type': 'binary',
            'train_accuracy': float(accuracy),
            'train_f1': float(f1),
            'train_auc': float(auc),
            'class_0': stats_0,
            'class_1': stats_1
        }
    else:
        # Analyze specific classes (5 and 8) or all classes
        stats_5 = analyze_class_multiclass(5, results_df, output_dir)
        stats_8 = analyze_class_multiclass(8, results_df, output_dir)
        
        summary = {
            'model_type': 'multiclass',
            'train_accuracy': float(accuracy),
            'train_f1_macro': float(f1_macro),
            'train_f1_weighted': float(f1_weighted),
            'class_5': stats_5,
            'class_8': stats_8
        }

    # 9. SAVE SUMMARY
    summary_path = output_dir / "train_analysis_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\n💾 Summary saved: {summary_path}")

    # Save all predictions
    all_results_path = output_dir / "train_predictions_all.csv"
    results_df.to_csv(all_results_path, index=False)
    print(f"💾 All predictions saved: {all_results_path}")

    print("\n" + "=" * 60)
    print("✅ ANALYSIS COMPLETED")
    print("=" * 60)
    print(f"\nFiles generated in: {output_dir}")
    print(f"  - confusion_matrix_train.png")
    if is_binary:
        print(f"  - roc_curve_train.png")
        print(f"  - class_0_correct.csv")
        print(f"  - class_0_incorrect.csv")
        print(f"  - class_1_correct.csv")
        print(f"  - class_1_incorrect.csv")
    else:
        print(f"  - class_5_correct.csv")
        print(f"  - class_5_incorrect.csv")
        print(f"  - class_8_correct.csv")
        print(f"  - class_8_incorrect.csv")
    print(f"  - train_predictions_all.csv")
    print(f"  - train_analysis_summary.json")

if __name__ == "__main__":
    config_path = "configs/train.yaml"
    analyze_train_set(config_path)