# src/models/evaluate.py
import numpy as np
import json
import os
from typing import Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)


class ModelEvaluator:
    """Class that evaluates the models and generates the reports"""
    
    def __init__(self, model, config: Dict):
        self.model = model
        self.config = config
        self.is_binary = config.get("is_binary", True)  # 🔥 NUEVO
        
    def evaluate_split(
        self, 
        X: np.ndarray, 
        y_true: np.ndarray, 
        split_name: str = "validation"
    ) -> Dict:
        """Evaluates the model in a specific split"""
        
        print(f"\n🔍 Evaluating on {split_name.upper()} set...")
        
        # Predicciones
        y_pred = self.model.predict(X)
        
        # Métricas base
        accuracy = accuracy_score(y_true, y_pred)
        
        metrics = {
            f"{split_name}_accuracy": float(accuracy),
        }
        
        # 🔥 CAMBIO: Métricas según tipo de clasificación
        if self.is_binary:
            # Métricas binarias
            f1 = f1_score(y_true, y_pred, pos_label=1)
            
            # Obtener probabilidades para AUC
            try:
                y_pred_proba = self.model.predict_proba(X)
                
                # Si predict_proba retorna matriz (n_samples, 2), tomar columna de clase 1
                if y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 2:
                    y_pred_proba = y_pred_proba[:, 1]
                
                auc = roc_auc_score(y_true, y_pred_proba)
                avg_precision = average_precision_score(y_true, y_pred_proba)
                
                metrics[f"{split_name}_auc"] = float(auc)
                metrics[f"{split_name}_avg_precision"] = float(avg_precision)
                
                print(f"\n📊 Metrics on {split_name}:")
                print(f"   Accuracy: {accuracy:.4f}")
                print(f"   AUC-ROC: {auc:.4f}")
                print(f"   F1-Score: {f1:.4f}")
                print(f"   Avg Precision: {avg_precision:.4f}")
                
            except Exception as e:
                print(f"   ⚠️  Could not calculate AUC: {e}")
                print(f"\n📊 Metrics on {split_name}:")
                print(f"   Accuracy: {accuracy:.4f}")
                print(f"   F1-Score: {f1:.4f}")
            
            metrics[f"{split_name}_f1"] = float(f1)
            
        else:
            # Métricas multiclase
            f1_macro = f1_score(y_true, y_pred, average='macro')
            f1_weighted = f1_score(y_true, y_pred, average='weighted')
            
            metrics[f"{split_name}_f1_macro"] = float(f1_macro)
            metrics[f"{split_name}_f1_weighted"] = float(f1_weighted)
            
            print(f"\n📊 Metrics on {split_name}:")
            print(f"   Accuracy: {accuracy:.4f}")
            print(f"   F1-Score (Macro): {f1_macro:.4f}")
            print(f"   F1-Score (Weighted): {f1_weighted:.4f}")
        
        return metrics, y_pred
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        split_name: str = "validation",
        save_path: Optional[str] = None
    ):
        """Generates and saves the confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        # 🔥 CAMBIO: Labels según tipo
        if self.is_binary:
            labels = ['Class 0', 'Class 1']
            figsize = (8, 6)
        else:
            # 🔥 CAMBIO: Manejar caso sin label_encoder (binario)
            if hasattr(self.model, 'label_encoder') and self.model.label_encoder is not None:
                labels = self.model.label_encoder.classes_
            else:
                labels = np.unique(y_true)
            
            n_classes = len(labels)
            figsize = (max(10, n_classes * 0.8), max(8, n_classes * 0.8))
        
        plt.figure(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues' if split_name == "validation" else 'Greens',
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={'label': 'Count'}
        )
        plt.title(f'Confusion Matrix - {split_name.capitalize()}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.config.get(
                f"confusion_matrix_{split_name}_path",
                f"outputs/confusion_matrix_{split_name}.png"
            )
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"💾 Confusion matrix saved in: {save_path}")
    
    def plot_roc_curve(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        split_name: str = "validation",
        save_path: Optional[str] = None
    ):
        """🔥 NUEVO: Plots ROC curve (only for binary)"""
        
        if not self.is_binary:
            return
        
        try:
            y_pred_proba = self.model.predict_proba(X)
            
            # Si predict_proba retorna matriz (n_samples, 2), tomar columna de clase 1
            if y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 2:
                y_pred_proba = y_pred_proba[:, 1]
            
            fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
            auc = roc_auc_score(y_true, y_pred_proba)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {split_name.capitalize()}')
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            
            if save_path is None:
                save_path = f"outputs/roc_curve_{split_name}.png"
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"💾 ROC curve saved in: {save_path}")
            
        except Exception as e:
            print(f"   ⚠️  Could not plot ROC curve: {e}")
    
    def generate_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        split_name: str = "validation",
        save_path: Optional[str] = None
    ):
        """Generates and saves the classification report"""
        
        # 🔥 CAMBIO: target_names según tipo
        if self.is_binary:
            target_names = ['Class 0', 'Class 1']
        else:
            if hasattr(self.model, 'label_encoder') and self.model.label_encoder is not None:
                target_names = [str(c) for c in self.model.label_encoder.classes_]
            else:
                target_names = [str(c) for c in np.unique(y_true)]
        
        # Print the report in terminal
        print(f"\n📋 Classification Report ({split_name.capitalize()}):")
        print(classification_report(y_true, y_pred, target_names=target_names))
        
        # Guardar como JSON
        report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
        
        if save_path is None:
            save_path = self.config.get(
                f"classification_report_{split_name}_path",
                f"outputs/classification_report_{split_name}.json"
            )
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(report, f, indent=4)
        
        print(f"💾 Report saved in: {save_path}")
    
    def full_evaluation(self) -> Dict:
        """Complete evaluation for the model (validation + test)"""
        
        print("\n" + "=" * 60)
        print(f"📊 MODEL EVALUATION ({'BINARY' if self.is_binary else 'MULTICLASS'})")
        print("=" * 60)
        
        all_metrics = {}
        
        # 🔥 CAMBIO: Para binario, y_true no necesita inverse_transform
        # Evaluación en validación
        if self.model.X_valid is not None:
            if self.is_binary:
                y_valid_true = self.model.y_valid.values if hasattr(self.model.y_valid, 'values') else self.model.y_valid
            else:
                y_valid_true = self.model.label_encoder.inverse_transform(self.model.y_valid)
            
            metrics, y_pred = self.evaluate_split(
                self.model.X_valid,
                y_valid_true,
                "validation"
            )
            all_metrics.update(metrics)
            
            # Plots for validation
            self.plot_confusion_matrix(y_valid_true, y_pred, "validation")
            self.generate_classification_report(y_valid_true, y_pred, "validation")
            
            # 🔥 NUEVO: ROC curve para binario
            if self.is_binary:
                self.plot_roc_curve(self.model.X_valid, y_valid_true, "validation")
        
        # Evaluation on test
        if self.model.X_test is not None:
            if self.is_binary:
                y_test_true = self.model.y_test.values if hasattr(self.model.y_test, 'values') else self.model.y_test
            else:
                y_test_true = self.model.label_encoder.inverse_transform(self.model.y_test)
            
            metrics, y_pred = self.evaluate_split(
                self.model.X_test,
                y_test_true,
                "test"
            )
            all_metrics.update(metrics)
            
            # Plots for test
            self.plot_confusion_matrix(y_test_true, y_pred, "test")
            self.generate_classification_report(y_test_true, y_pred, "test")
            
            # 🔥 NUEVO: ROC curve para binario
            if self.is_binary:
                self.plot_roc_curve(self.model.X_test, y_test_true, "test")
        
        print("\n" + "=" * 60)
        print("✅ EVALUATION COMPLETED")
        print("=" * 60)
        
        return all_metrics