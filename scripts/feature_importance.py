# scripts/feature_importance_analysis.py
"""
Análisis de importancia de features para modelo XGBoost
Incluye: built-in importance y SHAP
Soporta clasificación binaria y multiclase
"""

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import xgboost as xgb
import shap

# Setup
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from src.models.transactionXGBoost import TransactionXGBoost

# Configuración de plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_model_and_data(config_path: str):
    """Carga el modelo entrenado y los datos"""
    
    print("=" * 80)
    print("CARGANDO MODELO Y DATOS")
    print("=" * 80)
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    is_binary = config.get("is_binary", True)  # 🔥 NUEVO
    
    # Configurar features
    if config.get("group_columns_number", 0) > 0:
        groups = [f"group_{i+1}" for i in range(config["group_columns_number"])]
        categorical_features = config["categorical_features"] + groups
    else:
        categorical_features = config["categorical_features"]
    
    # Crear instancia
    print(f"\n📂 Inicializando clasificador ({'BINARY' if is_binary else 'MULTICLASS'})...")
    clf = TransactionXGBoost(
        parquet_load_paths=config["parquet_load_paths"],
        numeric_features=config["numeric_features"],
        categorical_features=categorical_features,
        text_features=config["text_features"],
        target_column=config["target_column"],
        xgb_params={},
        is_binary=is_binary  # 🔥 NUEVO
    )
    
    # Cargar modelo
    print("📂 Cargando modelo entrenado...")
    clf.load_model(config["model_path"])
    
    # Generar splits
    print("✂️  Generando splits...")
    clf.split_data()
    
    # Preprocesar
    print("🔄 Preprocesando datos...")
    if clf.preprocessor is None:
        clf.preprocess_data()
    
    X_train_proc = clf.preprocessor.transform(clf.X_train)
    X_test_proc = clf.preprocessor.transform(clf.X_test)
    
    print(f"\n✅ Datos cargados:")
    print(f"   Train: {X_train_proc.shape[0]:,} filas, {X_train_proc.shape[1]:,} features")
    print(f"   Test: {X_test_proc.shape[0]:,} filas, {X_test_proc.shape[1]:,} features")
    print(f"   Tipo: {'Clasificación Binaria' if is_binary else 'Clasificación Multiclase'}")
    
    return clf, X_train_proc, X_test_proc, config


def analyze_builtin_importance(clf, output_dir: Path):
    """Analiza importancia usando métodos built-in de XGBoost"""
    
    print("\n" + "=" * 80)
    print("1. IMPORTANCIA BUILT-IN (XGBOOST)")
    print("=" * 80)
    
    # Obtener feature names
    feature_names = clf.preprocessor.get_feature_names_out()
    
    # Diferentes tipos de importancia
    importance_types = ['weight', 'gain', 'cover']
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    
    for idx, imp_type in enumerate(importance_types):
        print(f"\n📊 Calculando importancia tipo: {imp_type}")
        
        importance_dict = clf.model.get_score(importance_type=imp_type)
        
        if not importance_dict:
            print(f"   ⚠️  No se encontró importancia tipo {imp_type}")
            continue
        
        # Convertir a DataFrame
        imp_df = pd.DataFrame([
            {'feature': k, 'importance': v} 
            for k, v in importance_dict.items()
        ]).sort_values('importance', ascending=False)
        
        # Mapear feature numbers a nombres
        imp_df['feature_name'] = imp_df['feature'].apply(
            lambda x: feature_names[int(x.replace('f', ''))] if x.startswith('f') else x
        )
        
        print(f"   Top 10 features ({imp_type}):")
        for i, row in imp_df.head(10).iterrows():
            print(f"      {row['feature_name'][:50]}: {row['importance']:.2f}")
        
        # Plot
        top_n = 20
        ax = axes[idx]
        imp_df.head(top_n).plot(
            x='feature_name', 
            y='importance', 
            kind='barh', 
            ax=ax,
            color='steelblue'
        )
        ax.set_title(f'Feature Importance - {imp_type.upper()}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance Score', fontsize=11)
        ax.set_ylabel('')
        ax.invert_yaxis()
        ax.legend().set_visible(False)
        
        # Guardar CSV
        csv_path = output_dir / f"importance_{imp_type}.csv"
        imp_df.to_csv(csv_path, index=False)
        print(f"   💾 Guardado en: {csv_path}")
    
    plt.tight_layout()
    plot_path = output_dir / "builtin_importance_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Gráfico guardado en: {plot_path}")
    
    return imp_df


def analyze_shap_importance(clf, X_test_proc, output_dir: Path, is_binary: bool, sample_size: int = 10000):
    """
    Analiza importancia usando SHAP values
    🔥 MEJORADO: Soporta clasificación binaria y multiclase
    """
    
    print("\n" + "=" * 80)
    print(f"2. IMPORTANCIA SHAP ({'BINARY' if is_binary else 'MULTICLASS'})")
    print("=" * 80)
    
    # Sample para acelerar
    if X_test_proc.shape[0] > sample_size:
        print(f"\n📊 Usando muestra de {sample_size:,} registros (de {X_test_proc.shape[0]:,})")
        np.random.seed(42)
        indices = np.random.choice(X_test_proc.shape[0], sample_size, replace=False)
        X_sample = X_test_proc[indices]
    else:
        X_sample = X_test_proc
        print(f"\n📊 Usando todos los {X_test_proc.shape[0]:,} registros de test")
    
    # Crear explainer
    print("🔮 Creando SHAP explainer...")
    explainer = shap.TreeExplainer(clf.model)
    
    print("🔮 Calculando SHAP values...")
    shap_values = explainer.shap_values(X_sample)
    
    print(f"✅ SHAP values calculados")
    print(f"   Type: {type(shap_values)}")
    
    # 🔥 NUEVO: Detectar estructura de shap_values
    if isinstance(shap_values, list):
        print(f"   Multiclase detectado: {len(shap_values)} clases")
        print(f"   Shape por clase: {shap_values[0].shape}")
    else:
        print(f"   Shape: {shap_values.shape}")
        if is_binary:
            print(f"   Clasificación binaria detectada")
    
    # Get feature names
    feature_names = clf.preprocessor.get_feature_names_out()
    print(f"   Total features: {len(feature_names)}")
    
    # 🔥 NUEVO: Summary plot adaptado según tipo
    print("\n📊 Generando summary plot...")
    plt.figure(figsize=(12, 10))
    
    if is_binary:
        # Para binario, SHAP devuelve valores para la clase positiva (clase 1)
        # Si es lista (raro en binario), tomar el segundo elemento
        if isinstance(shap_values, list):
            shap_to_plot = shap_values[1]  # Clase 1
            print("   Usando SHAP values para clase 1 (positiva)")
        else:
            shap_to_plot = shap_values
            print("   Usando SHAP values directos")
    else:
        # Para multiclase, usar lista completa
        shap_to_plot = shap_values
    
    shap.summary_plot(
        shap_to_plot, 
        X_sample, 
        feature_names=feature_names,
        max_display=25,
        show=False
    )
    plt.tight_layout()
    summary_path = output_dir / "shap_summary_plot.png"
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Summary plot guardado en: {summary_path}")
    
    # 🔥 NUEVO: Bar plot adaptado
    print("\n📊 Generando bar plot...")
    plt.figure(figsize=(10, 10))
    shap.summary_plot(
        shap_to_plot, 
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        max_display=25,
        show=False
    )
    plt.tight_layout()
    bar_path = output_dir / "shap_bar_plot.png"
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Bar plot guardado en: {bar_path}")
    
    # 🔥 MEJORADO: Calcular importancia promedio según tipo
    print("\n📊 Calculando SHAP importance...")
    
    if isinstance(shap_values, list):
        # Multiclase
        print("   Promediando importancia entre clases...")
        shap_importance_per_class = [np.abs(sv).mean(axis=0) for sv in shap_values]
        shap_importance = np.mean(shap_importance_per_class, axis=0)
        
        # Guardar importancia por clase
        for class_idx, class_shap in enumerate(shap_importance_per_class):
            class_df = pd.DataFrame({
                'feature': list(feature_names),
                'shap_importance': list(class_shap)
            }).sort_values('shap_importance', ascending=False)
            
            class_csv_path = output_dir / f"shap_importance_class_{class_idx}.csv"
            class_df.to_csv(class_csv_path, index=False)
            print(f"   💾 Clase {class_idx} guardada en: {class_csv_path}")
    
    else:
        # Binario o forma simple
        if is_binary:
            print("   Calculando importancia para clasificación binaria...")
            # Para binario, los valores representan el impacto hacia la clase positiva
            shap_importance = np.abs(shap_values).mean(axis=0)
        else:
            print("   Calculando importancia (formato no-lista)...")
            shap_importance = np.abs(shap_values).mean(axis=0)
        
        # Asegurar que sea 1D
        if len(shap_importance.shape) > 1:
            shap_importance = shap_importance.flatten()
    
    print(f"   Features: {len(feature_names)}, SHAP importance shape: {shap_importance.shape}")
    
    # 🔥 MEJORADO: Validación de dimensiones
    if len(shap_importance) != len(feature_names):
        print(f"   ⚠️  Mismatch detectado: {len(feature_names)} features vs {len(shap_importance)} values")
        
        # Intentar resolver
        if len(shap_importance) % len(feature_names) == 0:
            n_groups = len(shap_importance) // len(feature_names)
            print(f"   Detectados {n_groups} grupos implícitos. Intentando reshape...")
            shap_importance = shap_importance.reshape(n_groups, len(feature_names)).mean(axis=0)
            print(f"   ✅ Reshape exitoso: {shap_importance.shape}")
        else:
            raise ValueError(
                f"❌ No se pudo resolver mismatch: "
                f"{len(feature_names)} features vs {len(shap_importance)} importance values"
            )
    
    # Crear DataFrame con importancia
    shap_df = pd.DataFrame({
        'feature': list(feature_names),
        'shap_importance': list(shap_importance)
    }).sort_values('shap_importance', ascending=False)
    
    print(f"\n📊 Top 15 features por SHAP importance:")
    for i, row in shap_df.head(15).iterrows():
        print(f"   {row['feature'][:50]}: {row['shap_importance']:.6f}")
    
    # Guardar CSV general
    csv_path = output_dir / "shap_importance.csv"
    shap_df.to_csv(csv_path, index=False)
    print(f"\n✅ SHAP importance guardado en: {csv_path}")
    
    # 🔥 NUEVO: Plot de top features simplificado
    print("\n📊 Generando gráfico de top features...")
    plt.figure(figsize=(10, 8))
    top_n = 20
    top_features = shap_df.head(top_n)
    
    plt.barh(range(len(top_features)), top_features['shap_importance'].values, color='coral')
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Mean |SHAP Value|', fontsize=12)
    plt.title(f'Top {top_n} Features by SHAP Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    top_features_path = output_dir / "shap_top_features.png"
    plt.savefig(top_features_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Top features plot guardado en: {top_features_path}")
    
    return shap_df, shap_values


def create_combined_importance_comparison(builtin_df, shap_df, output_dir: Path):
    """
    🔥 NUEVO: Crea una comparación combinada de importancias
    """
    
    print("\n" + "=" * 80)
    print("3. COMPARACIÓN DE IMPORTANCIAS")
    print("=" * 80)
    
    # Merge de built-in (gain) con SHAP
    if builtin_df is not None and not builtin_df.empty:
        # Tomar solo gain como representativo de built-in
        builtin_gain = builtin_df[['feature_name', 'importance']].copy()
        builtin_gain.columns = ['feature', 'builtin_gain']
        
        # Normalizar ambas importancias a [0, 1]
        builtin_gain['builtin_gain_norm'] = (
            builtin_gain['builtin_gain'] / builtin_gain['builtin_gain'].max()
        )
        shap_df['shap_importance_norm'] = (
            shap_df['shap_importance'] / shap_df['shap_importance'].max()
        )
        
        # Merge
        combined = shap_df.merge(builtin_gain, on='feature', how='left')
        combined['builtin_gain_norm'] = combined['builtin_gain_norm'].fillna(0)
        
        # Calcular importancia promedio
        combined['avg_importance'] = (
            combined['shap_importance_norm'] + combined['builtin_gain_norm']
        ) / 2
        
        combined = combined.sort_values('avg_importance', ascending=False)
        
        # Plot comparación
        fig, axes = plt.subplots(1, 2, figsize=(18, 10))
        
        top_n = 20
        top_combined = combined.head(top_n)
        
        # Plot 1: Comparación lado a lado
        x = np.arange(len(top_combined))
        width = 0.35
        
        axes[0].barh(x - width/2, top_combined['shap_importance_norm'], 
                    width, label='SHAP', color='coral')
        axes[0].barh(x + width/2, top_combined['builtin_gain_norm'], 
                    width, label='Built-in (Gain)', color='steelblue')
        
        axes[0].set_yticks(x)
        axes[0].set_yticklabels(top_combined['feature'].values)
        axes[0].invert_yaxis()
        axes[0].set_xlabel('Normalized Importance', fontsize=12)
        axes[0].set_title(f'Top {top_n} Features: SHAP vs Built-in', 
                         fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(axis='x', alpha=0.3)
        
        # Plot 2: Scatter plot correlación
        valid_rows = combined.dropna(subset=['builtin_gain_norm'])
        
        axes[1].scatter(valid_rows['builtin_gain_norm'], 
                       valid_rows['shap_importance_norm'],
                       alpha=0.6, s=50, color='purple')
        
        # Añadir línea de tendencia
        z = np.polyfit(valid_rows['builtin_gain_norm'], 
                      valid_rows['shap_importance_norm'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, 1, 100)
        axes[1].plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
        
        # Calcular correlación
        correlation = valid_rows['builtin_gain_norm'].corr(
            valid_rows['shap_importance_norm']
        )
        
        axes[1].set_xlabel('Built-in Importance (normalized)', fontsize=12)
        axes[1].set_ylabel('SHAP Importance (normalized)', fontsize=12)
        axes[1].set_title(f'Correlation: SHAP vs Built-in (r={correlation:.3f})',
                         fontsize=14, fontweight='bold')
        axes[1].grid(alpha=0.3)
        axes[1].set_xlim(-0.05, 1.05)
        axes[1].set_ylim(-0.05, 1.05)
        
        plt.tight_layout()
        comparison_path = output_dir / "importance_comparison.png"
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Comparación guardada en: {comparison_path}")
        
        # Guardar CSV combinado
        combined_path = output_dir / "combined_importance.csv"
        combined.to_csv(combined_path, index=False)
        print(f"✅ Importancias combinadas guardadas en: {combined_path}")
        
        print(f"\n📊 Correlación entre métodos: {correlation:.3f}")
        print(f"📊 Top 10 features por importancia combinada:")
        for i, row in combined.head(10).iterrows():
            print(f"   {row['feature'][:50]}: {row['avg_importance']:.4f}")
        
        return combined
    
    else:
        print("⚠️  No hay datos de built-in importance para comparar")
        return None


def main(config_path: str = "configs/train.yaml"):
    """Función principal"""
    
    output_dir = Path("outputs/feature_importance")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Cargar modelo y datos
    clf, X_train_proc, X_test_proc, config = load_model_and_data(config_path)
    is_binary = config.get("is_binary", True)  # 🔥 NUEVO
    
    # 2. Built-in importance
    builtin_df = analyze_builtin_importance(clf, output_dir)
    
    # 3. SHAP importance
    shap_df, shap_values = analyze_shap_importance(
        clf, X_test_proc, output_dir, 
        is_binary=is_binary,  # 🔥 NUEVO
        sample_size=10000
    )
    
    # 🔥 NUEVO: 4. Comparación combinada
    combined_df = create_combined_importance_comparison(builtin_df, shap_df, output_dir)
    
    # Resumen final
    print("\n" + "=" * 80)
    print("✅ ANÁLISIS COMPLETADO")
    print("=" * 80)
    print(f"\nArchivos generados en: {output_dir}")
    print("\nBuilt-in Importance:")
    print("  - builtin_importance_comparison.png")
    print("  - importance_weight.csv")
    print("  - importance_gain.csv")
    print("  - importance_cover.csv")
    print("\nSHAP Analysis:")
    print("  - shap_summary_plot.png")
    print("  - shap_bar_plot.png")
    print("  - shap_top_features.png")
    print("  - shap_importance.csv")
    
    if is_binary:
        print("\n  (Para clasificación binaria)")
    else:
        print("\n  (Para clasificación multiclase)")
        print("  - shap_importance_class_*.csv (por clase)")
    
    print("\nComparación:")
    print("  - importance_comparison.png")
    print("  - combined_importance.csv")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Análisis de importancia de features')
    parser.add_argument('--config', type=str, default='configs/train.yaml',
                       help='Path al archivo de configuración')
    
    args = parser.parse_args()
    main(args.config)