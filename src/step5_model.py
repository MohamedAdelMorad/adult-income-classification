"""
Step 5 - Apply the machine learning models.

Trains three classifiers on the cleaned data with an 80/20 stratified split and
saves every metric to report/results.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import config, ml_core


def run(save=True):
    print("=" * 72)
    print("STEP 5 - APPLY THE MACHINE LEARNING MODELS")
    print("=" * 72)
    clean = pd.read_csv(config.CLEAN_CSV)
    results = ml_core.train_all(clean)
    print(f"Training rows: {results['n_train']:,}   Test rows: {results['n_test']:,}")
    print(f"\n{'Model':<22}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'AUC':>7}{'sec':>7}")
    for name, m in results["models"].items():
        print(f"{name:<22}{m['accuracy']:>7.3f}{m['precision']:>7.3f}{m['recall']:>7.3f}"
              f"{m['f1']:>7.3f}{m['roc_auc']:>7.3f}{m['train_seconds']:>7.1f}")
    print(f"\nBest model by F1: {results['best_model']}")
    print("\nTop Random Forest features:")
    for name, imp in ml_core.feature_importance(results):
        print(f"  {name:<40}{imp:.4f}")
    if save:
        payload = {k: v for k, v in results.items() if k != "fitted"}
        payload["confusion"] = {n: results["fitted"][n]["cm"] for n in results["fitted"]}
        payload["classification_report"] = {n: results["fitted"][n]["report"] for n in results["fitted"]}
        payload["feature_importance"] = ml_core.feature_importance(results)
        with open(config.RESULTS_JSON, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nResults written to {config.RESULTS_JSON}")
    return results


if __name__ == "__main__":
    run()
