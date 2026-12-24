"""
Step 6 - Evaluate and discuss the model results.

Builds the evaluation figures, compares the three models, and measures what
handling the class imbalance does to precision and recall.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import config, ml_core


def run():
    print("=" * 72)
    print("STEP 6 - EVALUATE AND DISCUSS THE MODEL RESULTS")
    print("=" * 72)
    clean = pd.read_csv(config.CLEAN_CSV)
    results = ml_core.train_all(clean)
    figs = ml_core.model_figures(results)
    for f in figs:
        print(f"  saved figures/{f['file']}  -  {f['caption']}")
    effect = ml_core.fig_class_imbalance_effect(clean)
    print(f"  saved figures/fig20_imbalance_effect.png")
    print("\nEffect of class weighting (logistic regression):")
    for k, v in effect.items():
        print(f"  {k:<26} precision {v['precision']:.3f}  recall {v['recall']:.3f}  F1 {v['f1']:.3f}")

    best = results["best_model"]
    m = results["models"][best]
    print(f"\nChosen model: {best}")
    print(f"  accuracy {m['accuracy']:.3f}, precision {m['precision']:.3f}, "
          f"recall {m['recall']:.3f}, F1 {m['f1']:.3f}, ROC-AUC {m['roc_auc']:.3f}")
    print("\nDiscussion")
    print("  * Accuracy alone is misleading on a 76/24 split: predicting <=50K for")
    print("    everybody already scores 0.76, so the F1 and the recall of the >50K class")
    print("    are the numbers that matter.")
    print("  * The gap between precision and recall on >50K is the cost of the imbalance;")
    print("    class_weight='balanced' trades precision for recall.")
    print("  * The random forest wins on F1 because the strongest signals (marital status,")
    print("    capital gains, education) interact non-linearly.")
    with open(config.RESULTS_JSON) as f:
        payload = json.load(f)
    payload["imbalance_effect"] = effect
    with open(config.RESULTS_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    return results, effect


if __name__ == "__main__":
    run()
