"""
Step 4 - Visualisation after preprocessing.

Repeats the step-2 analysis on the cleaned dataset so the change is visible.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import config, ml_core


def run():
    print("=" * 72)
    print("STEP 4 - VISUALISATION AFTER PREPROCESSING")
    print("=" * 72)
    raw = ml_core.load_raw()
    clean = pd.read_csv(config.CLEAN_CSV)
    figs = ml_core.clean_figures(raw, clean)
    for f in figs:
        print(f"  saved figures/{f['file']}  -  {f['caption']}")
    print("\nWhat changed")
    print(f"  * unresolved cells: {ml_core.audit_raw(raw)['hidden_missing_total']:,} -> 0")
    print(f"  * duplicate records removed: {ml_core.audit_raw(raw)['duplicates']}")
    print(f"  * identical feature vectors kept: {int(clean.drop(columns=[config.TARGET]).duplicated().sum()):,} "
          "(different people with the same demographics)")
    print(f"  * columns         : {raw.shape[1]} -> {clean.shape[1]} (redundant columns dropped, features added)")
    print("  * education levels are now ordered and unique")
    print("  * the class imbalance is unchanged, so it is handled inside the model")
    return figs


if __name__ == "__main__":
    run()
