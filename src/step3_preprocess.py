"""
Step 3 - Data preprocessing and cleaning.

Applies the cleaning plan chosen from step 2 and writes data/clean/adult_clean.csv.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, ml_core


def run():
    print("=" * 72)
    print("STEP 3 - DATA PREPROCESSING AND CLEANING")
    print("=" * 72)
    raw = ml_core.load_raw()
    clean, log = ml_core.clean_data(raw)
    for e in log:
        print(f"[{e['step']}] {e['action']}")
        print(f"     rows {e['rows_before']:,} -> {e['rows_after']:,}   {e['detail']}")
    clean.to_csv(config.CLEAN_CSV, index=False)
    print(f"\nCleaned dataset written to {config.CLEAN_CSV}")
    print(f"Final shape: {clean.shape[0]:,} rows x {clean.shape[1]} columns")
    print("\nRemaining missing cells:", int(clean.isna().sum().sum()))
    return clean, log


if __name__ == "__main__":
    run()
