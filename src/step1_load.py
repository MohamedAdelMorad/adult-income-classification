"""
Step 1 - Load the uncleaned dataset.

Reads data/raw/adult_raw.csv exactly as delivered and reports what is wrong with
it. Nothing is changed here: this step only measures the problems.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import config, ml_core


def run():
    print("=" * 72)
    print("STEP 1 - LOAD THE UNCLEANED DATASET")
    print("=" * 72)
    df = ml_core.load_raw()
    print(f"File            : {config.RAW_CSV}")
    print(f"Shape           : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Memory          : {df.memory_usage(deep=True).sum()/1024:.1f} KB")
    print("\nColumn types as pandas reads them:")
    print(df.dtypes.to_string())

    audit = ml_core.audit_raw(df)
    print("\nData-quality findings")
    print(f"  Missing values reported by pandas : {audit['true_na']}")
    print(f"  Missing values hidden as '?'      : {audit['hidden_missing_total']:,}  {audit['hidden_missing']}")
    print(f"  Exact duplicate rows              : {audit['duplicates']}")
    print(f"  Text columns padded with spaces   : {len(audit['padded'])} of "
          f"{df.select_dtypes(include='object').shape[1]}")
    print(f"  Target counts                     : {audit['target_counts']}")
    print("\nFirst rows of the raw file:")
    print(df.head(6).to_string(max_colwidth=18))
    return df, audit


if __name__ == "__main__":
    run()
