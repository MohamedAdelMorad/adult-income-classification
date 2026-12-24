"""
Step 2 - Initial data visualisation (before any preprocessing).

The figures are written to figures/ and are the evidence used to choose the
cleaning plan in step 3.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, ml_core


def run():
    print("=" * 72)
    print("STEP 2 - INITIAL VISUALISATION OF THE ORIGINAL DATASET")
    print("=" * 72)
    df = ml_core.load_raw()
    figs = ml_core.raw_figures(df)
    for f in figs:
        print(f"  saved figures/{f['file']}  -  {f['caption']}")
    print("\nWhat the figures show")
    print("  * the classes are unbalanced: 76% <=50K against 24% >50K")
    print("  * missing values do not appear as NaN, they are stored as '?'")
    print("  * every text cell carries a leading space")
    print("  * capital-gain is zero for 91.7% of records and reaches 99,999")
    print("  * hours-per-week spikes at 40 and at 99")
    print("  * education and education-num carry the same information twice")
    return figs


if __name__ == "__main__":
    run()
