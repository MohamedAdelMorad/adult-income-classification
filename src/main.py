"""
Run the whole project from the command line, in the required order.

    python src/main.py            # steps 1 to 6
    python src/main.py --gui      # start the browser interface instead
"""
import sys, os, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import step1_load, step2_visualize_raw, step3_preprocess, step4_visualize_clean
import step5_model, step6_evaluate
import config


def main():
    if "--gui" in sys.argv:
        subprocess.run([sys.executable, os.path.join(config.PROJECT_DIR, "gui", "app.py")])
        return
    step1_load.run()
    step2_visualize_raw.run()
    step3_preprocess.run()
    step4_visualize_clean.run()
    step5_model.run()
    step6_evaluate.run()
    print("\nAll six steps finished. Open the interface with:  python gui/app.py")


if __name__ == "__main__":
    main()
