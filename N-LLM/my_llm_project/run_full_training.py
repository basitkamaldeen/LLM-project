import subprocess
import sys
import os

# ------------------------------------------
# PATHS (edit only if your folder names change)
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_SCRIPT = os.path.join(BASE_DIR, "training", "scripts", "train_tokenizer.py")
MODEL_SCRIPT = os.path.join(BASE_DIR, "training", "scripts", "train_model.py")

def run_script(path):
    print(f"\n===== Running {path} =====")
    try:
        subprocess.run([sys.executable, path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running {path}: {e}")
        return False
    print(f"===== Finished {path} =====\n")
    return True


def main():
    print("\n=== FULL TRAINING PIPELINE STARTED ===\n")

    # 1. Train tokenizer
    if not run_script(TOKENIZER_SCRIPT):
        return

    # 2. Train model
    if not run_script(MODEL_SCRIPT):
        return

    print("\n=== FULL TRAINING COMPLETED SUCCESSFULLY ===\n")


if __name__ == "__main__":
    main()
