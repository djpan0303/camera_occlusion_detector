"""
Verify whether images pass the trained SVM occlusion detector (scheme-1).

Usage:
    python verify.py <image_path> [<image_path> ...]
    python verify.py data/normal/*.png
    python verify.py data/normal/ data/occluded/
"""

import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

# Import the feature extractor from the training module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ml import CombinedFeatureExtractor


def load_model(model_path: str = None):
    if model_path is None:
        model_path = (
            Path(__file__).resolve().parent.parent / "models" / "ml_svm_combined.pkl"
        )
    return pickle.load(open(model_path, "rb"))


def verify_image(image_path: str, model_data: dict = None):
    """Return (prob, prediction) for a single image."""
    if model_data is None:
        model_data = load_model()

    pipe = model_data["pipeline"]
    ext = CombinedFeatureExtractor()

    img = cv2.imread(image_path)
    if img is None:
        return None, f"Cannot read: {image_path}"

    feat = ext.extract(img).reshape(1, -1)
    prob = pipe.predict_proba(feat)[0, 1]
    pred = "occluded" if prob > 0.5 else "normal"
    return prob, pred


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    model_data = load_model()

    # Collect image paths (expand directories)
    paths = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(p.glob("*")))
        else:
            paths.append(p)

    paths = [p for p in paths if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]

    if not paths:
        print("No image files found.")
        sys.exit(0)

    print(f"{'File':<60} {'occlusion_prob':>14}  {'prediction':>12}")
    print("-" * 88)
    passed, failed = 0, 0
    for p in paths:
        prob, pred = verify_image(str(p), model_data)
        if prob is None:
            print(f"{str(p):<60}  {'ERROR':>14}  {pred:>12}")
            continue
        tag = "PASS" if pred == "normal" else "FAIL"
        print(f"{str(p):<60}  {prob:>14.4f}  {pred:>12} [{tag}]")
        if pred == "normal":
            passed += 1
        else:
            failed += 1

    print("-" * 88)
    print(f"Total: {len(paths)}  Passed: {passed}  Failed: {failed}")


if __name__ == "__main__":
    main()
