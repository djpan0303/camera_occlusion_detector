"""
Classical ML approach: HOG feature extraction + SVM classifier.

This is the simplest method — no GPU required, very fast inference.
Good baseline to compare against the deep learning approaches.

Usage:
    python train_ml.py --data_dir ../data --output ../models/ml_svm.pkl

The output is a pickled sklearn pipeline that can be loaded in C++ via
OpenCV's ml module, or used directly in Python.
"""

import argparse
import pickle
from pathlib import Path
import json

import cv2
import numpy as np
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from skimage.feature import local_binary_pattern


# ---------------------------------------------------------------------------
# Feature extractors
# ---------------------------------------------------------------------------


class HOGFeatureExtractor:
    """Extract HOG (Histogram of Oriented Gradients) features."""

    def __init__(
        self,
        win_size=(64, 128),
        block_size=(16, 16),
        block_stride=(8, 8),
        cell_size=(8, 8),
        nbins=9,
    ):
        self.win_size = win_size
        self.hog = cv2.HOGDescriptor(
            win_size, block_size, block_stride, cell_size, nbins
        )

    def extract(self, img: np.ndarray) -> np.ndarray:
        img = cv2.resize(img, self.win_size)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.hog.compute(img).flatten()


class LBPFeatureExtractor:
    """Extract Local Binary Pattern features (texture descriptor)."""

    def __init__(self, radius=3, n_points=24):
        self.radius = radius
        self.n_points = n_points

    def extract(self, img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (128, 128))
        lbp = local_binary_pattern(img, self.n_points, self.radius, method="uniform")
        hist, _ = np.histogram(
            lbp.ravel(), bins=np.arange(0, self.n_points + 3), density=True
        )
        return hist.astype(np.float32)


class ColorHistogramExtractor:
    """Extract color histogram features (useful for green screen / solid color detection)."""

    def __init__(self, bins_per_channel=32):
        self.bins = bins_per_channel

    def extract(self, img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (128, 128))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        features = []
        for ch in range(3):
            hist = cv2.calcHist([hsv], [ch], None, [self.bins], [0, 256])
            features.append(hist.flatten())
        return np.concatenate(features).astype(np.float32)


class CombinedFeatureExtractor:
    """Combine multiple feature extractors into one feature vector."""

    def __init__(self):
        self.hog_ext = HOGFeatureExtractor()
        self.lbp_ext = LBPFeatureExtractor()
        self.color_ext = ColorHistogramExtractor()

    def extract(self, img: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                self.hog_ext.extract(img),
                self.lbp_ext.extract(img),
                self.color_ext.extract(img),
            ]
        ).astype(np.float32)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_dataset(data_dir: str) -> tuple:
    """Load images and labels from data/normal/ and data/occluded/."""
    X, y = [], []
    data_root = Path(data_dir)

    for label, class_name in enumerate(["normal", "occluded"]):
        class_dir = data_root / class_name
        if not class_dir.exists():
            print(f"WARNING: {class_dir} not found, skipping.")
            continue
        for img_path in tqdm(sorted(class_dir.glob("*")), desc=f"Loading {class_name}"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            X.append(img)  # keep raw for feature extraction
            y.append(label)

    print(f"Loaded {len(X)} images: {y.count(0)} normal, {y.count(1)} occluded")
    return X, np.array(y)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_svm(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """Train an SVM with RBF kernel."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    return pipe


def export_cpp_svm_bundle(
    X: np.ndarray,
    y: np.ndarray,
    feature_type: str,
    output_prefix: Path,
    threshold: float = 0.5,
) -> None:
    """Export a C++-loadable bundle: OpenCV SVM XML + scaler/meta files.

    Files generated:
        - <prefix>.xml              (OpenCV SVM model)
        - <prefix>_scaler.yml       (mean/std for StandardScaler)
        - <prefix>_meta.json        (feature info)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    y_i32 = y.astype(np.int32).reshape(-1, 1)

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(1.0)

    # Match sklearn gamma='scale': 1 / (n_features * X.var())
    var_all = float(np.var(X_scaled))
    if var_all <= 1e-12:
        var_all = 1.0
    gamma = 1.0 / float(X_scaled.shape[1] * var_all)
    svm.setGamma(gamma)

    # Match sklearn class_weight='balanced'
    n_total = float(len(y_i32))
    n_classes = 2.0
    n_normal = float(max(np.sum(y_i32 == 0), 1))
    n_occluded = float(max(np.sum(y_i32 == 1), 1))
    w_normal = n_total / (n_classes * n_normal)
    w_occluded = n_total / (n_classes * n_occluded)
    class_weights = np.array([[w_normal], [w_occluded]], dtype=np.float32)
    svm.setClassWeights(class_weights)

    svm.setTermCriteria(
        (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6)
    )
    svm.train(X_scaled, cv2.ml.ROW_SAMPLE, y_i32)

    model_path = output_prefix.with_suffix(".xml")
    scaler_path = output_prefix.parent / f"{output_prefix.stem}_scaler.yml"
    meta_path = output_prefix.parent / f"{output_prefix.stem}_meta.json"

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    svm.save(str(model_path))
    fs = cv2.FileStorage(str(scaler_path), cv2.FILE_STORAGE_WRITE)
    fs.write("mean", scaler.mean_.astype(np.float32).reshape(1, -1))
    fs.write("scale", scaler.scale_.astype(np.float32).reshape(1, -1))
    fs.release()
    meta = {
        "feature_type": feature_type,
        "feature_dim": int(X.shape[1]),
        "threshold": float(threshold),
        "labels": {"normal": 0, "occluded": 1},
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"C++ bundle exported:\n  - {model_path}\n  - {scaler_path}\n  - {meta_path}")


def export_cpp_single_bundle(
    X: np.ndarray,
    y: np.ndarray,
    feature_type: str,
    output_path: Path,
    threshold: float = 0.5,
) -> None:
    """Export a single-file C++ bundle (.ocm).

    The file contains:
        - svm_xml_text: serialized OpenCV SVM XML text
        - mean/scale: StandardScaler parameters
        - feature_type/feature_dim/threshold metadata
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    y_i32 = y.astype(np.int32).reshape(-1, 1)

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(1.0)

    var_all = float(np.var(X_scaled))
    if var_all <= 1e-12:
        var_all = 1.0
    gamma = 1.0 / float(X_scaled.shape[1] * var_all)
    svm.setGamma(gamma)

    n_total = float(len(y_i32))
    n_classes = 2.0
    n_normal = float(max(np.sum(y_i32 == 0), 1))
    n_occluded = float(max(np.sum(y_i32 == 1), 1))
    w_normal = n_total / (n_classes * n_normal)
    w_occluded = n_total / (n_classes * n_occluded)
    class_weights = np.array([[w_normal], [w_occluded]], dtype=np.float32)
    svm.setClassWeights(class_weights)

    svm.setTermCriteria(
        (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6)
    )
    svm.train(X_scaled, cv2.ml.ROW_SAMPLE, y_i32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_xml = output_path.parent / f".{output_path.stem}_tmp.xml"
    svm.save(str(tmp_xml))
    with open(tmp_xml, "r", encoding="utf-8") as f:
        svm_xml_text = f.read()
    tmp_xml.unlink(missing_ok=True)

    mean = scaler.mean_.astype(np.float32).reshape(-1)
    scale = scaler.scale_.astype(np.float32).reshape(-1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("OCCLUSION_ML_BUNDLE_V1\n")
        f.write(f"feature_type {feature_type}\n")
        f.write(f"feature_dim {int(X.shape[1])}\n")
        f.write(f"threshold {float(threshold)}\n")
        f.write(f"mean_count {mean.size}\n")
        f.write("mean_values " + " ".join(map(str, mean.tolist())) + "\n")
        f.write(f"scale_count {scale.size}\n")
        f.write("scale_values " + " ".join(map(str, scale.tolist())) + "\n")
        xml_bytes = svm_xml_text.encode("utf-8")
        f.write(f"svm_xml_size {len(xml_bytes)}\n")
        f.write("svm_xml\n")
        f.write(svm_xml_text)

    print(f"C++ single-file bundle exported: {output_path}")


def train_rf(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """Train a Random Forest."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    return pipe


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Train classical ML occlusion detector"
    )
    parser.add_argument("--data_dir", default="../data", help="Path to data/ directory")
    parser.add_argument(
        "--output", default="../models/ml_model.pkl", help="Output model path"
    )
    parser.add_argument(
        "--model",
        choices=["svm", "rf"],
        default="svm",
        help="Model type: svm or rf (random forest)",
    )
    parser.add_argument(
        "--feature",
        choices=["combined", "hog", "lbp", "color"],
        default="combined",
        help="Feature extractor to use",
    )
    parser.add_argument(
        "--export_cpp_prefix",
        default="",
        help="If set, export C++ bundle (OpenCV SVM) to this prefix path, e.g. ../models/ml_svm_cpp",
    )
    parser.add_argument(
        "--export_cpp_single",
        default="",
        help="If set, export single-file C++ bundle (.ocm), e.g. ../models/ml_svm_combined.ocm",
    )
    args = parser.parse_args()

    # 1. Load data
    X_raw, y = load_dataset(args.data_dir)
    if len(X_raw) == 0:
        raise RuntimeError(
            "No data found. Place images in data/normal/ and data/occluded/"
        )

    # 2. Feature extraction
    extractors = {
        "combined": CombinedFeatureExtractor(),
        "hog": HOGFeatureExtractor(),
        "lbp": LBPFeatureExtractor(),
        "color": ColorHistogramExtractor(),
    }
    extractor = extractors[args.feature]

    print(f"Extracting features using: {args.feature} ...")
    X = np.array([extractor.extract(img) for img in tqdm(X_raw)])
    print(f"Feature shape: {X.shape}")

    # 3. Train/test split (stratified to keep class balance in both sets)
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Train
    print(f"Training {args.model.upper()} ...")
    if args.model == "svm":
        pipe = train_svm(X_train, y_train)
    else:
        pipe = train_rf(X_train, y_train)

    # 5. Evaluate
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["normal", "occluded"]))
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # 6. Refit on full data for deployment
    print("\nRefitting final model on full dataset for deployment ...")
    if args.model == "svm":
        final_pipe = train_svm(X, y)
    else:
        final_pipe = train_rf(X, y)

    # 7. Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_data = {
        "pipeline": final_pipe,
        "feature_type": args.feature,
        "model_type": args.model,
        "feature_dim": X.shape[1],
    }
    with open(output_path, "wb") as f:
        pickle.dump(model_data, f)
    print(f"\nModel saved to: {output_path}")

    # 8. Optional C++ export
    if args.export_cpp_prefix:
        export_cpp_svm_bundle(
            X,
            y,
            feature_type=args.feature,
            output_prefix=Path(args.export_cpp_prefix),
            threshold=0.5,
        )

    if args.export_cpp_single:
        export_cpp_single_bundle(
            X,
            y,
            feature_type=args.feature,
            output_path=Path(args.export_cpp_single),
            threshold=0.5,
        )


if __name__ == "__main__":
    main()
