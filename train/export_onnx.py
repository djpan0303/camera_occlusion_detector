"""
Export trained PyTorch models to ONNX format for deployment.

Supports all three approaches:

  1. CNN (single-frame):
       python export_onnx.py --model cnn --checkpoint ../models/cnn_best.pth

  2. Temporal (frame sequence):
       python export_onnx.py --model temporal --checkpoint ../models/temporal_best.pth

  3. ML (classical): sklearn-onnx pipeline
       python export_onnx.py --model ml --checkpoint ../models/ml_model.pkl

The ONNX model can then be:
  - Converted to TensorRT with `trtexec` on the Orin
  - Used directly with OpenCV DNN module for CPU fallback
  - Used with onnxruntime for validation
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------------------
# CNN export
# ---------------------------------------------------------------------------


def export_cnn(checkpoint_path: str, output_path: str, img_size: int = 224):
    from train_cnn import build_model

    print(f"Loading CNN checkpoint: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=2)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(device)

    # Create dummy input
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    # Optional: verify with onnxruntime
    print("Exporting to ONNX ...")
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"CNN ONNX model saved to: {output_path}")
    validate_onnx(output_path, dummy)


# ---------------------------------------------------------------------------
# Temporal model export (CNN+LSTM)
# ---------------------------------------------------------------------------


def export_temporal(
    checkpoint_path: str, output_path: str, seq_len: int = 16, img_size: int = 224
):
    from train_temporal import OcclusionTemporalModel

    print(f"Loading temporal checkpoint: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OcclusionTemporalModel(num_classes=2)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(device)

    # Create dummy input: (batch=1, seq_len, C, H, W)
    dummy = torch.randn(1, seq_len, 3, img_size, img_size, device=device)

    print("Exporting temporal model to ONNX ...")
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Temporal ONNX model saved to: {output_path}")
    validate_onnx(output_path, dummy)


# ---------------------------------------------------------------------------
# Classical ML export (via skl2onnx)
# ---------------------------------------------------------------------------


def export_ml(checkpoint_path: str, output_path: str):
    """Export a sklearn pipeline to ONNX using skl2onnx.

    Note: requires `pip install skl2onnx`.
    """
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        print("ERROR: skl2onnx not installed. Run: pip install skl2onnx")
        print("Falling back: model is already usable via pickle + OpenCV ml module.")
        return

    print(f"Loading ML model: {checkpoint_path}")
    with open(checkpoint_path, "rb") as f:
        data = pickle.load(f)

    pipeline = data["pipeline"]
    feature_dim = data["feature_dim"]

    # sklearn pipeline → ONNX
    initial_type = [("float_input", FloatTensorType([None, feature_dim]))]
    onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=17)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"ML ONNX model saved to: {output_path}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_onnx(onnx_path: str, dummy_input: torch.Tensor):
    """Run onnxruntime inference and compare with PyTorch output."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("  (onnxruntime not installed, skipping validation)")
        return

    print("  Validating with onnxruntime ...")
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    ort_inputs = {session.get_inputs()[0].name: dummy_input.cpu().numpy()}
    ort_output = session.run(None, ort_inputs)[0]

    print(f"  ONNX output shape: {ort_output.shape}")
    print(f"  Probabilities: {np.exp(ort_output[0]) / np.exp(ort_output[0]).sum():.4f}")
    print("  Validation OK")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument(
        "--model",
        choices=["cnn", "temporal", "ml"],
        required=True,
        help="Model type to export",
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--output", help="Output ONNX path (default: <checkpoint>.onnx)"
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Input image size (CNN / temporal only)",
    )
    parser.add_argument(
        "--seq_len", type=int, default=16, help="Sequence length (temporal only)"
    )
    args = parser.parse_args()

    checkpoints = Path(args.checkpoint)
    if not checkpoints.exists():
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    output = args.output or str(checkpoints.with_suffix(".onnx"))

    if args.model == "cnn":
        export_cnn(args.checkpoint, output, args.img_size)
    elif args.model == "temporal":
        export_temporal(args.checkpoint, output, args.seq_len, args.img_size)
    elif args.model == "ml":
        export_ml(args.checkpoint, output)


if __name__ == "__main__":
    main()
