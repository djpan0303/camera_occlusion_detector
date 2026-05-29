#!/usr/bin/env python3
"""Real-time occlusion detection from a ROS2 camera topic."""

import os
import sys
import time
import pickle
import importlib
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

# Import the feature extractor from the training module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ml import CombinedFeatureExtractor

_MSG_CLASS_CACHE = {}


def _import_msg_class(topic_type):
    parts = topic_type.split("/")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid topic_type '{topic_type}'. Expected 'package/msg/Type'"
        )
    if topic_type in _MSG_CLASS_CACHE:
        return _MSG_CLASS_CACHE[topic_type]
    pkg, _, name = parts
    module = importlib.import_module(f"{pkg}.msg")
    cls = getattr(module, name)
    _MSG_CLASS_CACHE[topic_type] = cls
    return cls


def _discover_topic_type(node, topic_name):
    """Query the ROS2 graph to find the message type of *topic_name*.

    Accepts shm_msgs/msg/Image* and sensor_msgs/msg/Image.
    """
    for _ in range(50):
        topics = node.get_topic_names_and_types()
        for name, types in topics:
            if name == topic_name:
                for t in types:
                    if t.startswith("shm_msgs/msg/Image") or t == "sensor_msgs/msg/Image":
                        return t
        rclpy.spin_once(node, timeout_sec=0.02)

    raise RuntimeError(
        f"Could not discover an Image type for topic '{topic_name}'. "
        f"Available topics: {[n for n, _ in topics]}"
    )


def _extract_string(field):
    """Extract a Python str from a shm_msgs/String field."""
    raw = field.data
    if isinstance(raw, bytes):
        return raw[: field.size].decode("utf-8")
    return "".join(chr(b) for b in raw[: field.size])


def _msg_to_cv2(msg):
    """Convert a shm_msgs Image1m / Image2m message to an OpenCV BGR numpy array."""
    encoding = _extract_string(msg.encoding)
    enc = encoding.lower()

    if enc.startswith("mono") or enc.startswith("8uc1"):
        channels = 1
    elif enc.startswith("bgra") or enc.startswith("rgba"):
        channels = 4
    elif any(enc.startswith(p) for p in ("bgr", "rgb")):
        channels = 3
    elif "yuv" in enc:
        channels = 2
    else:
        channels = 1

    data_len = msg.step * msg.height
    raw = np.asarray(msg.data[:data_len], dtype=np.uint8)
    if not raw.flags["C_CONTIGUOUS"]:
        raw = np.ascontiguousarray(raw)

    rows = raw.reshape((msg.height, msg.step))
    pixel_bytes = msg.width * channels
    rows = rows[:, :pixel_bytes]

    if channels == 1:
        img = rows
    else:
        img = rows.reshape((msg.height, msg.width, channels))

    if enc.startswith("rgb"):
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif enc.startswith("bgra"):
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif enc.startswith("rgba"):
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif enc.startswith("yuv422_yuy2") or enc.startswith("yuyv"):
        img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)
    elif enc.startswith("yuv") or enc.startswith("uyvy"):
        img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_UYVY)

    return img


def _sensor_msgs_to_cv2(msg, debug=False):
    """Convert a standard sensor_msgs/Image to an OpenCV BGR numpy array."""
    encoding = msg.encoding.lower()

    if encoding in ("mono8", "8uc1"):
        channels = 1
    elif "bgra" in encoding or "rgba" in encoding:
        channels = 4
    elif any(p in encoding for p in ("bgr", "rgb")):
        channels = 3
    elif "yuv" in encoding:
        channels = 2
    else:
        channels = 1

    # np.asarray handles list, array.array, and bytes — safer than np.frombuffer
    raw = np.asarray(msg.data, dtype=np.uint8)

    expected_bytes = msg.step * msg.height
    if len(raw) < expected_bytes:
        # data is shorter than expected; pad with zeros
        raw = np.pad(raw, (0, expected_bytes - len(raw)))
    elif len(raw) > expected_bytes:
        raw = raw[:expected_bytes]

    rows = raw.reshape((msg.height, msg.step))
    pixel_bytes = msg.width * channels
    rows = rows[:, :pixel_bytes]

    if channels == 1:
        img = rows
    else:
        img = rows.reshape((msg.height, msg.width, channels))

    if encoding.startswith("rgb"):
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif encoding.startswith("bgra"):
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif encoding.startswith("rgba"):
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif "yuv422_yuy2" in encoding or encoding == "yuyv":
        img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)
    elif "yuv" in encoding or "uyvy" in encoding:
        img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_UYVY)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if debug:
        print(f"[DEBUG] encoding={msg.encoding} shape={img.shape} "
              f"dtype={img.dtype} range=[{img.min()},{img.max()}] "
              f"mean={img.mean():.1f}")

    return img


def _find_corner_seed(mask: np.ndarray, corner_name: str, search_ratio: float = 0.1):
    h, w = mask.shape[:2]
    sw = max(8, int(w * search_ratio))
    sh = max(8, int(h * search_ratio))

    if corner_name == "top_left":
        roi = mask[0:sh, 0:sw]
        offset_x, offset_y = 0, 0
    elif corner_name == "top_right":
        roi = mask[0:sh, w - sw : w]
        offset_x, offset_y = w - sw, 0
    elif corner_name == "bottom_left":
        roi = mask[h - sh : h, 0:sw]
        offset_x, offset_y = 0, h - sh
    else:
        roi = mask[h - sh : h, w - sw : w]
        offset_x, offset_y = w - sw, h - sh

    points = cv2.findNonZero(roi)
    if points is None:
        return None

    pt = points[0][0]
    return int(pt[0] + offset_x), int(pt[1] + offset_y)


def _extract_corner_connected_mask(binary_black_mask: np.ndarray) -> np.ndarray:
    h, w = binary_black_mask.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    corner_names = ["top_left", "top_right", "bottom_left", "bottom_right"]

    for name in corner_names:
        seed = _find_corner_seed(binary_black_mask, name)
        if seed is None:
            continue

        flood_img = binary_black_mask.copy()
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood_img, flood_mask, seed, 128)
        out[flood_img == 128] = 255

    return out


def _detect_fisheye_black_corners_from_image(
    img: np.ndarray, threshold: int = 30
) -> dict:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, raw_black_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    raw_black_mask = cv2.morphologyEx(raw_black_mask, cv2.MORPH_CLOSE, kernel)
    raw_black_mask = cv2.morphologyEx(raw_black_mask, cv2.MORPH_OPEN, kernel)
    black_mask = _extract_corner_connected_mask(raw_black_mask)

    margin = min(h, w) // 3
    corners = {
        "top_left": (0, 0, margin, margin),
        "top_right": (w - margin, 0, w, margin),
        "bottom_left": (0, h - margin, margin, h),
        "bottom_right": (w - margin, h - margin, w, h),
    }

    result = {
        "image_size": (w, h),
        "black_mask": black_mask,
        "corners": {},
    }

    for name, (x1, y1, x2, y2) in corners.items():
        corner_region = black_mask[y1:y2, x1:x2]
        black_pixels = cv2.countNonZero(corner_region)
        total_pixels = max((x2 - x1) * (y2 - y1), 1)
        coverage_ratio = black_pixels / total_pixels
        result["corners"][name] = {
            "roi": (x1, y1, x2, y2),
            "black_pixels": black_pixels,
            "coverage_ratio": coverage_ratio,
        }

    return result


def crop_fisheye_center(image: np.ndarray, corners_result: dict = None) -> np.ndarray:
    if image is None:
        raise ValueError("输入图像不能为空")

    h, w = image.shape[:2]
    if corners_result is None:
        corners_result = _detect_fisheye_black_corners_from_image(image)

    if corners_result is not None and "black_mask" in corners_result:
        black_mask = corners_result["black_mask"].astype(np.uint8)
        if cv2.countNonZero(black_mask) > 0:
            corner_bounds = {}
            corner_names = ["top_left", "top_right", "bottom_left", "bottom_right"]
            for name in corner_names:
                seed = _find_corner_seed(black_mask, name)
                if seed is None:
                    continue

                flood_img = black_mask.copy()
                flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
                cv2.floodFill(flood_img, flood_mask, seed, 128)
                comp = np.zeros_like(black_mask)
                comp[flood_img == 128] = 255
                coords = cv2.findNonZero(comp)
                if coords is None:
                    continue
                x, y, cw, ch = cv2.boundingRect(coords)
                corner_bounds[name] = (x, y, cw, ch)

            if len(corner_bounds) >= 2:
                left_candidates, right_candidates = [], []
                top_candidates, bottom_candidates = [], []

                if "top_left" in corner_bounds:
                    x, y, cw, ch = corner_bounds["top_left"]
                    left_candidates.append(x + cw)
                    top_candidates.append(y + ch)
                if "bottom_left" in corner_bounds:
                    x, y, cw, ch = corner_bounds["bottom_left"]
                    left_candidates.append(x + cw)
                    bottom_candidates.append(y)
                if "top_right" in corner_bounds:
                    x, y, cw, ch = corner_bounds["top_right"]
                    right_candidates.append(x)
                    top_candidates.append(y + ch)
                if "bottom_right" in corner_bounds:
                    x, y, cw, ch = corner_bounds["bottom_right"]
                    right_candidates.append(x)
                    bottom_candidates.append(y)

                if (
                    left_candidates
                    and right_candidates
                    and top_candidates
                    and bottom_candidates
                ):
                    crop_x1 = max(left_candidates)
                    crop_x2 = min(right_candidates)
                    crop_y1 = max(top_candidates)
                    crop_y2 = min(bottom_candidates)

                    max_cov = 0.0
                    if "corners" in corners_result and corners_result["corners"]:
                        max_cov = max(
                            v.get("coverage_ratio", 0.0)
                            for v in corners_result["corners"].values()
                        )
                    extra = int(min(h, w) * max_cov * 0.6)

                    crop_x1 = min(max(crop_x1 + extra, 0), w - 1)
                    crop_x2 = max(min(crop_x2 - extra, w), 1)
                    crop_y1 = min(max(crop_y1 + extra, 0), h - 1)
                    crop_y2 = max(min(crop_y2 - extra, h), 1)

                    if (crop_x2 - crop_x1) > w * 0.35 and (
                        crop_y2 - crop_y1
                    ) > h * 0.35:
                        return image[crop_y1:crop_y2, crop_x1:crop_x2]

    margin_ratio = 0.15
    margin_h = int(h * margin_ratio)
    margin_w = int(w * margin_ratio)
    return image[margin_h : h - margin_h, margin_w : w - margin_w]


def detector_camera_occlusion(
    topic_name,
    model_path="models/ml_svm_combined.pkl",
    save_dir="data/verify",
    threshold=0.5,
    cooldown_sec=1.0,
):
    """Continuously monitor a ROS2 camera topic and detect occlusion in real time.

    When occlusion is detected (prob > threshold), prints a warning and saves
    the current frame to *save_dir*.  A cooldown prevents flooding the disk.

    Parameters
    ----------
    topic_name : str
        ROS2 topic name, e.g. ``'/image_raw'``.
    model_path : str
        Path to the trained SVM pickle file.
    save_dir : str
        Directory where occluded frames are saved.
    threshold : float
        Probability above which a frame is considered occluded.
    cooldown_sec : float
        Minimum interval (seconds) between saving consecutive occluded frames.
    """
    # -- resolve model path relative to project root --
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parent.parent / model_path

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model: {model_path}")
    model_data = pickle.load(open(model_path, "rb"))
    pipe = model_data["pipeline"]
    ext = CombinedFeatureExtractor()

    # -- init ROS2 --
    if not rclpy.ok():
        rclpy.init()
    node = Node("occlusion_detector_node")

    topic_type = _discover_topic_type(node, topic_name)
    print(f"Topic '{topic_name}' -> type: {topic_type}")

    is_sensor_msgs = topic_type == "sensor_msgs/msg/Image"
    MsgClass = _import_msg_class(topic_type)

    # shared state between callback and main loop
    latest_img = None
    frame_count = 0
    occluded_count = 0
    first_frame = True

    def callback(msg):
        nonlocal latest_img, frame_count, first_frame
        frame_count += 1
        img = (_sensor_msgs_to_cv2(msg, debug=first_frame)
               if is_sensor_msgs else _msg_to_cv2(msg))
        first_frame = False
        if "fisheye" in topic_name or "mono_chin" in topic_name:
            img = crop_fisheye_center(img)
        latest_img = img

    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(MsgClass, topic_name, callback, qos)

    os.makedirs(save_dir, exist_ok=True)
    last_save_time = 0.0
    last_status_time = 0.0

    print(f"\nMonitoring '{topic_name}' for occlusion...")
    print(f"  threshold={threshold}, cooldown={cooldown_sec}s, save_dir='{save_dir}'")
    print("  Press Ctrl+C to stop.\n")

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)

            if latest_img is None:
                continue

            img = latest_img
            latest_img = None

            feat = ext.extract(img).reshape(1, -1)
            prob = pipe.predict_proba(feat)[0, 1]
            is_occluded = prob > threshold

            now = time.time()
            if is_occluded:
                occluded_count += 1
                status = "OCCLUDED"
                if now - last_save_time >= cooldown_sec:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filepath = os.path.join(save_dir, f"occluded_{ts}.png")
                    cv2.imwrite(filepath, img)
                    print(f"\n  [{datetime.now().strftime('%H:%M:%S')}] "
                          f"OCCLUSION DETECTED (prob={prob:.3f}) -> saved: {filepath}")
                    last_save_time = now
            else:
                status = "normal"

            if now - last_status_time >= 1.0:
                occl_rate = occluded_count / max(frame_count, 1) * 100
                print(f"\r[{datetime.now().strftime('%H:%M:%S')}] "
                      f"frames={frame_count} prob={prob:.3f} {status}  "
                      f"occluded_rate={occl_rate:.1f}%",
                      end="", flush=True)
                last_status_time = now

    except KeyboardInterrupt:
        print("\n\nStopped by user.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print(f"Total frames: {frame_count}, occluded: {occluded_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time occlusion detection from ROS2 camera topic"
    )
    parser.add_argument(
        "--topic", default="/image_raw",
        help="ROS2 camera topic name (default: /image_raw)"
    )
    parser.add_argument(
        "--model", default="models/ml_svm_combined.pkl",
        help="Path to trained model .pkl (default: models/ml_svm_combined.pkl)"
    )
    parser.add_argument(
        "--save-dir", default="data/verify",
        help="Directory to save occluded frames (default: data/verify)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Occlusion probability threshold (default: 0.5)"
    )
    parser.add_argument(
        "--cooldown", type=float, default=1.0,
        help="Minimum seconds between saving frames (default: 1.0)"
    )
    args = parser.parse_args()
    detector_camera_occlusion(
        topic_name=args.topic,
        model_path=args.model,
        save_dir=args.save_dir,
        threshold=args.threshold,
        cooldown_sec=args.cooldown,
    )
