/**
 * @file occlusion_detector.h
 * @brief AI-based camera occlusion detector.
 *
 * Supports model-based backends:
 *   - TensorRT  (production, requires NVIDIA GPU + TensorRT SDK)
 *   - OpenCV DNN (fallback, CPU-only, works anywhere OpenCV is available)
 *   - Classic ML  (OpenCV SVM bundle exported from train/train_ml.py)
 *
 * Usage:
 *   OcclusionDetector detector;
 *   detector.init("model.trt", Backend::TENSORRT);
 *
 *   cv::Mat frame = ...;
 *   double prob = detector.detect(frame);  // 0.0 = normal, 1.0 = occluded
 */

#pragma once

#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace occlusion
{
  enum class Backend
  {
    TENSORRT,    // NVIDIA TensorRT (GPU)
    OPENCV_DNN,  // OpenCV DNN module (CPU fallback)
    CLASSIC_ML,  // OpenCV SVM trained from train_ml.py export
  };

  enum class ModelType
  {
    SINGLE_FRAME,  // CNN: one frame in → occlusion prob out
    TEMPORAL,      // CNN+LSTM: N frames in → occlusion prob out
  };

  struct DetectResult
  {
    double occlusion_prob;  // 0.0 (normal) ~ 1.0 (occluded)
    bool is_occluded;       // true if prob > threshold
    double inference_ms;    // inference time in milliseconds
  };

  class OcclusionDetector
  {
   public:
    OcclusionDetector();
    ~OcclusionDetector();

    // Not copyable (owns GPU resources)
    OcclusionDetector(const OcclusionDetector &) = delete;
    OcclusionDetector &operator=(const OcclusionDetector &) = delete;

    /**
     * @brief Initialize the detector.
     * @param model_path  Path to .trt (TensorRT) or .onnx (OpenCV DNN) model
     * file.
     * @param backend     Inference backend.
     * @param model_type  SINGLE_FRAME (default) or TEMPORAL.
     * @param img_size    Input size the model expects (default 224).
     * @param threshold   Decision threshold for is_occluded (default 0.5).
     * @return true on success.
     */
    bool init(const std::string &model_path,
              Backend backend = Backend::TENSORRT,
              ModelType model_type = ModelType::SINGLE_FRAME,
              int img_size = 224,
              double threshold = 0.5);

    /**
     * @brief Detect occlusion in a single frame.
     *
     * For TEMPORAL models: internally buffers frames until a full sequence
     * is available. The first seq_len-1 calls will return the previous result.
     */
    DetectResult detect(const cv::Mat &bgr_image);

    /**
     * @brief Detect occlusion from a sequence of frames.
     * @param frames  Exactly seq_len BGR frames.
     */
    DetectResult detect_sequence(const std::vector<cv::Mat> &frames);

    /// Whether the detector has been successfully initialized.
    bool is_ready() const { return ready_; }

    /// Get the configured decision threshold.
    double threshold() const { return threshold_; }

    /// Set the decision threshold at runtime.
    void set_threshold(double t) { threshold_ = t; }

    /// Get the backend type.
    Backend backend() const { return backend_; }

   private:
    // --- TensorRT backend ---
    bool init_tensorrt(const std::string &model_path);
    DetectResult detect_tensorrt(const cv::Mat &bgr_image);
    DetectResult detect_tensorrt_sequence(const std::vector<cv::Mat> &frames);

    // --- OpenCV DNN backend ---
    bool init_opencv_dnn(const std::string &model_path);
    DetectResult detect_opencv_dnn(const cv::Mat &bgr_image);
    DetectResult detect_opencv_dnn_sequence(const std::vector<cv::Mat> &frames);

    // --- Preprocessing ---
    cv::Mat preprocess(const cv::Mat &bgr_image);
    std::vector<float> preprocess_to_float(const cv::Mat &bgr_image);

    // --- Classic ML fallback ---
    bool init_classic_ml(const std::string &model_path);
    DetectResult detect_classic_ml(const cv::Mat &bgr_image);
    std::vector<float> extract_hog_features(const cv::Mat &img) const;
    std::vector<float> extract_lbp_features(const cv::Mat &img) const;
    std::vector<float> extract_color_hist_features(const cv::Mat &img) const;
    std::vector<float> extract_combined_features(const cv::Mat &img) const;

    // --- Config ---
    Backend backend_ = Backend::TENSORRT;
    ModelType model_type_ = ModelType::SINGLE_FRAME;
    int img_size_ = 224;
    int seq_len_ = 16;
    double threshold_ = 0.5;
    bool ready_ = false;

    // --- TensorRT objects ---
    // Incomplete type here (complete definition in .cpp).
    // Custom deleter moves the destructor logic out of this header so
    // TensorRT/CUDA headers are not needed by includers of this file.
    struct TrtContext;
    struct TrtContextDeleter
    {
      void operator()(TrtContext *p) const noexcept;
    };
    std::unique_ptr<TrtContext, TrtContextDeleter> trt_;

    // --- OpenCV DNN objects ---
    cv::dnn::Net cv_net_;

    // --- Classic ML objects ---
    cv::Ptr<cv::ml::SVM> cv_svm_;
    cv::Mat scaler_mean_;
    cv::Mat scaler_scale_;
    std::string classic_feature_type_ = "combined";

    // --- Temporal buffer ---
    std::vector<cv::Mat> frame_buffer_;
    DetectResult last_result_;
  };

}  // namespace occlusion
