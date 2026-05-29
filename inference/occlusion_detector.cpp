/**
 * @file occlusion_detector.cpp
 * @brief Implementation of AI-based camera occlusion detector.
 *
 * TensorRT backend:
 *   1. Load serialized engine from .trt file
 *   2. Preprocess: BGR→RGB, resize to img_size×img_size, normalize with
 *      ImageNet stats (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
 *   3. Run inference, apply softmax, return occlusion probability
 *
 * OpenCV DNN backend:
 *   Same preprocessing, runs .onnx directly via OpenCV's DNN module.
 *   No TensorRT or CUDA required.
 */

#include "occlusion_detector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include <cstdio>

// Conditional TensorRT includes
#if defined(HAS_TENSORRT)
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#endif  // HAS_TENSORRT

// =========================================================================
// TrtContext: always fully defined so unique_ptr can destroy it.
// When TensorRT is unavailable, it's just an empty placeholder.
// =========================================================================
namespace occlusion
{
#if defined(HAS_TENSORRT)
  // Helper: TensorRT logger
  class TrtLogger : public nvinfer1::ILogger
  {
   public:
    static TrtLogger &instance()
    {
      static TrtLogger logger;
      return logger;
    }
    void log(Severity severity, const char *msg) noexcept override
    {
      if (severity <= Severity::kWARNING)
      {
        fprintf(stderr, "[TensorRT] %s\n", msg);
      }
    }

   private:
    TrtLogger() = default;
  };

  struct OcclusionDetector::TrtContext
  {
    nvinfer1::IRuntime *runtime = nullptr;
    nvinfer1::ICudaEngine *engine = nullptr;
    nvinfer1::IExecutionContext *exec_ctx = nullptr;
    void *gpu_buffers[2] = {nullptr, nullptr};
    size_t input_size = 0;
    size_t output_size = 0;
    cudaStream_t stream = nullptr;
  };
#else
  // Dummy — no GPU resources needed
  struct OcclusionDetector::TrtContext
  {
    char dummy = 0;
  };
#endif

  // TrtContextDeleter implementation
  void OcclusionDetector::TrtContextDeleter::operator()(
      TrtContext *p) const noexcept
  {
#if defined(HAS_TENSORRT)
    if (p)
    {
      if (p->stream)
      {
        cudaStreamSynchronize(p->stream);
        cudaStreamDestroy(p->stream);
      }
      for (auto &buf : p->gpu_buffers)
      {
        if (buf) cudaFree(buf);
      }
      delete p->exec_ctx;
      delete p->engine;
      delete p->runtime;
    }
#endif
    delete p;
  }

}  // namespace occlusion

namespace occlusion
{
  // ---------------------------------------------------------------------------
  // Construction / Destruction
  // ---------------------------------------------------------------------------

  OcclusionDetector::OcclusionDetector() = default;

  OcclusionDetector::~OcclusionDetector() = default;

  // ---------------------------------------------------------------------------
  // Init dispatcher
  // ---------------------------------------------------------------------------

  bool OcclusionDetector::init(const std::string &model_path,
                               Backend backend,
                               ModelType model_type,
                               int img_size,
                               double threshold)
  {
    backend_ = backend;
    model_type_ = model_type;
    img_size_ = img_size;
    threshold_ = threshold;

    switch (backend_)
    {
      case Backend::TENSORRT:
        ready_ = init_tensorrt(model_path);
        break;
      case Backend::OPENCV_DNN:
        ready_ = init_opencv_dnn(model_path);
        break;
      case Backend::CLASSIC_ML:
        ready_ = init_classic_ml(model_path);
        break;
    }

    if (ready_)
    {
      // Pre-allocate frame buffer for temporal models
      if (model_type_ == ModelType::TEMPORAL)
      {
        frame_buffer_.reserve(seq_len_);
      }
    }

    return ready_;
  }

  // ---------------------------------------------------------------------------
  // Detect dispatcher
  // ---------------------------------------------------------------------------

  DetectResult OcclusionDetector::detect(const cv::Mat &bgr_image)
  {
    if (!ready_)
    {
      return {0.0, false, 0.0};
    }

    // Temporal mode: buffer frames
    if (model_type_ == ModelType::TEMPORAL)
    {
      frame_buffer_.push_back(bgr_image.clone());
      if (frame_buffer_.size() < static_cast<size_t>(seq_len_))
      {
        return last_result_;  // not enough frames yet
      }
      if (frame_buffer_.size() > static_cast<size_t>(seq_len_))
      {
        frame_buffer_.erase(frame_buffer_.begin());
      }
      last_result_ = detect_sequence(frame_buffer_);
      return last_result_;
    }

    switch (backend_)
    {
      case Backend::TENSORRT:
        return detect_tensorrt(bgr_image);
      case Backend::OPENCV_DNN:
        return detect_opencv_dnn(bgr_image);
      case Backend::CLASSIC_ML:
        return detect_classic_ml(bgr_image);
      default:
        return {0.0, false, 0.0};
    }
  }

  DetectResult OcclusionDetector::detect_sequence(
      const std::vector<cv::Mat> &frames)
  {
    if (!ready_ || frames.empty())
    {
      return {0.0, false, 0.0};
    }

    switch (backend_)
    {
      case Backend::TENSORRT:
        return detect_tensorrt_sequence(frames);
      case Backend::OPENCV_DNN:
        return detect_opencv_dnn_sequence(frames);
      case Backend::CLASSIC_ML: {
        double sum = 0.0;
        for (const auto &f : frames)
        {
          sum += detect_classic_ml(f).occlusion_prob;
        }
        double prob = sum / frames.size();
        return {prob, prob > threshold_, 0.0};
      }
      default: {
        return {0.0, false, 0.0};
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Preprocessing
  // ---------------------------------------------------------------------------

  cv::Mat OcclusionDetector::preprocess(const cv::Mat &bgr_image)
  {
    // 1. Convert BGR → RGB
    cv::Mat rgb;
    cv::cvtColor(bgr_image, rgb, cv::COLOR_BGR2RGB);

    // 2. Resize
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(img_size_, img_size_), 0, 0,
               cv::INTER_LINEAR);

    // 3. Convert to float [0, 1]
    cv::Mat f32;
    resized.convertTo(f32, CV_32FC3, 1.0 / 255.0);

    // 4. Normalize with ImageNet stats
    //    result = (x - mean) / std
    cv::subtract(f32, cv::Scalar(0.485f, 0.456f, 0.406f), f32);
    cv::divide(f32, cv::Scalar(0.229f, 0.224f, 0.225f), f32);

    return f32;
  }

  std::vector<float> OcclusionDetector::preprocess_to_float(
      const cv::Mat &bgr_image)
  {
    cv::Mat processed = preprocess(bgr_image);

    // Convert HWC → CHW
    std::vector<cv::Mat> channels(3);
    cv::split(processed, channels);

    std::vector<float> data(3 * img_size_ * img_size_);
    for (int c = 0; c < 3; ++c)
    {
      std::memcpy(data.data() + c * img_size_ * img_size_, channels[c].data,
                  img_size_ * img_size_ * sizeof(float));
    }
    return data;
  }

  // =========================================================================
  // TensorRT Backend
  // =========================================================================

#if defined(HAS_TENSORRT)

  bool OcclusionDetector::init_tensorrt(const std::string &model_path)
  {
    try
    {
      // 1. Read serialized engine
      std::ifstream file(model_path, std::ios::binary);
      if (!file.good())
      {
        fprintf(stderr, "[OcclusionDetector] Cannot open engine: %s\n",
                model_path.c_str());
        return false;
      }
      file.seekg(0, std::ios::end);
      size_t size = file.tellg();
      file.seekg(0, std::ios::beg);
      std::vector<char> engine_data(size);
      file.read(engine_data.data(), size);

      // 2. Create runtime
      trt_ = std::make_unique<TrtContext>();
      trt_->runtime = nvinfer1::createInferRuntime(TrtLogger::instance());
      if (!trt_->runtime)
      {
        fprintf(stderr,
                "[OcclusionDetector] Failed to create TensorRT runtime\n");
        return false;
      }

      // 3. Deserialize engine
      trt_->engine =
          trt_->runtime->deserializeCudaEngine(engine_data.data(), size);
      if (!trt_->engine)
      {
        fprintf(stderr, "[OcclusionDetector] Failed to deserialize engine\n");
        return false;
      }

      // 4. Create execution context
      trt_->exec_ctx = trt_->engine->createExecutionContext();
      if (!trt_->exec_ctx)
      {
        fprintf(stderr,
                "[OcclusionDetector] Failed to create execution context\n");
        return false;
      }

      // 5. Allocate GPU buffers
      int input_idx = trt_->engine->getBindingIndex("input");
      int output_idx = trt_->engine->getBindingIndex("output");

      auto input_dims = trt_->engine->getBindingDimensions(input_idx);
      auto output_dims = trt_->engine->getBindingDimensions(output_idx);

      // For single-frame: input is (1, 3, H, W)
      // For temporal:    input is (1, seq_len, 3, H, W)
      trt_->input_size = 1;
      for (int i = 0; i < input_dims.nbDims; ++i)
      {
        trt_->input_size *= input_dims.d[i];
      }
      trt_->output_size = 1;
      for (int i = 0; i < output_dims.nbDims; ++i)
      {
        trt_->output_size *= output_dims.d[i];
      }

      // Determine seq_len from model input shape
      if (model_type_ == ModelType::TEMPORAL && input_dims.nbDims >= 5)
      {
        seq_len_ = input_dims.d[1];  // (B, T, C, H, W)
      }

      cudaMalloc(&trt_->gpu_buffers[0], trt_->input_size * sizeof(float));
      cudaMalloc(&trt_->gpu_buffers[1], trt_->output_size * sizeof(float));

      cudaStreamCreate(&trt_->stream);

      fprintf(stdout,
              "[OcclusionDetector] TensorRT engine loaded. "
              "Input: %zu floats, Output: %zu floats\n",
              trt_->input_size, trt_->output_size);
      return true;
    }
    catch (const std::exception &e)
    {
      fprintf(stderr, "[OcclusionDetector] TensorRT init error: %s\n",
              e.what());
      return false;
    }
  }

  DetectResult OcclusionDetector::detect_tensorrt(const cv::Mat &bgr_image)
  {
    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Preprocess
    std::vector<float> input_data = preprocess_to_float(bgr_image);

    // 2. Copy to GPU
    cudaMemcpyAsync(trt_->gpu_buffers[0], input_data.data(),
                    input_data.size() * sizeof(float), cudaMemcpyHostToDevice,
                    trt_->stream);

    // 3. Inference
    trt_->exec_ctx->enqueueV2(trt_->gpu_buffers, trt_->stream, nullptr);

    // 4. Copy output back
    std::vector<float> output_data(trt_->output_size);
    cudaMemcpyAsync(output_data.data(), trt_->gpu_buffers[1],
                    output_data.size() * sizeof(float), cudaMemcpyDeviceToHost,
                    trt_->stream);

    cudaStreamSynchronize(trt_->stream);

    // 5. Softmax & extract occlusion probability
    //    output_data = [logit_normal, logit_occluded]
    double prob = 0.0;
    if (output_data.size() >= 2)
    {
      float max_logit = std::max(output_data[0], output_data[1]);
      float sum_exp = std::exp(output_data[0] - max_logit) +
                      std::exp(output_data[1] - max_logit);
      prob = std::exp(output_data[1] - max_logit) / sum_exp;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {prob, prob > threshold_, ms};
  }

  DetectResult OcclusionDetector::detect_tensorrt_sequence(
      const std::vector<cv::Mat> &frames)
  {
    auto t0 = std::chrono::high_resolution_clock::now();

    // Preprocess all frames and pack into single input buffer
    // Layout: (1, T, C, H, W) → flattened as NCHW per frame, stacked
    int per_frame = 3 * img_size_ * img_size_;
    std::vector<float> input_data(per_frame * seq_len_);

    size_t n = std::min(frames.size(), static_cast<size_t>(seq_len_));
    for (size_t i = 0; i < n; ++i)
    {
      auto frame_vec = preprocess_to_float(frames[i]);
      std::memcpy(input_data.data() + i * per_frame, frame_vec.data(),
                  per_frame * sizeof(float));
    }
    // Zero-pad remaining frames if fewer than seq_len
    // (already zero-initialized via vector constructor)

    // Copy to GPU
    cudaMemcpyAsync(trt_->gpu_buffers[0], input_data.data(),
                    input_data.size() * sizeof(float), cudaMemcpyHostToDevice,
                    trt_->stream);

    // Inference
    trt_->exec_ctx->enqueueV2(trt_->gpu_buffers, trt_->stream, nullptr);

    // Copy output
    std::vector<float> output_data(trt_->output_size);
    cudaMemcpyAsync(output_data.data(), trt_->gpu_buffers[1],
                    output_data.size() * sizeof(float), cudaMemcpyDeviceToHost,
                    trt_->stream);

    cudaStreamSynchronize(trt_->stream);

    double prob = 0.0;
    if (output_data.size() >= 2)
    {
      float max_logit = std::max(output_data[0], output_data[1]);
      float sum_exp = std::exp(output_data[0] - max_logit) +
                      std::exp(output_data[1] - max_logit);
      prob = std::exp(output_data[1] - max_logit) / sum_exp;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {prob, prob > threshold_, ms};
  }

#else  // !HAS_TENSORRT

  // Stub implementations when TensorRT is not available
  bool OcclusionDetector::init_tensorrt(const std::string &)
  {
    fprintf(stderr, "[OcclusionDetector] Compiled without TensorRT support.\n");
    fprintf(stderr,
            "  Rebuild with -DHAS_TENSORRT=ON and ensure TensorRT SDK is "
            "installed.\n");
    return false;
  }
  DetectResult OcclusionDetector::detect_tensorrt(const cv::Mat &)
  {
    return {0.0, false, 0.0};
  }
  DetectResult OcclusionDetector::detect_tensorrt_sequence(
      const std::vector<cv::Mat> &)
  {
    return {0.0, false, 0.0};
  }

#endif  // HAS_TENSORRT

  // =========================================================================
  // OpenCV DNN Backend (CPU fallback, .onnx model)
  // =========================================================================

  bool OcclusionDetector::init_opencv_dnn(const std::string &model_path)
  {
    try
    {
      cv_net_ = cv::dnn::readNetFromONNX(model_path);
      if (cv_net_.empty())
      {
        fprintf(stderr, "[OcclusionDetector] Failed to load ONNX model: %s\n",
                model_path.c_str());
        return false;
      }

      // Prefer OpenCL if available, otherwise CPU
      cv_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      cv_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

      fprintf(stdout, "[OcclusionDetector] OpenCV DNN model loaded: %s\n",
              model_path.c_str());
      return true;
    }
    catch (const cv::Exception &e)
    {
      fprintf(stderr, "[OcclusionDetector] OpenCV DNN init error: %s\n",
              e.what());
      return false;
    }
  }

  DetectResult OcclusionDetector::detect_opencv_dnn(const cv::Mat &bgr_image)
  {
    auto t0 = std::chrono::high_resolution_clock::now();

    // Preprocess to CHW blob
    cv::Mat processed = preprocess(bgr_image);

    // HWC (img_size, img_size, 3) → CHW (1, 3, img_size, img_size)
    cv::Mat blob = cv::dnn::blobFromImage(processed, 1.0, cv::Size(),
                                          cv::Scalar(), false, false);

    cv_net_.setInput(blob);
    cv::Mat output = cv_net_.forward();

    // output shape: (1, 2) — raw logits
    double prob = 0.0;
    if (output.cols >= 2)
    {
      float *data = output.ptr<float>(0);
      float max_logit = std::max(data[0], data[1]);
      float sum_exp =
          std::exp(data[0] - max_logit) + std::exp(data[1] - max_logit);
      prob = std::exp(data[1] - max_logit) / sum_exp;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {prob, prob > threshold_, ms};
  }

  DetectResult OcclusionDetector::detect_opencv_dnn_sequence(
      const std::vector<cv::Mat> &frames)
  {
    // For temporal models: pack sequence into blob
    // Expected layout: (1, T, C, H, W)
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<cv::Mat> processed;
    for (const auto &f : frames)
    {
      processed.push_back(preprocess(f));
    }

    // Build blob from multiple frames
    // cv::dnn::blobFromImages expects a vector of Mats, outputs (N, C, H, W)
    cv::Mat blob = cv::dnn::blobFromImages(processed, 1.0, cv::Size(),
                                           cv::Scalar(), false, false);

    // Reshape to (1, T, C, H, W) if needed by the model
    // blobFromImages gives (T, C, H, W); add batch dim
    std::vector<int> target_shape = {1, static_cast<int>(frames.size()), 3,
                                     img_size_, img_size_};
    blob = blob.reshape(1, target_shape);

    cv_net_.setInput(blob);
    cv::Mat output = cv_net_.forward();

    double prob = 0.0;
    if (output.cols >= 2)
    {
      float *data = output.ptr<float>(0);
      float max_logit = std::max(data[0], data[1]);
      float sum_exp =
          std::exp(data[0] - max_logit) + std::exp(data[1] - max_logit);
      prob = std::exp(data[1] - max_logit) / sum_exp;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {prob, prob > threshold_, ms};
  }

  // =========================================================================
  // Classic ML backend (OpenCV SVM + scaler exported by train/train_ml.py)
  // =========================================================================

  bool OcclusionDetector::init_classic_ml(const std::string &model_path)
  {
    try
    {
      bool loaded_from_single_file = false;

      if (model_path.size() >= 4 &&
          model_path.substr(model_path.size() - 4) == ".ocm")
      {
        std::ifstream in(model_path, std::ios::binary);
        if (!in.good())
        {
          fprintf(stderr,
                  "[OcclusionDetector] Failed to open single bundle file: %s\n",
                  model_path.c_str());
          return false;
        }

        std::string magic;
        std::getline(in, magic);
        if (magic != "OCCLUSION_ML_BUNDLE_V1")
        {
          fprintf(stderr,
                  "[OcclusionDetector] Invalid single bundle magic: %s\n",
                  model_path.c_str());
          return false;
        }

        std::string key;
        int feature_dim = 0;
        int mean_count = 0;
        int scale_count = 0;
        size_t svm_xml_size = 0;
        double bundle_threshold = 0.5;

        in >> key >> classic_feature_type_;
        if (key != "feature_type") return false;
        in >> key >> feature_dim;
        if (key != "feature_dim") return false;
        in >> key >> bundle_threshold;
        if (key != "threshold") return false;

        in >> key >> mean_count;
        if (key != "mean_count" || mean_count <= 0) return false;
        in >> key;
        if (key != "mean_values") return false;
        std::vector<float> mean_vals(mean_count, 0.0f);
        for (int i = 0; i < mean_count; ++i)
        {
          in >> mean_vals[i];
        }

        in >> key >> scale_count;
        if (key != "scale_count" || scale_count <= 0) return false;
        in >> key;
        if (key != "scale_values") return false;
        std::vector<float> scale_vals(scale_count, 0.0f);
        for (int i = 0; i < scale_count; ++i)
        {
          in >> scale_vals[i];
        }

        in >> key >> svm_xml_size;
        if (key != "svm_xml_size" || svm_xml_size == 0) return false;
        in >> key;
        if (key != "svm_xml") return false;
        in.get();  // consume '\n'

        std::string svm_xml_text;
        svm_xml_text.resize(svm_xml_size);
        in.read(&svm_xml_text[0], static_cast<std::streamsize>(svm_xml_size));

        if (mean_count != feature_dim || scale_count != feature_dim)
        {
          fprintf(stderr,
                  "[OcclusionDetector] Invalid scaler dims in bundle. "
                  "feature_dim=%d mean=%d scale=%d\n",
                  feature_dim, mean_count, scale_count);
          return false;
        }

        scaler_mean_ = cv::Mat(1, mean_count, CV_32F, mean_vals.data()).clone();
        scaler_scale_ =
            cv::Mat(1, scale_count, CV_32F, scale_vals.data()).clone();
        threshold_ = bundle_threshold;

        if (svm_xml_text.empty() || scaler_mean_.empty() ||
            scaler_scale_.empty())
        {
          fprintf(stderr,
                  "[OcclusionDetector] Invalid content in single bundle: %s\n",
                  model_path.c_str());
          return false;
        }

        long long tick =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::high_resolution_clock::now().time_since_epoch())
                .count();
        std::string tmp_xml_path =
            "/tmp/occlusion_svm_" + std::to_string(tick) + ".xml";
        {
          std::ofstream out(tmp_xml_path, std::ios::out | std::ios::trunc);
          if (!out.good())
          {
            fprintf(stderr,
                    "[OcclusionDetector] Failed to create temp xml for "
                    "bundle loading\n");
            return false;
          }
          out << svm_xml_text;
        }

        cv_svm_ = cv::Algorithm::load<cv::ml::SVM>(tmp_xml_path);
        std::remove(tmp_xml_path.c_str());

        if (cv_svm_.empty())
        {
          fprintf(stderr,
                  "[OcclusionDetector] Failed to load SVM from single "
                  "bundle temp xml\n");
          return false;
        }

        loaded_from_single_file = true;
      }

      if (loaded_from_single_file)
      {
        if (classic_feature_type_ != "combined")
        {
          fprintf(stderr,
                  "[OcclusionDetector] Unsupported feature_type in single "
                  "bundle: %s\n",
                  classic_feature_type_.c_str());
          return false;
        }

        fprintf(stdout,
                "[OcclusionDetector] Classic ML single bundle loaded: %s\n",
                model_path.c_str());
        return true;
      }

      cv_svm_ = cv::Algorithm::load<cv::ml::SVM>(model_path);
      if (cv_svm_.empty())
      {
        fprintf(stderr, "[OcclusionDetector] Failed to load SVM model: %s\n",
                model_path.c_str());
        return false;
      }

      std::string stem = model_path;
      auto pos = stem.find_last_of('.');
      if (pos != std::string::npos)
      {
        stem = stem.substr(0, pos);
      }

      std::string scaler_path = stem + "_scaler.yml";
      cv::FileStorage fs(scaler_path, cv::FileStorage::READ);
      if (!fs.isOpened())
      {
        fprintf(stderr, "[OcclusionDetector] Failed to load scaler file: %s\n",
                scaler_path.c_str());
        return false;
      }
      fs["mean"] >> scaler_mean_;
      fs["scale"] >> scaler_scale_;
      fs.release();

      if (scaler_mean_.empty() || scaler_scale_.empty())
      {
        fprintf(stderr, "[OcclusionDetector] Invalid scaler data in: %s\n",
                scaler_path.c_str());
        return false;
      }

      std::string meta_path = stem + "_meta.json";
      std::ifstream meta_file(meta_path);
      if (meta_file.good())
      {
        std::stringstream buffer;
        buffer << meta_file.rdbuf();
        const std::string meta = buffer.str();
        if (meta.find("\"feature_type\": \"combined\"") != std::string::npos)
        {
          classic_feature_type_ = "combined";
        }
      }

      if (classic_feature_type_ != "combined")
      {
        fprintf(stderr,
                "[OcclusionDetector] Unsupported feature_type for C++ backend: "
                "%s\n",
                classic_feature_type_.c_str());
        fprintf(stderr,
                "[OcclusionDetector] Please train/export with --feature "
                "combined\n");
        return false;
      }

      fprintf(stdout, "[OcclusionDetector] Classic ML model loaded: %s\n",
              model_path.c_str());
      return true;
    }
    catch (const cv::Exception &e)
    {
      fprintf(stderr, "[OcclusionDetector] Classic ML init error: %s\n",
              e.what());
      return false;
    }
  }

  std::vector<float> OcclusionDetector::extract_hog_features(
      const cv::Mat &img) const
  {
    cv::Mat gray;
    if (img.channels() == 3)
    {
      cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    }
    else
    {
      gray = img.clone();
    }
    cv::resize(gray, gray, cv::Size(64, 128));

    cv::HOGDescriptor hog(cv::Size(64, 128), cv::Size(16, 16), cv::Size(8, 8),
                          cv::Size(8, 8), 9);
    std::vector<float> desc;
    hog.compute(gray, desc, cv::Size(0, 0), cv::Size(0, 0));
    return desc;
  }

  std::vector<float> OcclusionDetector::extract_lbp_features(
      const cv::Mat &img) const
  {
    constexpr int radius = 3;
    constexpr int n_points = 24;
    constexpr int bins = n_points + 2;  // 0..24 (uniform), 25 (non-uniform)

    cv::Mat gray;
    if (img.channels() == 3)
    {
      cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    }
    else
    {
      gray = img.clone();
    }
    cv::resize(gray, gray, cv::Size(128, 128));
    gray.convertTo(gray, CV_32F);

    std::vector<float> hist(bins, 0.0f);
    const float pi = 3.14159265358979323846f;

    auto sample_bilinear = [&](float y, float x) -> float {
      x = std::clamp(x, 0.0f, static_cast<float>(gray.cols - 1));
      y = std::clamp(y, 0.0f, static_cast<float>(gray.rows - 1));

      int x0 = static_cast<int>(std::floor(x));
      int y0 = static_cast<int>(std::floor(y));
      int x1 = std::min(x0 + 1, gray.cols - 1);
      int y1 = std::min(y0 + 1, gray.rows - 1);

      float dx = x - static_cast<float>(x0);
      float dy = y - static_cast<float>(y0);

      float v00 = gray.at<float>(y0, x0);
      float v01 = gray.at<float>(y0, x1);
      float v10 = gray.at<float>(y1, x0);
      float v11 = gray.at<float>(y1, x1);
      float v0 = v00 * (1.0f - dx) + v01 * dx;
      float v1 = v10 * (1.0f - dx) + v11 * dx;
      return v0 * (1.0f - dy) + v1 * dy;
    };

    for (int y = 0; y < gray.rows; ++y)
    {
      for (int x = 0; x < gray.cols; ++x)
      {
        float center = gray.at<float>(y, x);
        std::array<int, n_points> bits{};

        for (int p = 0; p < n_points; ++p)
        {
          float theta =
              2.0f * pi * static_cast<float>(p) / static_cast<float>(n_points);
          float sx = static_cast<float>(x) + radius * std::cos(theta);
          float sy = static_cast<float>(y) - radius * std::sin(theta);
          bits[p] = sample_bilinear(sy, sx) >= center ? 1 : 0;
        }

        int transitions = 0;
        int ones = bits[0];
        for (int p = 1; p < n_points; ++p)
        {
          transitions += (bits[p] != bits[p - 1]) ? 1 : 0;
          ones += bits[p];
        }
        transitions += (bits[0] != bits[n_points - 1]) ? 1 : 0;

        int code = (transitions <= 2) ? ones : (n_points + 1);
        hist[code] += 1.0f;
      }
    }

    float total = static_cast<float>(gray.total());
    if (total > 0.0f)
    {
      for (float &v : hist)
      {
        v /= total;
      }
    }
    return hist;
  }

  std::vector<float> OcclusionDetector::extract_color_hist_features(
      const cv::Mat &img) const
  {
    cv::Mat bgr;
    if (img.channels() == 1)
    {
      cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
    }
    else
    {
      bgr = img.clone();
    }
    cv::resize(bgr, bgr, cv::Size(128, 128));

    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    std::vector<float> feats;
    feats.reserve(96);
    int hist_size[] = {32};
    float range[] = {0.0f, 256.0f};
    const float *ranges[] = {range};

    for (int ch = 0; ch < 3; ++ch)
    {
      cv::Mat hist;
      int channels[] = {ch};
      cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 1, hist_size, ranges);
      for (int i = 0; i < hist.rows; ++i)
      {
        feats.push_back(hist.at<float>(i, 0));
      }
    }
    return feats;
  }

  std::vector<float> OcclusionDetector::extract_combined_features(
      const cv::Mat &img) const
  {
    std::vector<float> hog = extract_hog_features(img);
    std::vector<float> lbp = extract_lbp_features(img);
    std::vector<float> color = extract_color_hist_features(img);

    std::vector<float> combined;
    combined.reserve(hog.size() + lbp.size() + color.size());
    combined.insert(combined.end(), hog.begin(), hog.end());
    combined.insert(combined.end(), lbp.begin(), lbp.end());
    combined.insert(combined.end(), color.begin(), color.end());
    return combined;
  }

  DetectResult OcclusionDetector::detect_classic_ml(const cv::Mat &bgr_image)
  {
    auto t0 = std::chrono::high_resolution_clock::now();

    if (cv_svm_.empty())
    {
      return {0.0, false, 0.0};
    }

    std::vector<float> feats = extract_combined_features(bgr_image);
    cv::Mat feat_mat(1, static_cast<int>(feats.size()), CV_32F, feats.data());
    feat_mat = feat_mat.clone();

    if (scaler_mean_.cols != feat_mat.cols ||
        scaler_scale_.cols != feat_mat.cols)
    {
      fprintf(stderr,
              "[OcclusionDetector] Feature dim mismatch. Got=%d, mean=%d, "
              "scale=%d\n",
              feat_mat.cols, scaler_mean_.cols, scaler_scale_.cols);
      return {0.0, false, 0.0};
    }

    cv::Mat scaled = feat_mat.clone();
    for (int i = 0; i < scaled.cols; ++i)
    {
      float mean = scaler_mean_.at<float>(0, i);
      float scale = scaler_scale_.at<float>(0, i);
      if (std::abs(scale) < 1e-8f)
      {
        scale = 1.0f;
      }
      scaled.at<float>(0, i) = (scaled.at<float>(0, i) - mean) / scale;
    }

    float raw =
        cv_svm_->predict(scaled, cv::noArray(), cv::ml::StatModel::RAW_OUTPUT);
    double prob = 1.0 / (1.0 + std::exp(raw));

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {prob, prob > threshold_, ms};
  }

}  // namespace occlusion
