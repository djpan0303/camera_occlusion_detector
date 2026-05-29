/**
 * @file example.cpp
 * @brief Example usage of OcclusionDetector.
 *
 * Build:
 *   mkdir build && cd build
 *   cmake .. -DHAS_TENSORRT=ON -DTENSORRT_DIR=/path/to/tensorrt
 *   make
 *
 * Usage:
 *   ./occlusion_example <model.trt> <image.jpg>
 *   ./occlusion_example <model.onnx> <image.jpg>  # OpenCV DNN mode
 *   ./occlusion_example --classic-ml <model.xml|model.ocm> <image.jpg>
 */

#include "occlusion_detector.h"
#include <algorithm>
#include <chrono>
#include <glob.h>
#include <iostream>
#include <thread>

int main(int argc, char *argv[])
{
  if (argc < 2)
  {
    std::cerr << "Usage:\n"
              << "  " << argv[0]
              << " <model.trt> <image.jpg>       (TensorRT)\n"
              << "  " << argv[0]
              << " <model.onnx> <image.jpg>      (OpenCV DNN)\n"
              << "  " << argv[0]
              << " --classic-ml <model.xml|model.ocm> <image.jpg>\n"
              << "  " << argv[0]
              << " --benchmark <model> <dir>      (batch test)\n";
    return 1;
  }

  std::string mode = argv[1];
  occlusion::OcclusionDetector detector;

  if (mode == "--classic-ml")
  {
    if (argc < 4)
    {
      std::cerr << "Usage: " << argv[0]
                << " --classic-ml <model.xml|model.ocm> <image.jpg>\n";
      return 1;
    }
    std::string model_path = argv[2];
    std::string image_path = argv[3];
    if (!detector.init(model_path, occlusion::Backend::CLASSIC_ML))
    {
      std::cerr << "Failed to initialize classic-ml detector" << std::endl;
      return 1;
    }
    cv::Mat img = cv::imread(image_path);
    if (img.empty())
    {
      std::cerr << "Cannot read: " << image_path << std::endl;
      return 1;
    }
    auto result = detector.detect(img);
    std::cout << "Result:\n"
              << "  Occlusion probability: " << result.occlusion_prob << "\n"
              << "  Is occluded: " << (result.is_occluded ? "YES" : "NO")
              << "\n"
              << "  Inference time: " << result.inference_ms << " ms\n";
    return 0;
  }

  if (mode == "--benchmark")
  {
    // Benchmark mode: run on all images in a directory
    std::string model_path = argv[2];
    std::string image_dir = argv[3];

    occlusion::Backend backend = occlusion::Backend::OPENCV_DNN;
    if (model_path.find(".trt") != std::string::npos)
    {
      backend = occlusion::Backend::TENSORRT;
    }
    else if (model_path.find(".xml") != std::string::npos ||
             model_path.find(".ocm") != std::string::npos)
    {
      backend = occlusion::Backend::CLASSIC_ML;
    }

    if (!detector.init(model_path, backend))
    {
      std::cerr << "Failed to initialize detector" << std::endl;
      return 1;
    }

    // Use POSIX glob instead of cv::glob for reliability
    std::vector<cv::String> files;
    glob_t glob_result;
    std::string pattern_jpg = image_dir + "*.jpg";
    std::string pattern_png = image_dir + "*.png";
    int ret = glob(pattern_jpg.c_str(), GLOB_TILDE, nullptr, &glob_result);
    if (ret == 0)
    {
      for (size_t i = 0; i < glob_result.gl_pathc; i++)
        files.push_back(cv::String(glob_result.gl_pathv[i]));
      globfree(&glob_result);
    }
    ret = glob(pattern_png.c_str(), GLOB_TILDE, nullptr, &glob_result);
    if (ret == 0)
    {
      for (size_t i = 0; i < glob_result.gl_pathc; i++)
        files.push_back(cv::String(glob_result.gl_pathv[i]));
      globfree(&glob_result);
    }
    std::cout << "Glob patterns: " << pattern_jpg << ", " << pattern_png
              << " → Found " << files.size() << " files" << std::endl;

    std::string dir_lower = image_dir;
    std::transform(dir_lower.begin(), dir_lower.end(), dir_lower.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    bool has_gt = false;
    bool gt_is_occluded = false;
    if (dir_lower.find("normal") != std::string::npos)
    {
      has_gt = true;
      gt_is_occluded = false;
    }
    else if (dir_lower.find("occluded") != std::string::npos)
    {
      has_gt = true;
      gt_is_occluded = true;
    }

    double total_ms = 0;
    int occluded_count = 0;
    int processed_count = 0;

    int tp = 0, tn = 0, fp = 0, fn = 0;

    for (const auto &f : files)
    {
      cv::Mat img = cv::imread(f);
      if (img.empty()) continue;

      auto result = detector.detect(img);
      processed_count++;
      total_ms += result.inference_ms;
      if (result.is_occluded) occluded_count++;

      if (has_gt)
      {
        if (gt_is_occluded && result.is_occluded)
          tp++;
        else if (gt_is_occluded && !result.is_occluded)
          fn++;
        else if (!gt_is_occluded && result.is_occluded)
          fp++;
        else
          tn++;
      }

      std::cout << f << "  prob=" << result.occlusion_prob
                << "  ms=" << result.inference_ms << std::endl;
    }

    double avg_ms = processed_count > 0 ? (total_ms / processed_count) : 0.0;
    std::cout << "\n--- Summary ---\n"
              << "Total images: " << files.size() << "\n"
              << "Processed: " << processed_count << "\n"
              << "Occluded: " << occluded_count << "\n"
              << "Avg inference: " << avg_ms << " ms\n";

    if (has_gt && processed_count > 0)
    {
      int support = tp + tn + fp + fn;
      double accuracy =
          support > 0 ? static_cast<double>(tp + tn) / support : 0.0;
      double precision =
          (tp + fp) > 0 ? static_cast<double>(tp) / (tp + fp) : 0.0;
      double recall = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : 0.0;
      double f1 = (precision + recall) > 0.0
                      ? 2.0 * precision * recall / (precision + recall)
                      : 0.0;

      std::cout << "\n--- Metrics (occluded = positive) ---\n"
                << "TP=" << tp << "  TN=" << tn << "  FP=" << fp
                << "  FN=" << fn << "\n"
                << "Accuracy=" << accuracy << "  Precision=" << precision
                << "  Recall=" << recall << "  F1=" << f1 << "\n";
    }
    else if (!has_gt)
    {
      std::cout << "\n[Info] GT label unknown for this directory path, skip "
                   "TP/TN/FP/FN metrics.\n";
    }

    return 0;
  }

  // Single-image inference
  std::string model_path = argv[1];
  std::string image_path = argv[2];

  occlusion::Backend backend = occlusion::Backend::OPENCV_DNN;
  if (model_path.find(".trt") != std::string::npos)
  {
    backend = occlusion::Backend::TENSORRT;
  }
  else if (model_path.find(".xml") != std::string::npos ||
           model_path.find(".ocm") != std::string::npos)
  {
    backend = occlusion::Backend::CLASSIC_ML;
  }

  if (!detector.init(model_path, backend))
  {
    std::cerr << "Failed to initialize detector" << std::endl;
    return 1;
  }

  cv::Mat img = cv::imread(image_path);
  if (img.empty())
  {
    std::cerr << "Cannot read: " << image_path << std::endl;
    return 1;
  }

  auto result = detector.detect(img);
  std::cout << "Result:\n"
            << "  Occlusion probability: " << result.occlusion_prob << "\n"
            << "  Is occluded: " << (result.is_occluded ? "YES" : "NO") << "\n"
            << "  Inference time: " << result.inference_ms << " ms\n";

  return 0;
}
