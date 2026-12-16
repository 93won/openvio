// SPDX-License-Identifier: MIT
/**
 * @file      odometry_pipeline.cc
 * @brief     Implements the odometry pipeline.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-10-05
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#include "vio/pipeline/odometry_pipeline.h"

#include "vio/geometry/lie_group.h"
#include "vio/util/logging.h"

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>
#include <png.h>

#include <algorithm>
#include <csetjmp>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <sstream>

namespace vio {
namespace {

namespace fs = std::filesystem;

/**
 * 8-bit grayscale image of a PNG file, decoded with libpng the way cv::imread(path, cv::IMREAD_GRAYSCALE) does it:
 * 16-bit samples keep their high byte, alpha is dropped, a palette is expanded, and color becomes gray with
 * png_set_rgb_to_gray(0.299, 0.587). Reading with libpng directly keeps OpenCV's image-codec module, and the many
 * libraries it loads (GDAL, GDCM, ...), out of the process. Empty when the file cannot be decoded.
 */
cv::Mat ReadGrayPng(const std::string& path) {
  cv::Mat image;
  std::vector<png_bytep> rows;
  FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return image;
  }
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = (png != nullptr) ? png_create_info_struct(png) : nullptr;
  png_infop end_info = (png != nullptr) ? png_create_info_struct(png) : nullptr;
  if (info == nullptr || end_info == nullptr || setjmp(png_jmpbuf(png)) != 0) {
    // libpng reported an error (or could not start): no image
    image.release();
  } else {
    png_init_io(png, file);
    png_read_info(png, info);
    png_uint_32 width = 0;
    png_uint_32 height = 0;
    int bit_depth = 0;
    int color_type = 0;
    png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
    if (bit_depth == 16) {
      png_set_strip_16(png);
    }
    png_set_strip_alpha(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) {
      png_set_palette_to_rgb(png);
    }
    if ((color_type & PNG_COLOR_MASK_COLOR) == 0 && bit_depth < 8) {
      png_set_expand_gray_1_2_4_to_8(png);
    }
    png_set_rgb_to_gray(png, 1, 0.299, 0.587);
    png_set_interlace_handling(png);
    png_read_update_info(png, info);
    image.create(static_cast<int>(height), static_cast<int>(width), CV_8UC1);
    rows.resize(height);
    for (png_uint_32 y = 0; y < height; ++y) {
      rows[y] = image.ptr<uchar>(static_cast<int>(y));
    }
    png_read_image(png, rows.data());
    png_read_end(png, end_info);
  }
  png_destroy_read_struct(&png, &info, &end_info);
  std::fclose(file);
  return image;
}

struct Dataset {
  std::vector<fs::path> images;
  std::vector<std::vector<fs::path>> other_images;  // Several cameras: [k - 1][i] is the camera-k image of the
                                                    // camera-0 image i (empty path: none)
  std::vector<double> image_times;
  std::vector<std::vector<double>> other_image_times;  // [k - 1][i]: time of that camera-k image (empty: image_times)
  std::vector<ImuSample> imu;
  std::vector<GpsSample> gps;  // Empty: none
};

// PNG files of a directory, sorted by name
std::vector<fs::path> ListImages(const fs::path& directory) {
  std::vector<fs::path> images;
  std::error_code error;
  for (const auto& entry : fs::directory_iterator(directory, error)) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      images.push_back(entry.path());
    }
  }
  std::sort(images.begin(), images.end());
  return images;
}

bool ReadDataset(const fs::path& root, int num_cameras, bool gps, Dataset* dataset) {
  // Prepared datasets link the images as images/ (and the camera-k images as images<k>/); raw sequences keep them in
  // panocam/
  dataset->images = ListImages(fs::exists(root / "images") ? root / "images" : root / "panocam");
  for (int k = 1; k < num_cameras; ++k) {
    // A camera-k image pairs with the camera-0 image of the same name (time stamp); without one, the image is
    // processed without that camera
    const std::string folder = "images" + std::to_string(k);
    std::vector<fs::path> images_k;
    size_t pairs = 0;
    for (const fs::path& image : dataset->images) {
      const fs::path image_k = root / folder / image.filename();
      const bool exists = fs::exists(image_k);
      images_k.push_back(exists ? image_k : fs::path());
      pairs += exists ? 1 : 0;
    }
    if (pairs == 0) {
      LOG_ERROR("Dataset {}: no camera-{} image in {}/ (the config has this camera)", root.string(), k, folder);
      return false;
    }
    LOG_INFO("Camera {}: {} of {} images have a camera-{} image", k, pairs, dataset->images.size(), k);
    dataset->other_images.push_back(std::move(images_k));
  }

  std::ifstream times(root / "cam_timestamps.txt");
  double t;
  while (times >> t) {
    dataset->image_times.push_back(t);
  }
  // Cameras that are not exposed with camera 0 have their own times (optional file, one line per camera-0 image)
  for (int k = 1; k < num_cameras; ++k) {
    std::ifstream times_k(root / ("cam_timestamps" + std::to_string(k) + ".txt"));
    std::vector<double> image_times_k;
    while (times_k >> t) {
      image_times_k.push_back(t);
    }
    if (!image_times_k.empty() && image_times_k.size() != dataset->image_times.size()) {
      LOG_ERROR("Dataset {}: {} camera-{} image times for {} images", root.string(), image_times_k.size(), k,
                dataset->image_times.size());
      return false;
    }
    dataset->other_image_times.push_back(std::move(image_times_k));
  }

  // The IMU is read in single precision, as in the reference runs (D9 quirk)
  std::ifstream imu(root / "imu_data.csv");
  std::string line;
  std::getline(imu, line);
  while (std::getline(imu, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    double timestamp;
    float ax, ay, az, gx, gy, gz;
    if (row >> timestamp >> ax >> ay >> az >> gx >> gy >> gz) {
      dataset->imu.push_back({timestamp, Eigen::Vector3d(gx, gy, gz), Eigen::Vector3d(ax, ay, az)});
    }
  }

  // GPS positions (optional file): a header line, then timestamp, x, y, z, sigma
  std::ifstream gps_file(root / "gps_data.csv");
  std::getline(gps_file, line);
  while (gps && std::getline(gps_file, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    GpsSample sample;
    if (row >> sample.timestamp >> sample.position.x() >> sample.position.y() >> sample.position.z() >> sample.sigma) {
      dataset->gps.push_back(sample);
    }
  }
  if (dataset->images.empty() || dataset->images.size() != dataset->image_times.size() || dataset->imu.size() < 2) {
    LOG_ERROR("Dataset {}: {} images, {} image times, {} IMU samples", root.string(), dataset->images.size(),
              dataset->image_times.size(), dataset->imu.size());
    return false;
  }
  return true;
}

template <typename Derived>
std::string Format(const Eigen::MatrixBase<Derived>& v, int precision = 6) {
  std::ostringstream text;
  text << std::setprecision(precision);
  for (int i = 0; i < v.size(); ++i) {
    text << (i > 0 ? "," : "") << v(i);
  }
  return text.str();
}

// Sums of the per-image statistics over a run
struct RunTotals {
  EstimatorStatistics sum;
  int images = 0;
  double landmarks_in_state_sum = 0.0;

  void Add(const EstimatorStatistics& s) {
    sum.candidates += s.candidates;
    sum.too_few_measurements += s.too_few_measurements;
    sum.triangulation_failed += s.triangulation_failed;
    sum.triangulation_ill_conditioned += s.triangulation_ill_conditioned;
    sum.triangulation_linear_depth += s.triangulation_linear_depth;
    sum.triangulation_refined_depth += s.triangulation_refined_depth;
    sum.triangulation_baseline += s.triangulation_baseline;
    sum.triangulation_not_finite += s.triangulation_not_finite;
    sum.projection_failed += s.projection_failed;
    sum.gate_rejected += s.gate_rejected;
    sum.accepted += s.accepted;
    sum.gate_tested += s.gate_tested;
    sum.nis_sum += s.nis_sum;
    sum.nis_accepted_sum += s.nis_accepted_sum;
    sum.landmarks_updated += s.landmarks_updated;
    sum.landmarks_gate_rejected += s.landmarks_gate_rejected;
    sum.landmarks_lost += s.landmarks_lost;
    sum.landmarks_initialized += s.landmarks_initialized;
    sum.landmarks_relinearized += s.landmarks_relinearized;
    sum.landmarks_dormant += s.landmarks_dormant;
    sum.landmarks_found_again += s.landmarks_found_again;
    sum.landmarks_removed += s.landmarks_removed;
    sum.landmark_life_sum += s.landmark_life_sum;
    sum.landmark_updates_sum += s.landmark_updates_sum;
    for (int k = 0; k < 6; ++k) {
      sum.landmark_life_histogram[k] += s.landmark_life_histogram[k];
    }
    sum.gps_updates += s.gps_updates;
    sum.gps_rejected += s.gps_rejected;
    sum.gps_nis_sum += s.gps_nis_sum;
    sum.landmarks_in_state = std::max(sum.landmarks_in_state, s.landmarks_in_state);
    landmarks_in_state_sum += s.landmarks_in_state;
    ++images;
  }
};

// Rig calibration relative to the configured values (it moves only when estimated online)
std::string CalibrationText(const VisualInertialOdometryOptions& options, const Estimator& estimator) {
  const Rig& rig = estimator.rig();
  const Eigen::Vector3d dphi = LogSO3(rig.R_ItoC * options.rig.R_ItoC.transpose()) * 180.0 / M_PI;
  const Eigen::Vector3d dp = 100.0 * (rig.p_IinC - options.rig.p_IinC);
  std::ostringstream text;
  text << "time_offset=" << rig.time_offset << " sensor_time_offset=" << rig.sensor_time_offset
       << " extrinsic_rotation_deg=" << Format(dphi) << " extrinsic_translation_cm=" << Format(dp)
       << " camera_params=" << Format(Eigen::Map<const Eigen::VectorXd>(estimator.camera().params.data(),
                                                                           estimator.camera().params.size()));
  // Cameras 1, 2, ...: transform from camera 0 relative to the configured one, and the time offset after camera 0
  for (size_t k = 0; k < rig.cameras.size(); ++k) {
    const RigCamera& camera = rig.cameras[k];
    const RigCamera& configured = options.rig.cameras[k];
    text << " camera" << k + 1 << "_time_offset=" << camera.time_offset << " camera" << k + 1 << "_rotation_deg="
         << Format(Eigen::Vector3d(LogSO3(camera.R_C0toC * configured.R_C0toC.transpose()) * 180.0 / M_PI))
         << " camera" << k + 1 << "_translation_cm="
         << Format(Eigen::Vector3d(100.0 * (camera.p_C0inC - configured.p_C0inC)));
  }
  return text.str();
}

}  // namespace

OdometryPipeline::OdometryPipeline(const VisualInertialOdometryOptions& options, const std::string& dataset_path,
                                   const std::string& output_path)
    : options_(options), dataset_path_(dataset_path), output_path_(output_path) {}

void OdometryPipeline::AddCallback(CallbackType type, std::function<void()> callback) {
  callbacks_[type].push_back(std::move(callback));
}

void OdometryPipeline::Callback(CallbackType type) const {
  const auto it = callbacks_.find(type);
  if (it == callbacks_.end()) {
    return;
  }
  for (const auto& callback : it->second) {
    callback();
  }
}

bool OdometryPipeline::Run() {
  Dataset dataset;
  if (!ReadDataset(dataset_path_, options_.NumCameras(), options_.estimator.gps_enabled, &dataset)) {
    return false;
  }
  if (options_.estimator.gps_enabled && dataset.gps.empty()) {
    LOG_INFO("Dataset {}: no GPS position in gps_data.csv, running without GPS", dataset_path_);
    options_.estimator.gps_enabled = false;
  }
  std::ofstream out;
  if (!output_path_.empty()) {
    out.open(output_path_);
    if (!out) {
      LOG_ERROR("Cannot open the trajectory output {}", output_path_);
      return false;
    }
    out << std::fixed << std::setprecision(9) << std::unitbuf;
  }
  odometry_ = std::make_unique<VisualInertialOdometry>(options_);
  const Estimator& estimator = odometry_->estimator();

  RunTotals totals;
  int initialized_index = -1;
  size_t next_imu = 0;
  size_t next_gps = 0;
  bool gps_frame = false;  // The GPS frame alignment exists
  stop_ = false;

  // The next image is decoded while this one is processed, as a camera driver delivers images
  auto read_async = [](const std::vector<fs::path>& images, size_t i) {
    return std::async(std::launch::async, ReadGrayPng, images[i].string());
  };
  const size_t num_others = dataset.other_images.size();
  std::future<cv::Mat> next_image = read_async(dataset.images, 0);
  std::vector<std::future<cv::Mat>> next_others(num_others);
  for (size_t k = 0; k < num_others; ++k) {
    next_others[k] = read_async(dataset.other_images[k], 0);
  }
  for (size_t i = 0; i < dataset.images.size() && !stop_; ++i) {
    // A live system processes an image once the IMU has passed its capture time (of the last exposed camera, when
    // the cameras have their own image times)
    const double image_time = dataset.image_times[i];
    std::vector<Timestamp> other_times;
    for (const std::vector<double>& times_k : dataset.other_image_times) {
      other_times.push_back(times_k.empty() ? image_time : times_k[i]);
    }
    if (std::all_of(dataset.other_image_times.begin(), dataset.other_image_times.end(),
                    [](const std::vector<double>& times_k) { return times_k.empty(); })) {
      other_times.clear();
    }
    std::vector<bool> other_present;
    if (options_.estimator.imu_time_exposures) {
      for (const auto& camera_images : dataset.other_images) other_present.push_back(!camera_images[i].empty());
    }
    const double capture_time = odometry_->CaptureTime(image_time, other_times, other_present);
    while (next_imu < dataset.imu.size() &&
           (!options_.estimator.imu_time_exposures || next_imu == 0 || dataset.imu[next_imu - 1].timestamp <= capture_time)) {
      const ImuSample& sample = dataset.imu[next_imu++];
      odometry_->AddImu(sample);
      if (odometry_->ImuSampleTime(sample.timestamp) > capture_time) {
        break;
      }
    }
    while (next_gps < dataset.gps.size() &&
           odometry_->ImuSampleTime(dataset.gps[next_gps].timestamp) <= odometry_->CaptureTime(image_time)) {
      odometry_->AddGps(dataset.gps[next_gps++]);
    }
    cv::Mat image = next_image.get();
    std::vector<cv::Mat> others(num_others);
    for (size_t k = 0; k < num_others; ++k) {
      others[k] = next_others[k].get();
    }
    if (i + 1 < dataset.images.size()) {
      next_image = read_async(dataset.images, i + 1);
      for (size_t k = 0; k < num_others; ++k) {
        next_others[k] = read_async(dataset.other_images[k], i + 1);
      }
    }
    if (image.empty()) {
      LOG_ERROR("Cannot read the image {}", dataset.images[i].string());
      return false;
    }
    if (image.cols != options_.camera.width || image.rows != options_.camera.height) {
      cv::resize(image, image, cv::Size(options_.camera.width, options_.camera.height));
    }
    for (size_t k = 0; k < num_others; ++k) {
      const Camera& camera_k = options_.other_cameras[k];
      if (others[k].empty() && !dataset.other_images[k][i].empty()) {
        LOG_ERROR("Cannot read the image {}", dataset.other_images[k][i].string());
        return false;
      }
      if (!others[k].empty() && (others[k].cols != camera_k.width || others[k].rows != camera_k.height)) {
        cv::resize(others[k], others[k], cv::Size(camera_k.width, camera_k.height));
      }
    }
    images_.assign(1, image);
    images_.insert(images_.end(), others.begin(), others.end());
    if (!odometry_->ProcessImage(image_time, image, static_cast<int>(i), others, other_times)) {
      LOG_ERROR("Odometry stopped at image {}: {}", i, odometry_->failure());
      Callback(kFrameCallback);
      return false;
    }

    const FrameReport& report = odometry_->report();
    if (report.initialized) {
      const InitializerResult& init = report.initialization;
      initialized_index = static_cast<int>(i);
      LOG_INFO("Initialized ({}) at image {}: t={:.9f} v={} q_GtoI={} bg={} ba={}", init.method, i, init.timestamp,
               Format(init.v_IinG, 9), Format(init.q_GtoI, 9), Format(init.gyro_bias, 9), Format(init.accel_bias, 9));
      Callback(kInitializedCallback);
    }
    if (report.has_state) {
      const EstimatorStatistics& stats = estimator.statistics();
      totals.Add(stats);
      const Eigen::Quaterniond q_ItoG(jpl::ToRotation(estimator.orientation()).transpose());
      const Eigen::Vector3d& p = estimator.position();
      // With GPS the trajectory is written in the GPS frame, from the first image after the first frame alignment
      Eigen::Vector3d p_out = p;
      Eigen::Quaterniond q_out = q_ItoG;
      gps_frame = gps_frame || estimator.GpsAligned();
      if (gps_frame) {
        const Eigen::AngleAxisd Rz(estimator.gps_yaw(), Eigen::Vector3d::UnitZ());
        p_out = Rz * p + estimator.gps_translation();
        q_out = Rz * q_ItoG;
      }
      if (out.is_open() && (!options_.estimator.gps_enabled || gps_frame)) {
        out << estimator.timestamp() << ' ' << p_out.x() << ' ' << p_out.y() << ' ' << p_out.z() << ' ' << q_out.x()
            << ' ' << q_out.y() << ' ' << q_out.z() << ' ' << q_out.w() << '\n';
      }
      if (estimator.marginalized_keyframe()) {
        Callback(kKeyframeCallback);
      }
      if (i % 100 == 0) {
        LOG_INFO("image={} features={} clones={} candidates={} accepted={} rows={} landmarks={} position={} "
                 "speed={:.3f} {}",
                 i, report.observations.size(), estimator.NumClones(), stats.candidates, stats.accepted,
                 stats.update_rows, stats.landmarks_in_state, Format(p), estimator.velocity().norm(),
                 CalibrationText(options_, estimator));
      }
    }
    Callback(kFrameCallback);
  }

  const EstimatorStatistics& s = totals.sum;
  if (options_.estimator.imu_time_exposures) {
    const auto& rows = estimator.nonzero_exposure_rows();
    for (size_t slot = 0; slot < rows.size(); ++slot) {
      LOG_INFO("Exposure rows: slot={} nonzero={}", slot, rows[slot]);
    }
  }
  const LandmarkTracker::Statistics& found = odometry_->landmark_tracker().statistics();
  auto by_loss = [](const int (&counts)[kNumTrackLosses]) {
    std::ostringstream text;
    for (int k = 0; k < kNumTrackLosses; ++k) {
      text << (k > 0 ? "," : "") << counts[k];
    }
    return text.str();
  };
  LOG_INFO("Run summary: initialized_image={} images_with_state={} candidates={} accepted={} too_few={} "
           "triangulation_failed={} (ill_conditioned={} linear_depth={} refined_depth={} baseline={} not_finite={}) "
           "projection_failed={} gate_rejected={} mean_nis_tested={:.3f} mean_nis_accepted={:.3f}",
           initialized_index, totals.images, s.candidates, s.accepted, s.too_few_measurements, s.triangulation_failed,
           s.triangulation_ill_conditioned, s.triangulation_linear_depth, s.triangulation_refined_depth,
           s.triangulation_baseline, s.triangulation_not_finite, s.projection_failed, s.gate_rejected,
           s.nis_sum / std::max(1, s.gate_tested), s.nis_accepted_sum / std::max(1, s.accepted));
  LOG_INFO("Landmarks: initialized={} updated={} gate_rejected={} lost={} max_in_state={} mean_in_state={:.1f} "
           "relinearized={} dormant={} found_again={} removed={} mean_life={:.2f} "
           "mean_updates={:.1f} life_histogram={},{},{},{},{},{}",
           s.landmarks_initialized, s.landmarks_updated, s.landmarks_gate_rejected, s.landmarks_lost,
           s.landmarks_in_state, totals.landmarks_in_state_sum / std::max(1, totals.images),
           s.landmarks_relinearized, s.landmarks_dormant, s.landmarks_found_again, s.landmarks_removed,
           s.landmark_life_sum / std::max(1, s.landmarks_removed),
           s.landmark_updates_sum / std::max(1, s.landmarks_removed), s.landmark_life_histogram[0],
           s.landmark_life_histogram[1], s.landmark_life_histogram[2], s.landmark_life_histogram[3],
           s.landmark_life_histogram[4], s.landmark_life_histogram[5]);
  LOG_INFO("Landmark tracker: searched={} matched={} conflicts={} added={} merged={} added_by_loss={} "
           "accepted_by_loss={} mean_offset={:.2f}",
           found.searched, found.matched, found.conflicts, found.added, found.merged, by_loss(found.added_by_loss),
           by_loss(found.accepted_by_loss), found.offset_sum / std::max(1, found.added));
  if (initialized_index >= 0) {
    LOG_INFO("Calibration: {}", CalibrationText(options_, estimator));
  }
  if (gps_frame) {
    LOG_INFO("GPS: updates={} gate_rejected={} mean_nis={:.2f} yaw_deg={:.4f} translation={}", s.gps_updates,
             s.gps_rejected, s.gps_nis_sum / std::max(1, s.gps_updates + s.gps_rejected),
             estimator.gps_yaw() * 180.0 / M_PI, Format(estimator.gps_translation(), 9));
  }
  return initialized_index >= 0;
}

}  // namespace vio
