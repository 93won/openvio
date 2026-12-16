// SPDX-License-Identifier: MIT
/**
 * @file      visual_inertial_odometry.cc
 * @brief     Implements the odometry engine.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-09-28
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#include "vio/odometry/visual_inertial_odometry.h"

#include "vio/geometry/lie_group.h"
#include "vio/util/logging.h"

#include <cmath>

namespace vio {
namespace {

// The camera images a ray at a pixel it tracks
bool Sees(const Camera& camera, const Eigen::Vector3d& ray) {
  const cv::Point2f pixel = camera.RayToPixel(ray.cast<float>());
  return std::isfinite(pixel.x) && std::isfinite(pixel.y) && pixel.x >= 0.0f && pixel.y >= 0.0f &&
         pixel.x < static_cast<float>(camera.width) && pixel.y < static_cast<float>(camera.height) &&
         camera.IsTrackable(pixel);
}

}  // namespace

Eigen::Matrix3d VisualInertialOdometryOptions::Rotation(int a, int b) const {
  // R_CatoCb = R_C0toCb R_C0toCa^T
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d& R_C0toCa = (a == 0) ? I : rig.cameras[a - 1].R_C0toC;
  const Eigen::Matrix3d& R_C0toCb = (b == 0) ? I : rig.cameras[b - 1].R_C0toC;
  return (a == 0) ? R_C0toCb : Eigen::Matrix3d(R_C0toCb * R_C0toCa.transpose());
}

std::vector<int> VisualInertialOdometryOptions::TrackingCameras() const {
  std::vector<int> tracking;
  for (int k = 1; k < NumCameras(); ++k) {
    bool seen = false;
    for (int j = 0; j < k && !seen; ++j) {
      seen = Sees(CameraOf(j), Rotation(k, j) * Eigen::Vector3d::UnitZ());
    }
    if (!seen) {
      tracking.push_back(k);
    }
  }
  return tracking;
}

bool VisualInertialOdometryOptions::Check() const {
  if (!camera.Check()) {
    return false;
  }
  REQUIRE_OPTION(camera.NumSensors() <= 2);
  REQUIRE_OPTION(rig.cameras.size() == other_cameras.size());
  for (size_t k = 0; k < other_cameras.size(); ++k) {
    // Several cameras: single-sensor cameras (the two-lens 360-degree camera is not combined with others)
    if (!other_cameras[k].Check()) {
      return false;
    }
    REQUIRE_OPTION(camera.NumSensors() == 1 && other_cameras[k].NumSensors() == 1);
    REQUIRE_OPTION(rig.cameras[k].p_C0inC.norm() > 0.0);
  }
  REQUIRE_OPTION(estimator.camera_param_sigma == 0.0 || camera.NumOnlineParams() > 0);
  REQUIRE_OPTION(imu_noise.gyro > 0.0 && imu_noise.accel > 0.0);
  REQUIRE_OPTION(imu_noise.gyro_walk > 0.0 && imu_noise.accel_walk > 0.0);
  REQUIRE_OPTION(gravity_magnitude > 0.0);
  return feature_tracker.Check() && landmark_tracker.Check() && initializer.Check() && estimator.Check();
}

// The initializer and the startup calibration use the camera without the online corrections of its model (the
// estimator refines them after the initialization)
VisualInertialOdometry::VisualInertialOdometry(const VisualInertialOdometryOptions& options)
    : options_(options),
      feature_tracker_(options.feature_tracker, options.camera, 0,
                       1 + static_cast<int>(options.TrackingCameras().size())),
      landmark_tracker_(options.landmark_tracker, options.camera),
      initializer_(options.initializer, options.camera.Plain(), options.rig, options.imu_noise,
                   options.gravity_magnitude, options.other_cameras),
      startup_calibration_(std::make_unique<StartupCalibration>(options.camera.Plain(), options.rig,
                                                                options.estimator.imu_time_exposures)),
      estimator_(options.estimator, options.camera, options.rig, options.imu_noise, options.gravity_magnitude,
                 options.other_cameras) {
  // While initializing, the tracker targets the initializer's feature count
  feature_tracker_.SetMaxFeatures(options.initializer.max_features);

  // The trackers share the feature ids: tracker m of M starts at m and steps by M
  const std::vector<int> tracking = options.TrackingCameras();
  const int num_trackers = 1 + static_cast<int>(tracking.size());
  for (size_t m = 0; m < tracking.size(); ++m) {
    const int k = tracking[m];
    Rig rig_k;  // The startup calibration of camera k needs its rotation from the IMU only
    rig_k.R_ItoC = options.rig.cameras[k - 1].R_C0toC * options.rig.R_ItoC;
    const Camera& camera_k = options.other_cameras[k - 1];
    camera_trackers_.push_back(
        {k, FeatureTracker(options.feature_tracker, camera_k, static_cast<int>(m) + 1, num_trackers), nullptr,
         std::make_unique<StartupCalibration>(camera_k, rig_k, options.estimator.imu_time_exposures)});
  }

  // A tracking camera a is matched into a camera b after it when b sees a ray of a grid over the image of a, and the
  // two images have one size (the match is an optical flow between the two images)
  constexpr int kGrid = 8;
  std::vector<int> from{0};
  from.insert(from.end(), tracking.begin(), tracking.end());
  for (int a : from) {
    const Camera& camera_a = options.CameraOf(a);
    for (int b = a + 1; b < options.NumCameras(); ++b) {
      const Eigen::Matrix3d R = options.Rotation(a, b);
      const Camera& camera_b = options.CameraOf(b);
      const bool same_size = camera_a.width == camera_b.width && camera_a.height == camera_b.height;
      bool shared = false;
      for (int i = 0; same_size && i < kGrid * kGrid && !shared; ++i) {
        const cv::Point2f pixel((i % kGrid + 0.5f) * camera_a.width / kGrid,
                                (i / kGrid + 0.5f) * camera_a.height / kGrid);
        shared = camera_a.IsTrackable(pixel) && Sees(camera_b, R * camera_a.PixelToRay(pixel).cast<double>());
      }
      if (shared) {
        // p_Cb = R_C0toCb p_C0 + p_C0inCb and p_C0 = R_C0toCa^T (p_Ca - p_C0inCa): p_CainCb = p_C0inCb - R p_C0inCa
        Eigen::Vector3d p_C0inCa = Eigen::Vector3d::Zero();
        if (a > 0) {
          p_C0inCa = options.rig.cameras[a - 1].p_C0inC;
        }
        camera_pairs_.push_back({a, b, R, options.rig.cameras[b - 1].p_C0inC - R * p_C0inCa});
      }
    }
  }
}

void VisualInertialOdometry::AddImu(const ImuSample& sample) {
  ImuSample imu = sample;
  imu.timestamp = ImuSampleTime(sample.timestamp);
  if (!estimator_.IsInitialized()) {
    initializer_.AddImu(imu);
    startup_calibration_->AddImu(imu);
    for (CameraTracker& camera_tracker : camera_trackers_) {
      camera_tracker.startup_calibration->AddImu(imu);
    }
  }
  estimator_.AddImu(imu);
}

bool VisualInertialOdometry::ProcessImage(Timestamp image_time, const cv::Mat& image, int index,
                                          const std::vector<cv::Mat>& other_images,
                                          const std::vector<Timestamp>& other_timestamps) {
  const double timestamp = ImageStampTime(image_time);
  std::vector<double> camera_dt;
  for (Timestamp other : other_timestamps) {
    camera_dt.push_back(other - image_time);
  }
  report_ = FrameReport();
  report_.index = index;
  report_.timestamp = timestamp;

  // Track features, then find lost landmarks at their predicted pixels
  auto frame = std::make_shared<Frame>(timestamp, index, image);
  feature_tracker_.TrackFeatures(frame.get(), previous_.get());
  cv::Mat image_f;
  const bool lens_exposures = options_.estimator.imu_time_exposures && options_.camera.NumSensors() > 1;
  const bool find_landmarks = options_.estimator.landmark_dormant_time > 0.0 && estimator_.IsInitialized();
  if (find_landmarks) {
    image.convertTo(image_f, CV_32F);
    Eigen::Matrix3d R_GtoC;
    Eigen::Matrix3d second;
    const auto predictions = estimator_.PredictLandmarks(timestamp, &R_GtoC, lens_exposures ? &second : nullptr);
    landmark_tracker_.FindLandmarks(predictions, R_GtoC, image_f, feature_tracker_, frame.get(),
                                    lens_exposures ? &second : nullptr);
  }
  std::vector<PixelObservation> observations;  // Of camera 0
  observations.reserve(frame->features().size());
  for (const auto& feature : frame->features()) {
    observations.push_back({feature->id, Eigen::Vector2d(feature->pixel.x, feature->pixel.y)});
  }
  previous_ = frame;
  report_.observations = observations;

  // The other tracking cameras track their own features
  auto image_of = [&](int k) {
    return (k == 0) ? image : (k <= static_cast<int>(other_images.size()) ? other_images[k - 1] : cv::Mat());
  };
  std::vector<std::shared_ptr<Frame>> frames(options_.NumCameras());  // Frame of every camera tracked in this image
  frames[0] = frame;
  for (CameraTracker& camera_tracker : camera_trackers_) {
    const int k = camera_tracker.camera;
    if (image_of(k).empty()) {
      continue;
    }
    const double own_time = options_.estimator.imu_time_exposures && k <= static_cast<int>(other_timestamps.size())
                                ? ImageStampTime(other_timestamps[k - 1]) : timestamp;
    frames[k] = std::make_shared<Frame>(own_time, index, image_of(k));
    camera_tracker.tracker.TrackFeatures(frames[k].get(), camera_tracker.previous.get());
    camera_tracker.previous = frames[k];
    std::vector<PixelObservation> tracked;
    for (const auto& feature : frames[k]->features()) {
      tracked.push_back({feature->id, Eigen::Vector2d(feature->pixel.x, feature->pixel.y), k});
    }
    report_.observations.insert(report_.observations.end(), tracked.begin(), tracked.end());
    if (camera_tracker.startup_calibration) {
      camera_tracker.startup_calibration->AddImage(own_time, tracked);
    }
  }

  // Several cameras: the pixels of the features in the other cameras that see them join the tracked ones (of all
  // tracking cameras, or of camera 0 only). A match within the minimum feature distance of a feature that the other
  // camera tracks itself is dropped (the same image point would be used twice). The report keeps the matches.
  auto with_matches = [&](std::vector<PixelObservation> all, bool camera0_only) {
    const double min_distance2 = options_.feature_tracker.min_distance * options_.feature_tracker.min_distance;
    std::vector<CameraPose> poses;
    std::vector<double> exposures;
    const Rig& rig = estimator_.rig();
    if (options_.estimator.imu_time_exposures && !camera_pairs_.empty()) {
      for (int k = 0; k < options_.NumCameras(); ++k) {
        const double own = k > 0 && k <= static_cast<int>(camera_dt.size()) ? camera_dt[k - 1] : 0.0;
        const double offset = rig.time_offset + (k == 0 ? 0.0 : rig.cameras[k - 1].time_offset);
        exposures.push_back(timestamp + (own + offset));
        if (estimator_.IsInitialized()) {
          poses.push_back(estimator_.PredictCameraPose(k, exposures.back()));
        }
      }
    }
    for (const CameraPair& pair : camera_pairs_) {
      if ((camera0_only && pair.from != 0) || !frames[pair.from] || image_of(pair.to).empty()) {
        continue;
      }
      const FeatureTracker* tracker = &feature_tracker_;
      for (const CameraTracker& camera_tracker : camera_trackers_) {
        if (camera_tracker.camera == pair.from) {
          tracker = &camera_tracker.tracker;
        }
      }
      Eigen::Matrix3d R = pair.R;
      Eigen::Vector3d p = pair.p;
      if (!poses.empty()) {
        const CameraPose& from = poses[pair.from];
        const CameraPose& to = poses[pair.to];
        R = to.R_GtoC * from.R_GtoC.transpose();
        p = to.R_GtoC * (from.p_CinG - to.p_CinG);
      } else if (!exposures.empty() && exposures[pair.from] != exposures[pair.to]) {
        // The gyro already measures relative attitude before initialization. The IMU translation
        // between the exposures is still unknown; use the calibrated lever arms about its origin.
        const auto rotation = initializer_.ExposureRotation(exposures[pair.from], exposures[pair.to]);
        if (!rotation) continue;
        R = rig.ImuToCameraRotation(pair.to) * *rotation * rig.ImuToCameraRotation(pair.from).transpose();
        p = rig.ImuPositionInCamera(pair.to) - R * rig.ImuPositionInCamera(pair.from);
      }
      for (const PixelObservation& match : tracker->MatchCamera(*frames[pair.from], image_of(pair.to), pair.to,
                                                                options_.CameraOf(pair.to), R, p)) {
        bool taken = false;
        for (size_t i = 0; frames[pair.to] && i < frames[pair.to]->features().size() && !taken; ++i) {
          const cv::Point2f& own = frames[pair.to]->features()[i]->pixel;
          taken = (match.pixel - Eigen::Vector2d(own.x, own.y)).squaredNorm() < min_distance2;
        }
        if (!taken) {
          all.push_back(match);
          report_.matches.push_back(match);
        }
      }
    }
    return all;
  };

  // Initialize; the initialization image itself is not used by the estimator
  if (!estimator_.IsInitialized()) {
    startup_calibration_->AddImage(timestamp, observations);
    std::vector<double> exposure_offsets;
    if (options_.estimator.imu_time_exposures) {
      const Rig& rig = estimator_.rig();
      exposure_offsets = {rig.time_offset, rig.time_offset + rig.sensor_time_offset};
      for (size_t k = 0; options_.initializer.use_stereo && k < rig.cameras.size(); ++k) {
        double offset = 0.0;
        if (k < other_images.size() && !other_images[k].empty()) {
          offset = rig.time_offset + rig.cameras[k].time_offset + (k < camera_dt.size() ? camera_dt[k] : 0.0);
        }
        exposure_offsets.push_back(offset);
      }
    }
    initializer_.AddImage(timestamp, options_.initializer.use_stereo ? with_matches(observations, true) : observations,
                          exposure_offsets);
    init_result_ = initializer_.TryInitialize();
    report_.initialization = init_result_;
    if (init_result_.success) {
      estimator_.Initialize(init_result_.timestamp, init_result_.q_GtoI, init_result_.p_IinG, init_result_.v_IinG,
                            init_result_.gyro_bias, init_result_.accel_bias, init_result_.covariance);

      // Start the estimated time offsets at what the images seen so far say
      double offset0 = 0.0;
      double offset1 = 0.0;
      const bool imu_clock = options_.estimator.imu_time_exposures;
      const double prior0 = imu_clock ? options_.rig.time_offset : 0.0;
      const double prior1 = imu_clock ? prior0 + options_.rig.sensor_time_offset : 0.0;
      const bool has_offsets = startup_calibration_->EstimateSensorTimeOffsets(&offset0, &offset1, prior0, prior1);
      if (options_.estimator.time_offset_sigma > 0.0) {
        if (has_offsets) {
          if (options_.camera.NumSensors() > 1) {
            estimator_.SetTimeOffsets(offset0, offset1 - offset0);
            LOG_INFO("Startup sensor time offsets: sensor 0 {:.2f} ms, sensor 1 {:.2f} ms", 1e3 * offset0,
                     1e3 * offset1);
          } else {
            // One sensor: no offset of a second sensor
            estimator_.SetTimeOffsets(offset0, 0.0);
            LOG_INFO("Startup time offset: {:.2f} ms", 1e3 * offset0);
          }
        } else {
          LOG_INFO("Startup sensor time offsets: not observable yet, starting at zero");
        }
      }
      // The same for every other tracking camera, relative to camera 0
      for (CameraTracker& camera_tracker : camera_trackers_) {
        double offset = 0.0;
        double unused = 0.0;
        const double camera_prior = imu_clock ? prior0 + options_.rig.cameras[camera_tracker.camera - 1].time_offset : 0.0;
        if (options_.estimator.camera_time_offset_sigma > 0.0 && (imu_clock || has_offsets) &&
            camera_tracker.startup_calibration->EstimateSensorTimeOffsets(&offset, &unused, camera_prior)) {
          const double relative = offset - (imu_clock ? estimator_.rig().time_offset : offset0);
          estimator_.SetCameraTimeOffset(camera_tracker.camera, relative);
          LOG_INFO("Startup time offset of camera {}: {:.2f} ms after camera 0", camera_tracker.camera,
                   1e3 * relative);
        }
        camera_tracker.startup_calibration.reset();
      }
      // Accel-bias component along gravity when the data start at rest
      if (options_.initializer.rest_accel_bias_sigma > 0.0) {
        Eigen::Vector3d direction;
        double bias = 0.0;
        double elapsed = 0.0;
        if (startup_calibration_->EstimateRestAccelBias(options_.gravity_magnitude, estimator_.velocity().z(),
                                                        &direction, &bias, &elapsed)) {
          estimator_.UpdateAccelBiasComponent(direction, bias, options_.initializer.rest_accel_bias_sigma);
          LOG_INFO("Accel bias along gravity from rest: {:.3f} m/s^2 over {:.1f} s", bias, elapsed);
        }
      }
      startup_calibration_.reset();

      feature_tracker_.SetMaxFeatures(options_.feature_tracker.max_features);
      report_.initialized = true;
    }
    return true;
  }
  report_.initialization = init_result_;

  // Cameras with their own image times: exposure after the camera-0 image
  report_.has_state = estimator_.ProcessImage(timestamp, with_matches(report_.observations, false), camera_dt);
  if (report_.has_state && find_landmarks) {
    std::vector<int> landmark_ids;
    for (const auto& landmark : estimator_.Landmarks()) {
      landmark_ids.push_back(landmark.first);
    }
    std::vector<int> updated_ids;
    for (const auto& track : estimator_.track_reports()) {
      if (track.outcome == TrackOutcome::kLandmark) {
        updated_ids.push_back(track.id);
      }
    }
    Eigen::Matrix3d R_CtoG =
        (estimator_.rig().R_ItoC * jpl::ToRotation(estimator_.orientation())).transpose();
    Eigen::Matrix3d second;
    if (options_.estimator.imu_time_exposures) {
      const double front = timestamp + estimator_.rig().time_offset;
      R_CtoG = estimator_.PredictCameraPose(0, front).R_GtoC.transpose();
      if (lens_exposures)
        second = estimator_.PredictCameraPose(0, front + estimator_.rig().sensor_time_offset).R_GtoC.transpose();
    }
    landmark_tracker_.UpdatePatches(*frame, image_f, landmark_ids, updated_ids, R_CtoG,
                                    lens_exposures ? &second : nullptr);
  }
  return report_.has_state;
}

}  // namespace vio
