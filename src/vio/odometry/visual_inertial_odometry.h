// SPDX-License-Identifier: MIT
/**
 * @file      visual_inertial_odometry.h
 * @brief     Odometry engine: one image through tracking, initialization and estimation in a fixed order.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-09-28
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 *
 * Per image: track features; find lost landmarks at their predicted pixels (once initialized); before the
 * initialization, feed the startup calibration and the initializer and try to initialize (the initialization image
 * itself is not used by the estimator); afterwards, the estimator processes the image and the landmark patches are
 * stored. The IMU must be added up to one sample past CaptureTime() of the image before ProcessImage().
 *
 * Several cameras (other_cameras configured): a camera whose optical axis no camera before it sees tracks its own
 * features (the side cameras of a car; the second camera of a forward stereo pair does not). After the
 * initialization, every feature of a tracking camera is also matched in the images of the cameras after it that share
 * its view and its image size, and the estimator gets all pixels; landmark search and initialization use camera 0
 * (with initializer.use_stereo the initializer also gets the matches of the camera-0 features, from the first image).
 */

#pragma once

#include "vio/estimators/estimator.h"
#include "vio/estimators/initializer.h"
#include "vio/estimators/startup_calibration.h"
#include "vio/feature/feature_tracker.h"
#include "vio/feature/landmark_tracker.h"
#include "vio/scene/camera.h"
#include "vio/scene/frame.h"
#include "vio/sensor/rig.h"
#include "vio/util/types.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace vio {

struct VisualInertialOdometryOptions {
  Camera camera;
  std::vector<Camera> other_cameras;  // Cameras 1, 2, ... of a rig of several cameras (rig.cameras: their poses)
  Rig rig;
  ImuNoise imu_noise;
  double gravity_magnitude = 9.81;  // [m/s^2]
  FeatureTrackerOptions feature_tracker;
  LandmarkTrackerOptions landmark_tracker;
  InitializerOptions initializer;
  EstimatorOptions estimator;

  int NumCameras() const { return 1 + static_cast<int>(other_cameras.size()); }
  const Camera& CameraOf(int k) const { return k == 0 ? camera : other_cameras[k - 1]; }
  // Rotation from camera a to camera b
  Eigen::Matrix3d Rotation(int a, int b) const;
  // Cameras k >= 1 that track their own features: no camera before them sees their optical axis
  std::vector<int> TrackingCameras() const;
  bool Check() const;
};

// What happened with the last image
struct FrameReport {
  int index = -1;                               // Image index
  Timestamp timestamp = 0.0;                    // Image time [s]
  bool initialized = false;                     // The estimator was initialized with this image
  bool has_state = false;                       // The estimator processed this image (its state is valid)
  std::vector<PixelObservation> observations;   // Tracked features of the image: of camera 0, then of the other
                                                // tracking cameras
  std::vector<PixelObservation> matches;        // Their pixels in the other cameras that see them (same ids)
  InitializerResult initialization;             // Last initialization attempt
};

class VisualInertialOdometry {
 public:
  explicit VisualInertialOdometry(const VisualInertialOdometryOptions& options);

  // Add one IMU sample (IMU clock)
  void AddImu(const ImuSample& sample);

  // Add one GPS position (IMU clock), before the ProcessImage() of the first image exposed after it
  void AddGps(GpsSample sample) {
    sample.timestamp = ImuSampleTime(sample.timestamp);
    estimator_.AddGps(sample);
  }

  /**
   * @brief Process one image
   * @param timestamp Image time (camera clock) [s]
   * @param image Grayscale image at the camera resolution
   * @param index Image index
   * @param other_images Several cameras: grayscale images of the cameras 1, 2, ... taken with image (an empty image,
   *                     or a shorter list: none of that camera)
   * @param other_timestamps Their own image times (camera clock) [s], when the cameras are not exposed together (a
   *                         shorter list: exposed with image, up to the rig's time offset)
   * @return false if the estimator stopped (see failure())
   */
  bool ProcessImage(Timestamp timestamp, const cv::Mat& image, int index,
                    const std::vector<cv::Mat>& other_images = {},
                    const std::vector<Timestamp>& other_timestamps = {});

  // IMU time on the camera clock
  Timestamp ToCameraClock(Timestamp imu_time) const { return imu_time - options_.rig.clock_offset; }

  // Sensor inputs expressed on the estimator's clock. The IMU exposure model uses the native IMU timeline.
  Timestamp ImuSampleTime(Timestamp t) const {
    return options_.estimator.imu_time_exposures ? t : ToCameraClock(t);
  }
  Timestamp ImageStampTime(Timestamp t) const {
    return options_.estimator.imu_time_exposures ? t + options_.rig.clock_offset : t;
  }

  // Latest required IMU sample time in estimator coordinates. For IMU-time exposures, other_present[k]
  // excludes missing camera images from the wait. Omit it when all configured cameras contributed an image.
  Timestamp CaptureTime(Timestamp image_time, const std::vector<Timestamp>& other_timestamps = {},
                        const std::vector<bool>& other_present = {}) const {
    double latest = std::max(0.0, estimator_.rig().sensor_time_offset);
    for (size_t k = 0; k < estimator_.rig().cameras.size(); ++k) {
      if (options_.estimator.imu_time_exposures && k < other_present.size() && !other_present[k]) continue;
      const double own = (k < other_timestamps.size()) ? other_timestamps[k] - image_time : 0.0;
      latest = std::max(latest, estimator_.rig().cameras[k].time_offset + own);
    }
    if (options_.estimator.imu_time_exposures) {
      return ImageStampTime(image_time) + std::max(0.0, estimator_.rig().time_offset + latest);
    }
    return image_time + estimator_.rig().time_offset + latest;
  }

  const FrameReport& report() const { return report_; }
  const Estimator& estimator() const { return estimator_; }
  const LandmarkTracker& landmark_tracker() const { return landmark_tracker_; }
  const std::string& failure() const { return estimator_.failure(); }

 private:
  // A camera k >= 1 that tracks its own features
  struct CameraTracker {
    int camera;
    FeatureTracker tracker;
    std::shared_ptr<Frame> previous;                          // Previous frame (tracking)
    std::unique_ptr<StartupCalibration> startup_calibration;  // Until the initialization
  };

  // Features of camera `from` are matched in the image of camera `to` (p_to = R p_from + p)
  struct CameraPair {
    int from;
    int to;
    Eigen::Matrix3d R;
    Eigen::Vector3d p;
  };

  VisualInertialOdometryOptions options_;
  FeatureTracker feature_tracker_;
  std::vector<CameraTracker> camera_trackers_;
  std::vector<CameraPair> camera_pairs_;
  LandmarkTracker landmark_tracker_;
  Initializer initializer_;
  std::unique_ptr<StartupCalibration> startup_calibration_;  // Until the initialization
  Estimator estimator_;
  std::shared_ptr<Frame> previous_;                          // Previous frame (tracking)
  InitializerResult init_result_;                            // Last initialization attempt
  FrameReport report_;
};

}  // namespace vio
