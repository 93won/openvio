// SPDX-License-Identifier: MIT
/**
 * @file      omnidirectional_radtan_camera_model.h
 * @brief     Omnidirectional camera: projection through a unit sphere, with radial and tangential lens distortion.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-11-24
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 *
 * Camera frame: x right, y down, z forward. Parameters [fx, fy, cx, cy, xi, k1, k2, p1, p2], all calibrated (none is
 * refined online). A point is projected onto the unit sphere, P_s = P / |P|, and from there through a center at
 * distance xi behind the sphere center (the mirror parameter):
 *   x = X_s / (Z_s + xi),  y = Y_s / (Z_s + xi)
 * then distorted as in the pinhole model with radial-tangential distortion (k1, k2, p1, p2), and
 * u = fx x_d + cx, v = fy y_d + cy (Mei and Rives 2007; see doc/references.md). xi = 0 is the pinhole projection. The
 * model images a point up to the angle from the optical axis where the projection stops being one to one:
 * Z_s > -1 / xi for xi > 1, Z_s > -xi otherwise (beyond 90 degrees for xi > 0). The ray of a pixel inverts the
 * distortion by Gauss-Newton and lifts the point back to the sphere.
 */

#pragma once

#include "vio/sensor/camera_model.h"

#include <Eigen/Core>
#include <opencv2/core/types.hpp>

namespace vio {

struct OmnidirectionalRadtanCameraModel : public CameraModelBase<OmnidirectionalRadtanCameraModel> {
  static constexpr CameraModelId kId = CameraModelId::kOmnidirectionalRadtan;
  static constexpr const char* kName = "OMNIDIRECTIONAL_RADTAN";
  static constexpr int kNumParameters = 9;           // fx, fy, cx, cy, xi, k1, k2, p1, p2
  static constexpr int kNumOnlineParams = 0;         // All calibrated
  static constexpr int kNumSensors = 1;
  static constexpr bool kWrapsHorizontally = false;

  // No online corrections: the calibrated parameters
  static void PlainParams(double* params) { (void)params; }

  // ============ Estimation (double precision) ============

  /**
   * @brief Pixel of a point in the camera frame; (-1, -1), outside the image, for a point the model cannot image
   * @param d_pixel_d_params Output d pixel / d params [2 x 9, column-major] (null: not computed)
   */
  static Eigen::Vector2d Project(int width, int height, const double* params, const Eigen::Vector3d& point,
                                 double* d_pixel_d_params);

  // Unit ray of a pixel
  static Eigen::Vector3d Unproject(int width, int height, const double* params, const Eigen::Vector2d& pixel);

  /**
   * @brief d pixel / d point
   * @return false for a point the model cannot image
   */
  static bool ProjectionJacobian(int width, int height, const double* params, const Eigen::Vector3d& point,
                                 Eigen::Matrix<double, 2, 3>* J);

  static Eigen::Vector2d Residual(int width, int height, const Eigen::Vector2d& measured,
                                  const Eigen::Vector2d& predicted) {
    (void)width;
    (void)height;
    return measured - predicted;
  }

  static int SensorOf(const Eigen::Vector3d& ray) {
    (void)ray;
    return 0;
  }

  // At the image center a ray at the small angle a is imaged at a / (1 + xi): sqrt(fx fy) / (1 + xi)
  static double PixelsPerRadian(int width, int height, const double* params);

  // ============ Tracking front end (single precision) ============

  static Eigen::Vector3f PixelToRay(int width, int height, const double* params, const cv::Point2f& pixel);
  static cv::Point2f RayToPixel(int width, int height, const double* params, const Eigen::Vector3f& ray);
};

}  // namespace vio
