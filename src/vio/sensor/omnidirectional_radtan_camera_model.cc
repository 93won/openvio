// SPDX-License-Identifier: MIT
/**
 * @file      omnidirectional_radtan_camera_model.cc
 * @brief     Implements the omnidirectional camera with radial and tangential lens distortion.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-11-24
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#include "vio/sensor/omnidirectional_radtan_camera_model.h"

#include "vio/sensor/pinhole_radtan_camera_model.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace vio {
namespace {

// The point can be imaged: on the unit sphere, Z_s is above the limit where the projection stops being one to one
bool IsImaged(double xi, const Eigen::Vector3d& point, double norm) {
  return norm > 0.0 && point.z() > -((xi > 1.0) ? 1.0 / xi : xi) * norm;
}

}  // namespace

Eigen::Vector2d OmnidirectionalRadtanCameraModel::Project(int width, int height, const double* params,
                                                          const Eigen::Vector3d& point, double* d_pixel_d_params) {
  (void)width;
  (void)height;
  const double fx = params[0];
  const double fy = params[1];
  const double xi = params[4];
  const double norm = point.norm();
  if (!IsImaged(xi, point, norm)) {
    if (d_pixel_d_params != nullptr) {
      std::fill(d_pixel_d_params, d_pixel_d_params + 2 * kNumParameters, 0.0);
    }
    return Eigen::Vector2d(-1.0, -1.0);
  }
  // x = X_s / (Z_s + xi) = X / (Z + xi |P|)
  const double denominator = point.z() + xi * norm;
  const double x = point.x() / denominator;
  const double y = point.y() / denominator;
  Eigen::Matrix2d J_distort;
  const Eigen::Vector2d d =
      PinholeRadtanCameraModel::Distort(params + 5, x, y, (d_pixel_d_params != nullptr) ? &J_distort : nullptr);
  if (d_pixel_d_params != nullptr) {
    const double r2 = x * x + y * y;
    Eigen::Map<Eigen::Matrix<double, 2, kNumParameters>> D(d_pixel_d_params);
    D.setZero();
    D(0, 0) = d.x();                      // fx
    D(1, 1) = d.y();                      // fy
    D(0, 2) = 1.0;                        // cx
    D(1, 3) = 1.0;                        // cy
    // xi: d (x, y) / d xi = -(x, y) |P| / (Z + xi |P|), then through the distortion
    D.col(4) = Eigen::Vector2d(fx, fy).asDiagonal() * J_distort * Eigen::Vector2d(x, y) * (-norm / denominator);
    D(0, 5) = fx * x * r2;                // k1
    D(1, 5) = fy * y * r2;
    D(0, 6) = fx * x * r2 * r2;           // k2
    D(1, 6) = fy * y * r2 * r2;
    D(0, 7) = fx * 2.0 * x * y;           // p1
    D(1, 7) = fy * (r2 + 2.0 * y * y);
    D(0, 8) = fx * (r2 + 2.0 * x * x);    // p2
    D(1, 8) = fy * 2.0 * x * y;
  }
  return Eigen::Vector2d(fx * d.x() + params[2], fy * d.y() + params[3]);
}

Eigen::Vector3d OmnidirectionalRadtanCameraModel::Unproject(int width, int height, const double* params,
                                                            const Eigen::Vector2d& pixel) {
  (void)width;
  (void)height;
  const double xi = params[4];
  const Eigen::Vector2d target((pixel.x() - params[2]) / params[0], (pixel.y() - params[3]) / params[1]);
  Eigen::Vector2d u = target;
  for (int iteration = 0; iteration < 20; ++iteration) {
    Eigen::Matrix2d J;
    const Eigen::Vector2d e = PinholeRadtanCameraModel::Distort(params + 5, u.x(), u.y(), &J) - target;
    const Eigen::Vector2d step = J.partialPivLu().solve(e);
    u -= step;
    if (step.squaredNorm() < 1e-24) {
      break;
    }
  }
  // Back to the unit sphere: P_s = (s x, s y, s - xi) with s = (xi + sqrt(1 + (1 - xi^2) r^2)) / (1 + r^2), the
  // positive root of |P_s| = 1 (the root is zero at the edge of what the model images)
  const double r2 = u.squaredNorm();
  const double s = (xi + std::sqrt(std::max(0.0, 1.0 + (1.0 - xi * xi) * r2))) / (1.0 + r2);
  return Eigen::Vector3d(s * u.x(), s * u.y(), s - xi).normalized();
}

bool OmnidirectionalRadtanCameraModel::ProjectionJacobian(int width, int height, const double* params,
                                                          const Eigen::Vector3d& point,
                                                          Eigen::Matrix<double, 2, 3>* J) {
  (void)width;
  (void)height;
  const double xi = params[4];
  const double norm = point.norm();
  if (!IsImaged(xi, point, norm)) {
    return false;
  }
  // x = X / D, y = Y / D with D = Z + xi |P| and d D / d P = (xi X / |P|, xi Y / |P|, 1 + xi Z / |P|)
  const double denominator = point.z() + xi * norm;
  const double x = point.x() / denominator;
  const double y = point.y() / denominator;
  const Eigen::RowVector3d d_denominator(xi * point.x() / norm, xi * point.y() / norm, 1.0 + xi * point.z() / norm);
  Eigen::Matrix<double, 2, 3> J_normalized;  // d (x, y) / d point
  J_normalized.row(0) = (Eigen::RowVector3d(1.0, 0.0, 0.0) - x * d_denominator) / denominator;
  J_normalized.row(1) = (Eigen::RowVector3d(0.0, 1.0, 0.0) - y * d_denominator) / denominator;
  Eigen::Matrix2d J_distort;
  PinholeRadtanCameraModel::Distort(params + 5, x, y, &J_distort);
  *J = Eigen::Vector2d(params[0], params[1]).asDiagonal() * J_distort * J_normalized;
  return true;
}

double OmnidirectionalRadtanCameraModel::PixelsPerRadian(int width, int height, const double* params) {
  (void)width;
  (void)height;
  return std::sqrt(params[0] * params[1]) / (1.0 + params[4]);
}

Eigen::Vector3f OmnidirectionalRadtanCameraModel::PixelToRay(int width, int height, const double* params,
                                                             const cv::Point2f& pixel) {
  return Unproject(width, height, params, Eigen::Vector2d(pixel.x, pixel.y)).cast<float>();
}

cv::Point2f OmnidirectionalRadtanCameraModel::RayToPixel(int width, int height, const double* params,
                                                         const Eigen::Vector3f& ray) {
  const Eigen::Vector2d uv = Project(width, height, params, ray.cast<double>(), nullptr);
  return cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
}

}  // namespace vio
