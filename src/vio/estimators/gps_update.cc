// SPDX-License-Identifier: MIT
/**
 * @file      gps_update.cc
 * @brief     Estimator: updates with GPS positions and the alignment of the world frame with the GPS frame.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-11-24
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 *
 * A GPS position measures the antenna in the GPS frame (x east, y north, z up):
 *   z = Rz(yaw) a + t + n,  a = p_IinG + R_ItoG l  (l: antenna in the IMU frame).
 * The world frame G is gravity aligned with an arbitrary heading and origin, which the visual-inertial states do not
 * observe: yaw and t are states with covariance, so a GPS residual is shared between the pose and the alignment by
 * their correlations. With R_GtoI = Exp(-dtheta) R_hat, p = p_hat + dp, yaw = yaw_hat + dyaw, t = t_hat + dt and
 * d Rz(yaw) / d yaw = Rz [e_z]x:
 *   dz / d dtheta = -Rz R_hat^T [l]x,  dz / d dp = Rz,  dz / d dyaw = Rz (e_z x a),  dz / d dt = I.
 */

#include "vio/estimators/estimator.h"

#include "vio/geometry/lie_group.h"
#include "vio/util/logging.h"

#include <Eigen/Geometry>

#include <cmath>

namespace vio {

bool Estimator::ProcessGps(double t_capture) {
  // A position closer than 1 ms to the exposure is not used: its update may move the time offset, and the exposure
  // must stay after the state time
  for (; !gps_.empty() && gps_.front().timestamp < t_capture - 1e-3; gps_.pop_front()) {
    const GpsSample& sample = gps_.front();
    if (sample.timestamp <= time_) {
      continue;
    }
    Eigen::Vector3d w;
    if (!PropagateTo(sample.timestamp, &w)) {
      return false;
    }
    const Eigen::Matrix3d R_ItoG = jpl::ToRotation(q_).transpose();
    const Eigen::Vector3d antenna = p_ + R_ItoG * options_.gps_lever_arm;
    const double variance = sample.sigma * sample.sigma;
    const int g = GpsIndex();

    if (!gps_aligned_) {
      // Least-squares yaw and translation over the pairs (antenna in G, GPS position) so far: the yaw turns the
      // horizontal offsets from the mean of one set onto those of the other
      gps_pairs_.emplace_back(antenna, sample);
      const double n = static_cast<double>(gps_pairs_.size());
      Eigen::Vector3d mean_a = Eigen::Vector3d::Zero();
      Eigen::Vector3d mean_z = Eigen::Vector3d::Zero();
      double mean_variance = 0.0;
      for (const auto& pair : gps_pairs_) {
        mean_a += pair.first / n;
        mean_z += pair.second.position / n;
        mean_variance += pair.second.sigma * pair.second.sigma / n;
      }
      double cross = 0.0;
      double dot = 0.0;
      double spread = 0.0;
      for (const auto& pair : gps_pairs_) {
        const Eigen::Vector3d da = pair.first - mean_a;
        const Eigen::Vector3d dz = pair.second.position - mean_z;
        cross += da.x() * dz.y() - da.y() * dz.x();
        dot += da.x() * dz.x() + da.y() * dz.y();
        spread += da.head<2>().squaredNorm();
      }
      const double yaw = std::atan2(cross, dot);
      const Eigen::Matrix3d Rz = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();

      // Noise of a pair: the GPS noise, or what the fit leaves (3 n equations, 4 unknowns) when that is more (the
      // antenna positions carry the error of the odometry between them). The fit gives the heading with the variance
      // noise / sum |da|^2: it is known once the positions are spread far enough against the noise.
      double residual = 0.0;
      for (const auto& pair : gps_pairs_) {
        residual += (pair.second.position - mean_z - Rz * (pair.first - mean_a)).squaredNorm();
      }
      mean_variance = std::max(mean_variance, residual / (3.0 * n - 4.0));
      const double max_sigma = options_.gps_max_alignment_heading_sigma;
      if (n < 2.0 || !(mean_variance < max_sigma * max_sigma * spread)) {
        continue;
      }
      const double yaw_variance = mean_variance / spread;
      gps_yaw_ = yaw;
      gps_translation_ = mean_z - Rz * mean_a;

      // t = mean_z - Rz(yaw) mean_a: dt = d mean_z + J dyaw with J = -Rz (e_z x mean_a)
      const Eigen::Vector3d J = -Rz * Eigen::Vector3d::UnitZ().cross(mean_a);
      P_(g, g) = yaw_variance;
      P_.block<3, 1>(g + 1, g) = yaw_variance * J;
      P_.block<1, 3>(g, g + 1) = yaw_variance * J.transpose();
      P_.block<3, 3>(g + 1, g + 1) =
          mean_variance / n * Eigen::Matrix3d::Identity() + yaw_variance * J * J.transpose();
      gps_aligned_ = true;
      LOG_INFO("GPS frame alignment from {} positions: yaw {:.3f} deg (sigma {:.3f} deg), translation {:.3f} {:.3f} "
               "{:.3f} m",
               gps_pairs_.size(), gps_yaw_ * 180.0 / M_PI, std::sqrt(yaw_variance) * 180.0 / M_PI,
               gps_translation_.x(), gps_translation_.y(), gps_translation_.z());
      gps_pairs_.clear();
      continue;
    }

    // Residual and Jacobian over [theta, p] of the IMU and [yaw, t] of the alignment
    const Eigen::Matrix3d Rz = Eigen::AngleAxisd(gps_yaw_, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Vector3d r = sample.position - (Rz * antenna + gps_translation_);
    const std::vector<int> states{0, 1, 2, 3, 4, 5, g, g + 1, g + 2, g + 3};
    Eigen::Matrix<double, 3, 10> H;
    H.leftCols<3>() = -Rz * R_ItoG * Skew(options_.gps_lever_arm);
    H.middleCols<3>(3) = Rz;
    H.col(6) = Rz * Eigen::Vector3d::UnitZ().cross(antenna);
    H.rightCols<3>() = Eigen::Matrix3d::Identity();

    // Chi-square gate (95 %, 3 degrees of freedom) with the covariance of the involved states
    Eigen::Matrix3d S = H * P_(states, states) * H.transpose();
    S.diagonal().array() += variance;
    const double chi2 = r.dot(S.llt().solve(r));
    statistics_.gps_nis_sum += chi2 / 3.0;
    if (options_.gps_gate && chi2 > chi2_table_[3]) {
      // One rejected position is an outlier of the GPS. Rejections in a row say that the odometry drifted in heading
      // or position by more than its covariance tells: the alignment, which holds exactly these four values, is
      // fitted again from the next positions (the other states keep their estimate)
      statistics_.gps_rejected++;
      if (options_.gps_max_gate_rejections > 0 && ++gps_rejections_ >= options_.gps_max_gate_rejections) {
        LOG_INFO("GPS: {} positions rejected in a row at t={:.3f}, the frame alignment starts again", gps_rejections_,
                 sample.timestamp);
        P_.middleRows(g, 4).setZero();
        P_.middleCols(g, 4).setZero();
        gps_aligned_ = false;
        gps_rejections_ = 0;
      }
      continue;
    }
    gps_rejections_ = 0;

    // KalmanUpdate uses the pixel noise: scale the rows so that the noise becomes sigma
    const double scale = options_.pixel_sigma / sample.sigma;
    SparseJacobian jacobian;
    jacobian.shared = states;
    jacobian.H_shared = scale * H;
    if (!KalmanUpdate(jacobian, scale * r)) {
      return false;
    }
    statistics_.gps_updates++;
    gps_points_.push_back(Eigen::AngleAxisd(-gps_yaw_, Eigen::Vector3d::UnitZ()) *
                          (sample.position - gps_translation_));
  }
  return true;
}

}  // namespace vio
