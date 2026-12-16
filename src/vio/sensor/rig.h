// SPDX-License-Identifier: MIT
/**
 * @file      rig.h
 * @brief     Camera-IMU rig: extrinsics, clocks and the timing of the camera's sensors.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-10-05
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 *
 * One camera image can be made by several sensors (a two-lens 360-degree camera stitches the exposures of its front
 * and back lens). Sensor 0 looks along +z of the camera frame, sensor 1 along -z. The time offsets and the
 * extrinsics are estimated online by the estimator, which keeps its current Rig.
 *
 * A rig of several cameras adds cameras 1, 2, ..., each tied to camera 0 by its calibration: a point moves with the
 * camera-0 extrinsics into camera 0, then by (R_C0toC, p_C0inC) into the camera. A camera is exposed its time offset
 * after camera 0.
 */

#pragma once

#include <Eigen/Core>

#include <vector>

namespace vio {

// Camera k >= 1 of a rig, relative to camera 0: p_Ck = R_C0toC p_C0 + p_C0inC
struct RigCamera {
  Eigen::Matrix3d R_C0toC = Eigen::Matrix3d::Identity();  // Rotation camera 0 -> camera
  Eigen::Vector3d p_C0inC = Eigen::Vector3d::Zero();      // Camera-0 center in the camera frame [m]
  double time_offset = 0.0;                               // Exposure minus the camera-0 exposure [s]
};

struct Rig {
  Eigen::Matrix3d R_ItoC = Eigen::Matrix3d::Identity();  // Rotation IMU -> camera
  Eigen::Vector3d p_IinC = Eigen::Vector3d::Zero();      // IMU position in the camera frame [m]
  double clock_offset = 0.0;          // IMU clock minus camera clock: t_imu = t_cam + clock_offset [s] (fixed)
  double time_offset = 0.0;           // Exposure of sensor 0 minus the image time stamp, on the IMU clock [s]
  double sensor_time_offset = 0.0;    // Exposure of sensor 1 minus the exposure of sensor 0 [s]
  std::vector<RigCamera> cameras;     // Cameras 1, 2, ...: cameras[k - 1] is camera k

  Eigen::Matrix3d ImuToCameraRotation(int camera) const {
    if (camera == 0) return R_ItoC;
    return cameras[camera - 1].R_C0toC * R_ItoC;
  }

  Eigen::Vector3d ImuPositionInCamera(int camera) const {
    if (camera == 0) return p_IinC;
    const RigCamera& k = cameras[camera - 1];
    return k.R_C0toC * p_IinC + k.p_C0inC;
  }
};

}  // namespace vio
