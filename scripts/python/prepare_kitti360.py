#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Seungwon Choi. All rights reserved.
"""Prepare one KITTI-360 sequence for vio (four cameras: two rectified front cameras, two side fisheye cameras).

Reads, under the KITTI-360 root,
  data_2d_raw/SEQ_sync/image_00/data_rect, image_01/data_rect   rectified front cameras (cameras 0 and 1)
  data_2d_raw/SEQ_sync/image_02/data_rgb, image_03/data_rgb     left and right fisheye cameras (cameras 2 and 3)
  data_2d_raw/SEQ_sync/image_00/timestamps.txt                  image times
  data_poses_oxts_extract/SEQ_extract/oxts                      raw GPS/IMU measurements (100 Hz)
  data_poses/SEQ_sync/poses.txt                                 ground truth (GPS/IMU pose -> world)
  calibration/                                                  camera calibration
and writes the dataset folder OUT:
  images/, images1/, images2/, images3/   links to the four image folders
  cam_timestamps.txt                      image times [s of the day]
  imu_data.csv                            timestamp,ax,ay,az,gx,gy,gz
  gt.txt                                  ground truth of the IMU pose, TUM format
  gps_data.csv                            timestamp,x,y,z,sigma: position of the GPS/IMU unit every --gps_interval

GPS positions. x east, y north, z up [m], the frame of the ground truth: the Mercator projection of the dataset's
development kit, with the scale s = cos(lat0) of its fixed origin (lat0, lon0) = (48.9843445, 8.4295857) and
R = 6378137 m:
  x = s R (lon - lon0) pi / 180,   y = s R (ln tan((90 + lat) pi / 360) - ln tan((90 + lat0) pi / 360)),   z = alt
sigma is the position accuracy that the unit reports in the same line (pos_accuracy). The position is the unit's own
navigation solution (GPS fused with its IMU), not a raw GPS fix, and the ground truth is built from the same unit.

Frames. The raw GPS/IMU measurements are in the frame x forward, y left, z up (the accelerations ax, ay, az and the
rates wx, wy, wz of the unit): this is the IMU frame of the config. The poses and calib_cam_to_pose.txt use the frame
x forward, y right, z down: p_imu = F p_pose with F = diag(1, -1, -1). The front images are rectified:
p_rect = R_rect p_camera. So, for the config (printed by --print_config):
  rig.imu_from_camera<k> = F T_pose_from_camera<k> [R_rect_0k^T]   (R_rect only for the front cameras)
"""

import argparse
import pathlib

import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # p_imu = FLIP p_pose


def day_seconds(text):
    """'2013-05-28 09:57:31.995373568' -> seconds of the day as text with nanoseconds"""
    clock, fraction = text.split()[1].split(".")
    hours, minutes, seconds = (int(v) for v in clock.split(":"))
    return f"{hours * 3600 + minutes * 60 + seconds}.{fraction:0<9}"


def read_matrices(path):
    """'name: v v v ...' lines -> {name: values}"""
    matrices = {}
    for line in path.read_text().splitlines():
        name, _, values = line.partition(":")
        try:
            matrices[name.strip()] = np.array([float(v) for v in values.split()])
        except ValueError:
            pass
    return matrices


def to_4x4(values):
    return np.vstack([values.reshape(3, 4), [0.0, 0.0, 0.0, 1.0]])


def quaternion(R):
    """Rotation matrix -> (qx, qy, qz, qw)"""
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    if w > 1e-6:
        return (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    q = np.zeros(4)
    q[i] = np.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k])) / 2.0
    q[j] = (R[j, i] + R[i, j]) / (4 * q[i])
    q[k] = (R[k, i] + R[i, k]) / (4 * q[i])
    q[3] = (R[k, j] - R[j, k]) / (4 * q[i])
    return tuple(q)


def imu_from_cameras(root):
    """rig.imu_from_camera<k> of the four cameras"""
    to_pose = read_matrices(root / "calibration/calib_cam_to_pose.txt")
    perspective = read_matrices(root / "calibration/perspective.txt")
    transforms = []
    for k in range(4):
        T = FLIP @ to_4x4(to_pose[f"image_{k:02d}"])
        if k < 2:
            R_rect = np.eye(4)
            R_rect[:3, :3] = perspective[f"R_rect_{k:02d}"].reshape(3, 3)
            T = T @ R_rect.T
        transforms.append(T)
    return transforms


def print_config(root):
    perspective = read_matrices(root / "calibration/perspective.txt")
    for k in range(2):
        P = perspective[f"P_rect_{k:02d}"].reshape(3, 4)
        print(f"camera{k or ''}: PINHOLE_RADTAN {perspective[f'S_rect_{k:02d}'].astype(int).tolist()} "
              f"params: [{P[0, 0]}, {P[1, 1]}, {P[0, 2]}, {P[1, 2]}, 0.0, 0.0, 0.0, 0.0]")
    for k in (2, 3):
        values = {}
        for line in (root / f"calibration/image_{k:02d}.yaml").read_text().splitlines():
            name, _, value = line.partition(":")
            try:
                values[name.strip()] = float(value)
            except ValueError:
                pass
        print(f"camera{k}: OMNIDIRECTIONAL_RADTAN [{int(values['image_width'])}, {int(values['image_height'])}] "
              f"params: [{values['gamma1']!r}, {values['gamma2']!r}, {values['u0']!r}, {values['v0']!r}, "
              f"{values['xi']!r}, {values['k1']!r}, {values['k2']!r}, {values['p1']!r}, {values['p2']!r}]")
    for k, T in enumerate(imu_from_cameras(root)):
        print(f"imu_from_camera{k or ''}:")
        for row in T:
            print("    - [" + ", ".join(f"{v:.10f}" for v in row) + "]")


def mercator(lat, lon):
    """Latitude and longitude [deg] -> (x east, y north) [m] of the development kit's Mercator frame"""
    lat0, lon0, radius = 48.9843445, 8.4295857, 6378137.0
    scale = np.cos(np.radians(lat0))
    north = lambda value: scale * radius * np.log(np.tan(np.radians(90.0 + value) / 2.0))
    return scale * radius * np.radians(lon - lon0), north(lat) - north(lat0)


def prepare(root, sequence, out, gps_interval):
    raw = root / "data_2d_raw" / f"{sequence}_sync"
    out.mkdir(parents=True, exist_ok=True)
    folders = ["image_00/data_rect", "image_01/data_rect", "image_02/data_rgb", "image_03/data_rgb"]
    for k, folder in enumerate(folders):
        link = out / f"images{k or ''}"
        if link.is_symlink():
            link.unlink()
        link.symlink_to((raw / folder).resolve(), target_is_directory=True)

    stamps = [day_seconds(line) for line in (raw / "image_00/timestamps.txt").read_text().splitlines() if line.strip()]
    images = sorted((raw / folders[0]).glob("*.png"))
    if len(stamps) != len(images):
        raise ValueError(f"{len(stamps)} image times for {len(images)} images")
    (out / "cam_timestamps.txt").write_text("".join(s + "\n" for s in stamps))

    # Raw GPS/IMU line: lat lon alt roll pitch yaw vn ve vf vl vu ax ay az af al au wx wy wz wf wl wu pos_accuracy ...
    oxts = root / "data_poses_oxts_extract" / f"{sequence}_extract" / "oxts"
    times = [day_seconds(line) for line in (oxts / "timestamps.txt").read_text().splitlines() if line.strip()]
    rows = ["timestamp,ax,ay,az,gx,gy,gz\n"]
    gps = ["timestamp,x,y,z,sigma\n"]
    last_gps = -np.inf
    for t, path in zip(times, sorted((oxts / "data").glob("*.txt"))):
        v = path.read_text().split()
        rows.append(",".join([t, v[11], v[12], v[13], v[17], v[18], v[19]]) + "\n")
        # One position every gps_interval (the samples are 10 ms apart)
        if float(t) - last_gps > gps_interval - 0.005:
            last_gps = float(t)
            x, y = mercator(float(v[0]), float(v[1]))
            gps.append(f"{t},{x:.6f},{y:.6f},{float(v[2]):.6f},{v[23]}\n")
    (out / "imu_data.csv").write_text("".join(rows))
    (out / "gps_data.csv").write_text("".join(gps))

    # Ground truth: frame index, then the 3 x 4 pose of the GPS/IMU frame (x forward, y right, z down) in the world
    lines = []
    for line in (root / "data_poses" / f"{sequence}_sync" / "poses.txt").read_text().splitlines():
        values = line.split()
        T = to_4x4(np.array([float(v) for v in values[1:13]])) @ FLIP
        q = quaternion(T[:3, :3])
        lines.append(f"{stamps[int(values[0])]} {T[0, 3]:.6f} {T[1, 3]:.6f} {T[2, 3]:.6f} "
                     f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    (out / "gt.txt").write_text("".join(lines))
    return len(stamps), len(rows) - 1, len(lines), len(gps) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=pathlib.Path, help="KITTI-360 root")
    parser.add_argument("sequence", help="e.g. 2013_05_28_drive_0003")
    parser.add_argument("out", type=pathlib.Path, help="dataset folder to write")
    parser.add_argument("--print_config", action="store_true", help="print the camera and rig values of the config")
    parser.add_argument("--gps_interval", type=float, default=1.0, help="time between GPS positions [s] (0: all)")
    args = parser.parse_args()
    if args.print_config:
        print_config(args.root)
    images, imu, poses, gps = prepare(args.root, args.sequence, args.out, args.gps_interval)
    print(f"{args.sequence}: {images} images per camera, {imu} IMU samples, {poses} ground-truth poses, "
          f"{gps} GPS positions")


if __name__ == "__main__":
    main()
