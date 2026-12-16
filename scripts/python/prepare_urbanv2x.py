#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Seungwon Choi. All rights reserved.
"""Prepare one UrbanV2X sequence for vio (seven cameras around a car, an IMU and a GPS receiver).

Reads
  BAG    the ROS 1 bag of the sequence, chunk by chunk and without ROS (a cut file is read up to its last whole chunk)
  GT     the reference trajectory of the sequence: a text table at 100 Hz (UTC time, GPS week and seconds, latitude,
         longitude, height, ECEF position, velocities, roll, pitch, heading, quality)
  CALIB  the calibration folder: camera-intrinsics_cam<n>.yaml, extrinsics_cam<n>_imu.yaml (n = 0 .. 6)
and writes the dataset folder OUT:
  images/, images1/ ... images6/   8-bit grey PNG images (the JPEG images of the bag, decoded and resized by --scale),
                                   named by image index
  image_scale.txt                  the --scale used
  cam_timestamps.txt               image times [s] (of camera 0)
  cam_timestamps1.txt ... 6.txt    times of the images of cameras 1 .. 6 [s], one per camera-0 image
  imu_data.csv                     timestamp,ax,ay,az,gx,gy,gz
  gt.txt                           ground truth, TUM format
  gps_data.csv                     timestamp,x,y,z,sigma: every position of the GPS receiver (1 Hz)

Cameras. Camera k of the config is cam<n> of the dataset with n = CAMERAS[k]: camera 0 is the front-left camera,
camera 1 the front-right one (its stereo partner), then clockwise right-front, right-back, rear, left-back,
left-front. --print_config prints the camera and rig values of the config from the calibration:
  rig.imu_from_camera<k> = T_cam_imu^-1   (the calibration maps IMU to camera: p_camera = R p_imu + t)

Image size. The images are resized by s = --scale (default 0.25: 2200 x 1740 -> 550 x 435) with area averaging: at
s = 0.25 a pixel is the mean of the 4 x 4 pixels it covers. Pixel (0, 0) is the centre of the
first pixel (the calibration and the tracker count pixels this way), so the full-size pixel u is the resized pixel
s (u + 0.5) - 0.5, and the camera values of the config are
  fx' = s fx,  fy' = s fy,  cx' = s (cx + 0.5) - 0.5,  cy' = s (cy + 0.5) - 0.5,  distortion unchanged.

Times. Every file is on the IMU clock.
  image   t = stamp + timeshift_cam_imu of its camera (the calibration's t_imu = t_camera + timeshift_cam_imu).
          cam_timestamps.txt holds the times of camera 0. An image of camera k joins the camera-0 image nearest in
          time. The cameras are not exposed together: cam_timestamps<k>.txt holds the time of the camera-k image of
          every set, and the exposure of camera k minus that of camera 0 is printed (a few ms, drifting).
  IMU     t = a + b seq: the line fitted to the header stamps over the sample counter. The stamps are the arrival
          times at the computer (they jitter by a few ms around the fixed sample period); the fit is printed.
  GT, GPS t = t_utc + s. The table is in UTC; the GPS stamp is GPS time, t_utc = stamp - leap, with
          leap = GPS time - UTC from the table's own columns. s = IMU clock - UTC is measured: the shift at which
          the yaw rate of the table fits the gyro best (the computer clock of the recording is not on UTC).

Ground truth. World W: east, north, up at the first row of the table (lat0, lon0, h0), WGS 84. Body B of the table:
x right, y forward, z up; heading is clockwise from north.
  p_W   = E0 (ecef(lat, lon, h) - ecef(lat0, lon0, h0))            E(lat, lon): rows east, north, up in ECEF
  R_W_B = E0 E(lat, lon)^T Rz(-heading) Rx(pitch) Ry(roll)
The table is the pose of the reference unit, not of the IMU of the bag, and the calibration does not give the
transform between the two: gt.txt holds (p_W, R_W_B) unchanged. The IMU axes are also x right, y forward, z up, so the
orientations differ by the small mounting rotation, and the positions by the lever arm turned with the car.

GPS. x east, y north, z up [m] in W, from the latitude, longitude and ellipsoidal height of the receiver's fix
(the same equation as p_W); sigma is the horizontal accuracy the receiver reports for the fix. The position is that of
the antenna (config: gps.lever_arm).
"""

import argparse
import bz2
import multiprocessing
import pathlib
import re
import struct

import cv2
import numpy as np

CAMERAS = (2, 1, 4, 0, 6, 5, 3)  # cam<n> of the dataset for camera 0, 1, ... of the config
IMU_TOPIC = "/imu/data"
FIX_TOPIC = "/ublox_driver/receiver_lla"
PVT_TOPIC = "/ublox_driver/receiver_pvt"
GPS_EPOCH = 315964800  # unix time of the origin of GPS time [s]
WEEK = 604800  # [s]


def record_fields(header):
    """Header of a bag record -> {name: value bytes}"""
    fields, o = {}, 0
    while o < len(header):
        n = struct.unpack_from("<I", header, o)[0]
        name, _, value = header[o + 4:o + 4 + n].partition(b"=")
        fields[name.decode()] = value
        o += 4 + n
    return fields


def messages(path, topics):
    """(topic, message bytes) of every message of the topics, in file order, up to the last whole chunk"""
    connections = {}
    with open(path, "rb") as bag:
        if not bag.readline().startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"{path}: not a ROS 1 bag")
        while True:
            head = bag.read(4)
            if len(head) < 4:
                return
            header_length = struct.unpack("<I", head)[0]
            head = bag.read(header_length + 4)
            if len(head) < header_length + 4:
                return
            header = record_fields(head[:header_length])
            data_length = struct.unpack_from("<I", head, header_length)[0]
            if header["op"][0] != 5:  # only chunks hold messages
                bag.seek(data_length, 1)
                continue
            chunk = bag.read(data_length)
            if len(chunk) < data_length:
                return
            if header["compression"] == b"bz2":
                chunk = bz2.decompress(chunk)
            elif header["compression"] != b"none":
                raise ValueError(f"{path}: chunk compression {header['compression'].decode()} is not supported")
            o = 0
            while o + 8 <= len(chunk):
                n = struct.unpack_from("<I", chunk, o)[0]
                record = record_fields(chunk[o + 4:o + 4 + n])
                o += 4 + n
                n = struct.unpack_from("<I", chunk, o)[0]
                if record["op"][0] == 7:  # connection: its number and topic
                    connections[record["conn"]] = record["topic"].decode()
                elif record["op"][0] == 2 and connections[record["conn"]] in topics:
                    yield connections[record["conn"]], chunk[o + 4:o + 4 + n]
                o += 4 + n


def message_header(data):
    """Message that starts with a header -> (sample counter, stamp [s], offset of the field after the header)"""
    seq, sec, nsec, n = struct.unpack_from("<IIII", data, 0)
    return seq, sec + 1e-9 * nsec, 16 + n


def write_png(jpeg, path, scale):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is not None and scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if image is None or not cv2.imwrite(path, image):
        raise ValueError(f"cannot decode or write {path}")


def yaml_numbers(text, key, count):
    """The first count numbers after a key of a YAML text"""
    found = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", text.split(key, 1)[1])
    return np.array([float(v) for v in found[:count]])


def calibration(calib, n):
    """cam<n> of the dataset -> (width, height, [fx fy cx cy k1 k2 p1 p2], T_cam_imu, timeshift_cam_imu)"""
    intrinsics = (calib / f"camera-intrinsics_cam{n}.yaml").read_text()
    K = yaml_numbers(intrinsics.split("cameraMatrix", 1)[1], "data:", 9)
    distortion = yaml_numbers(intrinsics.split("distCoeffs", 1)[1], "data:", 4)
    extrinsics = (calib / f"extrinsics_cam{n}_imu.yaml").read_text()
    return (int(yaml_numbers(intrinsics, "imageWidth:", 1)[0]), int(yaml_numbers(intrinsics, "imageHeight:", 1)[0]),
            [K[0], K[4], K[2], K[5], *distortion], yaml_numbers(extrinsics, "T_cam_imu:", 16).reshape(4, 4),
            yaml_numbers(extrinsics, "timeshift_cam_imu:", 1)[0])


def print_config(calib, scale):
    for k, n in enumerate(CAMERAS):
        width, height, (fx, fy, cx, cy, *distortion), _, shift = calibration(calib, n)
        params = [scale * fx, scale * fy, scale * (cx + 0.5) - 0.5, scale * (cy + 0.5) - 0.5, *distortion]
        print(f"camera{k or ''} (cam{n}, timeshift_cam_imu {shift:.6f} s): PINHOLE_RADTAN "
              f"[{round(scale * width)}, {round(scale * height)}] "
              f"params: [{', '.join(repr(float(v)) for v in params)}]")
    for k, n in enumerate(CAMERAS):
        print(f"imu_from_camera{k or ''}:")
        for row in np.linalg.inv(calibration(calib, n)[3]):
            print("    - [" + ", ".join(f"{v:.10f}" for v in row) + "]")


def ecef(lat, lon, height):
    """WGS 84 latitude, longitude [rad] and ellipsoidal height [m] -> ECEF positions [m] (n x 3)"""
    a, e2 = 6378137.0, 6.69437999014e-3
    n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    return np.column_stack([(n + height) * np.cos(lat) * np.cos(lon), (n + height) * np.cos(lat) * np.sin(lon),
                            (n * (1.0 - e2) + height) * np.sin(lat)])


def enu_axes(lat, lon):
    """Rows: east, north, up at a place [rad], in ECEF"""
    return np.array([[-np.sin(lon), np.cos(lon), 0.0],
                     [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
                     [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]])


def body_to_enu(roll, pitch, heading):
    """Rz(-heading) Rx(pitch) Ry(roll) [rad]: body (x right, y forward, z up) -> east, north, up of the place"""
    cr, sr, cp, sp, ch, sh = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(heading), np.sin(heading)
    Rz = np.array([[ch, sh, 0.0], [-sh, ch, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    Ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
    return Rz @ Rx @ Ry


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


def clock_offset(t_imu, gyro_z, t_utc, heading):
    """IMU clock minus UTC [s]: the shift at which the yaw of the table over 0.1 s fits the integrated gyro best"""
    angle = np.concatenate([[0.0], np.cumsum(0.5 * (gyro_z[1:] + gyro_z[:-1]) * np.diff(t_imu))])
    yaw = -np.unwrap(heading)  # heading is clockwise
    half = 0.05
    shifts = np.arange(-0.5, 0.5005, 0.001)
    t = t_utc[(t_utc > t_imu[0] + 1.0) & (t_utc < t_imu[-1] - 1.0)]
    reference = np.interp(t + half, t_utc, yaw) - np.interp(t - half, t_utc, yaw)
    cost = [np.mean((np.interp(t + s + half, t_imu, angle) - np.interp(t + s - half, t_imu, angle) - reference) ** 2)
            for s in shifts]
    i = int(np.argmin(cost))
    if i == 0 or i == len(shifts) - 1:
        raise ValueError("the clock offset between the IMU and the reference trajectory is beyond 0.5 s")
    # Minimum of the parabola through the three lowest costs
    return shifts[i] + 0.0005 * (cost[i - 1] - cost[i + 1]) / (cost[i - 1] - 2.0 * cost[i] + cost[i + 1])


def prepare(bag, gt_path, calib, out, scale, workers):
    shifts = [calibration(calib, n)[4] for n in CAMERAS]
    camera_of = {f"/hikcamera/image_{n}/compressed": k for k, n in enumerate(CAMERAS)}
    folders = [out / f"images{k or ''}" for k in range(len(CAMERAS))]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.glob("*.png")):
            raise ValueError(f"{folder} already holds images")

    # One pass over the bag: every image is written under its message number m<i>.png, by a pool of processes
    times = [[] for _ in CAMERAS]  # exposure times of the images of every camera, in message order
    imu, fixes, accuracy = [], [], {}
    with multiprocessing.Pool(workers, cv2.setNumThreads, (1,)) as pool:
        pending = []
        for topic, data in messages(bag, set(camera_of) | {IMU_TOPIC, FIX_TOPIC, PVT_TOPIC}):
            if topic in camera_of:
                k = camera_of[topic]
                _, stamp, o = message_header(data)
                o += 4 + struct.unpack_from("<I", data, o)[0]  # the format text
                size = struct.unpack_from("<I", data, o)[0]
                path = folders[k] / f"m{len(times[k])}.png"
                pending.append(pool.apply_async(write_png, (data[o + 4:o + 4 + size], str(path), scale)))
                times[k].append(stamp + shifts[k])
                if len(pending) > 4 * workers:
                    pending.pop(0).get()
            elif topic == IMU_TOPIC:
                # orientation (4), covariance (9), angular velocity (3), covariance (9), acceleration (3)
                seq, stamp, o = message_header(data)
                v = struct.unpack_from("<28d", data, o)
                imu.append((seq, stamp, *v[25:28], *v[13:16]))
            elif topic == FIX_TOPIC:
                # status (int8), service (uint16), latitude, longitude [deg], altitude [m]
                _, stamp, o = message_header(data)
                fixes.append((stamp, struct.unpack_from("<b", data, o)[0], *struct.unpack_from("<3d", data, o + 3)))
            else:
                # week (uint32), seconds of the week (float64), 5 x uint8, latitude, longitude, altitude, height above
                # the sea, horizontal accuracy [m], ...
                week, seconds = struct.unpack_from("<Id", data, 0)
                accuracy[round(GPS_EPOCH + WEEK * week + seconds, 3)] = struct.unpack_from("<d", data, 49)[0]
        for result in pending:
            result.get()

    # Image sets: every image of camera k joins the camera-0 image nearest in time (within half an image period)
    t0 = np.array(times[0])
    if len(t0) < 2 or np.any(np.diff(t0) <= 0.0):
        raise ValueError(f"{len(t0)} camera-0 images, or their times do not increase")
    for i in range(len(t0)):
        (folders[0] / f"m{i}.png").rename(folders[0] / f"{i:06d}.png")
    (out / "cam_timestamps.txt").write_text("".join(f"{t:.6f}\n" for t in t0))
    (out / "image_scale.txt").write_text(f"{scale}\n")
    period = np.median(np.diff(t0))
    print(f"camera 0 (cam{CAMERAS[0]}): {len(t0)} images, period {1e3 * period:.3f} ms")
    for k in range(1, len(CAMERAS)):
        tk = np.array(times[k])
        nearest = np.abs(tk[:, None] - t0[None, :]).argmin(axis=1) if len(tk) else np.zeros(0, int)
        offsets = []
        joined = t0.copy()  # time of the camera-k image of every set (the camera-0 time where it has none)
        for i, j in enumerate(nearest):
            path = folders[k] / f"m{i}.png"
            target = folders[k] / f"{j:06d}.png"
            if abs(tk[i] - t0[j]) < 0.5 * period and not target.exists():
                path.rename(target)
                offsets.append(tk[i] - t0[j])
                joined[j] = tk[i]
            else:
                path.unlink()
        (out / f"cam_timestamps{k}.txt").write_text("".join(f"{t:.6f}\n" for t in joined))
        ms = 1e3 * np.array(offsets)
        print(f"camera {k} (cam{CAMERAS[k]}): {len(tk)} images, {len(ms)} joined; exposure after camera 0 [ms]: "
              f"mean {ms.mean():+.3f}, min {ms.min():+.3f}, max {ms.max():+.3f}, "
              f"first 100 {ms[:100].mean():+.3f}, last 100 {ms[-100:].mean():+.3f}")

    # IMU: sample time from the line through the header stamps over the sample counter
    imu = np.array(imu)
    counter = imu[:, 0] - imu[0, 0]
    slope, start = np.polyfit(counter, imu[:, 1] - imu[0, 1], 1)
    t_imu = imu[0, 1] + start + slope * counter
    residual = 1e3 * (imu[:, 1] - t_imu)
    if np.any(np.diff(t_imu) <= 0.0):
        raise ValueError("the IMU sample counter does not increase")
    print(f"IMU: {len(imu)} samples, {int(counter[-1]) + 1 - len(imu)} missing, rate {1.0 / slope:.4f} Hz; "
          f"stamp minus fitted time [ms]: std {residual.std():.3f}, min {residual.min():+.3f}, "
          f"max {residual.max():+.3f}")
    with open(out / "imu_data.csv", "w") as file:
        file.write("timestamp,ax,ay,az,gx,gy,gz\n")
        for t, row in zip(t_imu, imu[:, 2:]):
            file.write(f"{t:.6f}," + ",".join(f"{v:.9g}" for v in row) + "\n")

    # Reference trajectory: UTC time, week, GPS seconds, latitude, longitude, height, ECEF position (3), ECEF velocity
    # (3), velocity east north up (3), body velocity (3), body acceleration (3), roll, pitch, heading, quality, ...
    gt = np.loadtxt(gt_path, skiprows=2)
    leap = round(float(np.median(GPS_EPOCH + WEEK * gt[:, 1] + gt[:, 2] - gt[:, 0])))
    lat, lon, height = np.radians(gt[:, 3]), np.radians(gt[:, 4]), gt[:, 5]
    roll, pitch, heading = np.radians(gt[:, 21]), np.radians(gt[:, 22]), np.radians(gt[:, 23])
    offset = clock_offset(t_imu, imu[:, 7], gt[:, 0], heading)
    print(f"GPS time - UTC {leap} s; IMU clock - UTC {1e3 * offset:+.1f} ms")
    position = ecef(lat, lon, height)
    E0 = enu_axes(lat[0], lon[0])
    rows = np.flatnonzero((gt[:, 0] + offset >= t_imu[0]) & (gt[:, 0] + offset <= t_imu[-1]))
    lines = []
    velocity_error = []
    for i in rows:
        R_enu_body = body_to_enu(roll[i], pitch[i], heading[i])
        velocity_error.append(R_enu_body.T @ gt[i, 12:15] - gt[i, 15:18])
        p = E0 @ (position[i] - position[0])
        q = quaternion(E0 @ enu_axes(lat[i], lon[i]).T @ R_enu_body)
        lines.append(f"{gt[i, 0] + offset:.6f} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} "
                     f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    (out / "gt.txt").write_text("".join(lines))
    # Checks of the two conversions against the table's own columns: its ECEF position and its body velocity
    ecef_error = np.abs(position[rows] - gt[rows, 6:9]).max()
    velocity_error = np.sqrt(np.mean(np.square(velocity_error)))
    print(f"ground truth: {len(rows)} poses; ECEF from latitude, longitude, height against the table: max "
          f"{1e3 * ecef_error:.1f} mm; body velocity from the attitude against the table: rms {velocity_error:.4f} m/s")
    if ecef_error > 0.01 or velocity_error > 0.01:
        raise ValueError("the reference trajectory does not follow the frame conventions of this script")

    # GPS fixes: the stamp is GPS time
    gps = ["timestamp,x,y,z,sigma\n"]
    for stamp, status, fix_lat, fix_lon, fix_height in fixes:
        sigma = accuracy.get(round(stamp, 3), 0.0)
        if status < 0 or not sigma > 0.0:
            continue
        p = E0 @ (ecef(np.radians(fix_lat), np.radians(fix_lon), fix_height)[0] - position[0])
        gps.append(f"{stamp - leap + offset:.6f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{sigma:.3f}\n")
    (out / "gps_data.csv").write_text("".join(gps))
    print(f"GPS: {len(fixes)} fixes, {len(gps) - 1} written")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", type=pathlib.Path, help="ROS 1 bag of the sequence")
    parser.add_argument("gt", type=pathlib.Path, help="reference trajectory table of the sequence")
    parser.add_argument("calib", type=pathlib.Path, help="calibration folder of the sequence")
    parser.add_argument("out", type=pathlib.Path, help="dataset folder to write")
    parser.add_argument("--print_config", action="store_true", help="print the camera and rig values of the config")
    parser.add_argument("--scale", type=float, default=0.25, help="image size factor (1: the size of the bag)")
    parser.add_argument("--workers", type=int, default=8, help="processes that decode and write the images")
    args = parser.parse_args()
    if args.print_config:
        print_config(args.calib, args.scale)
    prepare(args.bag, args.gt, args.calib, args.out, args.scale, args.workers)


if __name__ == "__main__":
    main()
