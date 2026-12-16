# Configuration

`vio` reads one YAML file (`--config_path`); `config/panoair.yaml` explains every key in a comment.

| Section | Options struct | Used by |
|---|---|---|
| `camera` | `Camera` | every module (model, size, parameters, untracked regions) |
| `camera1`, `camera2`, ... | `Camera` | several cameras: camera 1, 2, ... (same keys as `camera`; numbered without a gap; leave them out for a monocular rig) |
| `imu` | `ImuNoise`, gravity | initializer, estimator, startup calibration |
| `rig` | `Rig` | camera-IMU extrinsics (`imu_from_camera`, and `imu_from_camera<k>` of every camera k), clock offset |
| `feature_tracker` | `FeatureTrackerOptions` | `FeatureTracker` |
| `landmark_tracker` | `LandmarkTrackerOptions` | `LandmarkTracker` (used when `estimator.landmark_dormant_time > 0`) |
| `initializer` | `InitializerOptions` | `Initializer`, `StartupCalibration` |
| `estimator` (+ `estimator.triangulation`) | `EstimatorOptions` (+ `TriangulationOptions`) | `Estimator` |
| `gps` | `EstimatorOptions` (`gps_*`) | `Estimator` (GPS positions, off by default) |

Rules:

- A key missing from the file keeps the default of its struct.
- `--section.key=value` on the command line replaces one key (nested: `--estimator.triangulation.max_depth=100`). The
  value is parsed by the same YAML reader as the file, so the same text gives the same number; a sequence is written
  as `[a, b]`. An override that names no option stops the run.
- Every options struct has `Check()`; the run stops with the violated condition when one fails.
- Values that were single precision in the reference runs are still rounded through float when read: the IMU noise
  densities and gravity, `rig.imu_from_camera` (and `rig.imu_from_camera<k>`), `camera.polar_exclusion_ratio`, the
  mask rectangles, and the tracker's quality level, minimum distance, rotation threshold and cluster ratio.

Several cameras (`config/euroc_stereo.yaml`, `config/tum_vi_stereo.yaml`: two; `config/urbanv2x.yaml`: seven): the
sections `camera1`, `camera2`, ... add cameras, each with `rig.imu_from_camera<k>`. Every camera needs one sensor (a
pinhole, fisheye or omnidirectional model).

- `rig.imu_from_camera<k>` maps points from camera k to the IMU frame. The loader derives the relative stereo
  transforms from these calibrations.
- `estimator.imu_time_exposures: 1` uses the IMU clock throughout. The timestamp of each camera image plus
  `rig.clock_offset` is its nominal IMU time. For images already stamped on the IMU clock, use zero for this
  fixed offset. For a separately calibrated camera k, `rig.clock_offset<k>` supplies its own stamp-to-IMU
  offset in seconds. For a stitched panorama, `rig.second_lens_clock_offset` supplies the second lens offset.
  Both default to the primary clock offset. The estimator starts with these offsets and refines the enabled states.
  The output trajectory reports the IMU state at the nominal primary frame time. Each window state stores
  position, attitude, velocity and their cross-covariances. Projection at an exposure integrates the gyro and
  uses constant velocity over the sub-frame interval. Online camera extrinsic and timing corrections are
  expressed in IMU coordinates. The default value is 0.
- A camera tracks its own features when no camera before it sees its optical axis (the side cameras of a car; the
  second camera of a forward stereo pair does not). `feature_tracker.max_features` is the target of every tracking
  camera.
- Every feature of a tracking camera is matched into the image of a camera after it that shares its view and its image
  size (optical flow from the feature's pixel, started at the pixel of its ray at infinity, back to the first camera,
  then `feature_tracker.stereo_max_epipolar_error` [px] and both rays meeting in front of the cameras); the matches
  add measurements of the same tracks. A match within `feature_tracker.min_distance` of a feature that the other
  camera tracks itself is dropped.
- `estimator.camera_extrinsic_rotation_sigma` [rad] and `estimator.camera_extrinsic_translation_sigma` [m] set the
  prior uncertainty of the additional camera extrinsics. Zero fixes the corresponding calibration.
  `estimator.camera_time_offset_sigma` [s] controls online refinement of additional camera timing. Zero fixes the
  correction. Each camera still uses its recorded timestamp when available. With IMU-time exposures enabled,
  each camera's online state refers directly to the IMU. The legacy setting expresses these states relative to
  camera 0.
- A camera-0 image without the image of a camera k is processed without that camera. The initializer and the search
  for lost landmarks use camera 0 only.
- `initializer.use_stereo: 1` (default 0) also gives the initializer the matches of the camera-0 features in the
  other cameras, from the first image. The baseline between the cameras makes the points metric: the moving start
  then does not wait for `initializer.min_rotation_deg` of rotation (at least 8 matched tracks at the pose times),
  and a platform that is still all along starts at rest at once, without waiting for the jerk (at least 15 matched
  tracks in the newest image). With 0 the start is the one of a single camera.

GPS positions (section `gps`; `config/urbanv2x.yaml` lists the keys). With `gps.enabled: 1` and a `gps_data.csv` in
the dataset folder ([datasets](datasets.md)), every GPS position updates the filter; without the file, or with
`enabled: 0` (default), the run is the one without GPS.

| Key | Default | Meaning |
|---|---|---|
| `gps.enabled` | 0 | use the GPS positions |
| `gps.lever_arm` | `[0, 0, 0]` | antenna position in the IMU frame [m] |
| `gps.max_alignment_heading_sigma` | 0.01 | the frame alignment starts when the fit of the first positions gives the heading this well [rad] |
| `gps.gate` | 1 | chi-square gate (95 %) of every position; 0: every position is used |
| `gps.max_gate_rejections` | 3 | positions rejected in a row that start the frame alignment again (0: never) |

- Measurement: `z = Rz(yaw) (p_I + R_ItoG lever_arm) + t`, with the sigma of the position from the file. The world
  frame of the odometry has an arbitrary heading and origin, so `yaw` and `t` (the frame alignment) are states of
  the filter. The filter is propagated with the IMU to the time of the position (IMU clock) before the update.
- Start of the alignment: `yaw` and `t` are fitted to the pairs (antenna position of the odometry, GPS position)
  since the initialization. The noise of a pair is the GPS sigma, or what the fit leaves when that is more; the
  heading sigma of the fit is this noise divided by the horizontal spread of the positions. Until it is below
  `gps.max_alignment_heading_sigma` the vehicle has not moved far enough, and the positions are only collected.
- Gate: a position whose residual fails the 95 % chi-square test of the filter covariance is skipped. After
  `gps.max_gate_rejections` in a row the alignment is fitted again (the odometry drifted by more than its covariance
  tells; the other states keep their estimate). The gate needs a covariance that fits the real error: with
  centimetre-level positions and an odometry that is less accurate than that between two positions, it rejects good
  positions (the run summary prints `mean_nis`, about 1 when the two fit); `gps.gate: 0` then uses every position.
- Output: with GPS the trajectory is written in the GPS frame (`Rz(yaw) p + t`), from the first image after the
  first alignment.
