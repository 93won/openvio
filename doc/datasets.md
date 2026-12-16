# Datasets

| Dataset | Camera | Configs | Download |
|---|---|---|---|
| PanoAir (17 drone flights) | 360° equirectangular, two lenses | `config/panoair.yaml` | by hand, from its Google Drive |
| EuRoC MAV (11 sequences) | stereo pinhole | `config/euroc.yaml`, `config/euroc_stereo.yaml` | `scripts/python/download_dataset.py euroc` |
| TUM-VI, 512 x 512 export | stereo fisheye | `config/tum_vi.yaml`, `config/tum_vi_stereo.yaml` | `scripts/python/download_dataset.py tumvi` |
| UrbanV2X (car) | seven pinhole cameras around the car (the two front ones a stereo pair) | `config/urbanv2x.yaml` | by hand, from its site |

Build, run and evaluate: [usage.md](usage.md).

## Download

### EuRoC MAV and TUM-VI

```bash
python3 scripts/python/download_dataset.py euroc /data/EuRoC                   # all 11 sequences
python3 scripts/python/download_dataset.py tumvi /data/TUM-VI                  # the 20 indoor sequences
python3 scripts/python/download_dataset.py tumvi /data/TUM-VI room1 corridor4  # chosen sequences
```

Every sequence ends up as `SEQ/mav0` with both cameras, the IMU and the ground truth, prepared for `vio` (see
[Folder format](#folder-format)); a sequence that is already there is skipped, and an interrupted EuRoC download
resumes. EuRoC comes from its official archives (ETH Research Collection): only the 0.7-1.6 GB zip of each requested
sequence is fetched out of the room archives, about 11 GB for all 11. TUM-VI comes from the TUM server: the indoor
sequences are 1.1-10.3 GB each (rooms 1.4-1.8 GB), about 81 GB for all 20. The script needs Python 3 only.

Sequences downloaded some other way (the ASL folder format: `SEQ/mav0/cam0`, `cam1`, `imu0` and
`state_groundtruth_estimate0` or `mocap0`) are prepared with

```bash
python3 scripts/python/prepare_asl_dataset.py /data/EuRoC/MH_01_easy /data/TUM-VI/room1
```

### PanoAir

Download the flights `seq1` … `seq17` from the [PanoAir Google Drive](https://drive.google.com/drive/folders/1bpEvIG8duxgAJkuRhN4_eMlmg634q-1l)
(dataset: [github.com/YYWumm/PanoAir](https://github.com/YYWumm/PanoAir)). A flight needs `frame_sequences/panocam/`,
`frame_sequences/rgb.txt`, `frame_sequences/imu0.txt` and `SeqN_GT.txt`; the other image folders and the ROS bag are
not used. Then prepare every flight under the root:

```bash
# Writes cam_timestamps.txt, imu_data.csv and gt.txt into every seqN/frame_sequences/ (the images stay in panocam/)
python3 scripts/python/prepare_panoair.py /data/PanoAir
```

### UrbanV2X

Download, for a sequence, the ROS 1 bag, the reference trajectory table and the calibration files (camera
intrinsics, camera-IMU extrinsics) from the [UrbanV2X site](https://polyu-taslab.github.io/UrbanV2X/). Then

```bash
# Writes images/ ... images6/ (PNG), cam_timestamps.txt, imu_data.csv, gt.txt and gps_data.csv into the output folder
python3 scripts/python/prepare_urbanv2x.py small_loop.bag gt_small_loop.txt calib/ /data/urbanv2x/small_loop
build/bin/vio odometry --dataset_path /data/urbanv2x/small_loop --config_path config/urbanv2x.yaml \
    --output_path small_loop.tum
```

The script reads the bag without ROS (Python 3 with NumPy and OpenCV). It writes the images at a quarter of their
width and height (`--scale`, 550 x 435), the size of `config/urbanv2x.yaml`; `--print_config` prints the camera and
rig values of the config from the calibration files. The IMU frame is x right, y forward, z up. Every file is on the
IMU clock: the image times get the calibration's camera-IMU time shift, the IMU samples the line fitted to their
stamps over the sample counter, and the reference trajectory and the GPS fixes the offset between UTC and the IMU
clock, which the script measures (the yaw rate of the reference against the gyro). The ground truth is the pose of
the reference unit of the car, in east, north, up at its first row; the calibration gives no transform from it to
the IMU.

The script also writes `gps_data.csv`: every fix of the car's GPS receiver (1 Hz), from its latitude, longitude and
ellipsoidal height in the frame of the ground truth, and the horizontal accuracy the receiver reports as sigma. Add
`--gps.enabled=1` to use it.

## Folder format

| File | Content |
|---|---|
| `images/` or `panocam/` | PNG images, processed in the order of their names (resized to `camera.width` x `camera.height` if needed) |
| `images1/`, `images2/`, ... (several cameras) | PNG images of camera 1, 2, ...; one pairs with the camera-0 image of the same file name (a camera-0 image without one is processed without that camera) |
| `cam_timestamps.txt` | one image time per line [s], in the order of the images |
| `cam_timestamps1.txt`, `cam_timestamps2.txt`, ... (optional) | cameras that are not exposed with camera 0: the time of the camera-1, camera-2, ... image of every camera-0 image, one per line [s]; without the file a camera is exposed with camera 0 (up to its rig time offset) |
| `imu_data.csv` | a header line, then `timestamp,ax,ay,az,gx,gy,gz` [s, m/s^2, rad/s] |
| `gt.txt` (optional) | ground truth in TUM format (`time x y z qx qy qz qw`), shown by `vio gui` |
| `gps_data.csv` (optional) | a header line, then `timestamp,x,y,z,sigma`: GPS antenna positions on the IMU clock in a local metric frame (x east, y north, z up) [s, m] and their standard deviation per axis [m]; used with `gps.enabled: 1` |

The IMU is read in single precision (as in the reference runs). `prepare_asl_dataset.py` writes `images/` (a link to
`cam0/data`), `images1/` (a link to `cam1/data`), `cam_timestamps.txt`, `imu_data.csv` and `gt.txt` (from
`state_groundtruth_estimate0` or `mocap0`) into `SEQ/mav0/`; the folder must allow symbolic links.

## Dataset settings

The EuRoC and TUM-VI configs hold the dataset's own calibration: `config/euroc.yaml` (`PINHOLE_RADTAN`),
`config/tum_vi.yaml` (`FISHEYE_EQUIDISTANT`), and as stereo `config/euroc_stereo.yaml`, `config/tum_vi_stereo.yaml`
(the monocular configs plus `camera1`, `rig.imu_from_camera1` and `feature_tracker.stereo_max_epipolar_error`).
Method settings differ from `config/panoair.yaml` only where their premise was the 360 drone camera, each with its
reason in the config: e.g. both datasets compensate the auto-exposure gain before the optical flow
(`feature_tracker.gain_compensation`), and TUM-VI, being hand-held, never starts at rest
(`initializer.excitation_accel_std: 0.0`) and counts only translation as motion when it decides to start
(`initializer.rotation_compensated_disparity: 1`). Outdoors, TUM-VI makes landmarks only of tracks whose depth the
window determines (`estimator.landmark_max_linearity`: clouds sit at infinity and drift).
