# PDE3802 Assessment 2: 3D pose estimation of 5 objects with ROS 2

This project uses a Raspberry Pi 4 and a USB camera to detect 5 objects and estimate the 3D pose (x, y, z, roll, pitch, yaw) of each one relative to the camera. Each object gets its own TF frame in ROS 2, and the frames can be watched live in RViz.

| # | Object | Method | TF frame |
|---|---|---|---|
| 1 | Object with ArUco tag ID 0 | ArUco marker + solvePnP (IPPE_SQUARE) | `aruco_object_1` |
| 2 | Object with ArUco tag ID 1 | ArUco marker + solvePnP (IPPE_SQUARE) | `aruco_object_2` |
| 3 | Match box (red) | HSV colour + contour + solvePnP (IPPE) | `match_box` |
| 4 | Controller box (black) | HSV darkness + contour + solvePnP (IPPE) | `controller_box` |
| 5 | Juice box (yellow-green) | HSV colour + contour + solvePnP (IPPE) | `juice_box` |

TF tree:
```
camera_link -> camera_optical_frame -> aruco_object_1, aruco_object_2, match_box, controller_box, juice_box
```

## How it works

```
USB camera (640x480) ──> pose_node.py ──> aruco_detector.py   (objects 1-2)
                               │      └─> colour_detector.py  (objects 3-5)
                               ├──> TF: one frame per object  ──> RViz
                               └──> /object_pose/image (annotated camera image) ──> RViz
```

Only one program can open the camera at a time, so a single node (`pose_node.py`) reads it and runs both detectors on every frame, at up to 15 Hz.

For the two tagged objects we use OpenCV's ArucoDetector with the `DICT_4X4_50` dictionary and sub-pixel corner refinement. solvePnP with `SOLVEPNP_IPPE_SQUARE` and the measured tag size gives the pose of the tag. If the corners re-project more than 4 px away from where they were detected, the pose is thrown away.

The three boxes have no tags. Each frame is blurred, converted to HSV and thresholded with each box's colour range, then cleaned up with morphology. We keep the largest contour that looks like a box: it has to fill at least 75% of its fitted rectangle, and its long/short edge ratio has to be within 25% of the real face. The 4 corners of that contour and the measured face size go into solvePnP (`SOLVEPNP_IPPE`). The result is the pose of the front face, so we move it back by half the box depth to put the frame in the middle of the box.

Positions are smoothed with an exponential moving average so the frames don't shake in RViz (rotation is smoothed too for the tags).

OpenCV gives poses in the camera's optical frame, where z points forward, x right and y down. ROS uses `camera_link` with x forward, y left and z up, so the launch file publishes the fixed rotation between the two. That way the objects show up in front of the camera in RViz.

## Hardware and software

- Raspberry Pi 4 Model B (4 GB) running Raspberry Pi OS (Debian 13 "trixie")
- USB 2.0 camera (Sonix), used at 640x480 in MJPG mode
- ROS 2 Jazzy inside Docker, using the `pde3802/ros:jazzy-vision` image from the module labs (ROS 2, TF2, RViz2, OpenCV 4.11, NumPy 1.26)
- Python 3 with OpenCV (including ArUco), NumPy and PyYAML

We don't use cv_bridge. Images are copied into ROS messages directly (`pose_utils.fill_image_msg`) because cv_bridge kept clashing with the NumPy version.

## Repository layout

```
pde3802_pose/
  pose_node.py          Main ROS 2 node: camera -> 5 poses -> TF frames + annotated image
  aruco_detector.py     ArUco detection and pose (objects 1-2)
  colour_detector.py    Colour/contour detection and pose (objects 3-5)
  pose_utils.py         Calibration loading, rotation conversions, PnP helpers, smoothing
config/
  aruco_objects.yaml    Tag dictionary, tag size, tag ID -> TF frame name
  colour_objects.yaml   HSV ranges, face sizes and depth of each colour object
  calib.npz             Camera matrix K and distortion at 640x480
  calib_chessboard_old.npz  Earlier chessboard calibration (kept for comparison)
launch/
  pose_demo.launch.py   Starts the camera->optical TF, pose_node and RViz
rviz/
  pose.rviz             RViz view: grid, TF frames with names, detection image
tools/                  Run on the Pi (not in Docker), no ROS needed
  test_camera.py        Check the camera opens and measure FPS
  make_chessboard.py    Make a printable 9x6 chessboard
  calibrate_camera.py   Live chessboard calibration
  calibrate_tape.py     Focal length from flat-on chessboard views at tape-measured distances
  hsv_tuner.py          Sliders to find an object's HSV range
  test_aruco_detector.py   Live ArUco pose test (prints x, y, z, roll, pitch, yaw)
  test_colour_detector.py  Live colour pose test (or on saved images)
  accuracy_test.py      Measured vs. estimated distance, detection rate and jitter -> results/accuracy.csv
dataset/
  colour/               HSV tuning images (frame + mask) for each colour object
results/
  accuracy.csv                          Accuracy tests after the calibration fix
  accuracy_before_calibration_fix.csv   First accuracy tests (for comparison)
docs/
  colour_objects_guide.md   Choosing objects, measuring, tuning colours, colour troubleshooting
```

## Installation

These steps assume the lab Raspberry Pi with the module's Docker setup in `~/pde3802_docker`.

1. Clone the repo into the ROS workspace on the Pi:
   ```bash
   mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
   git clone https://github.com/ng621/AI-in-Robotics-Coursework-2.git
   ```
2. Set the ROS domain ID and start the container. We used 12 because that's our Pi's number; use your own.
   ```bash
   cd ~/pde3802_docker
   sed -i 's/ROS_DOMAIN_ID=NN/ROS_DOMAIN_ID=12/' compose.yaml
   docker compose up -d
   ```
   The container is called `ros_dev`. It shares `~/ros2_ws` with the Pi and can see the camera (through `/dev`) and the screen.
3. Build the package inside the container:
   ```bash
   docker exec -it ros_dev bash
   cd /root/ros2_ws
   colcon build --symlink-install --packages-select pde3802_pose
   source install/setup.bash
   exit
   ```
4. The container runs as root, so give the files back to the Pi user afterwards:
   ```bash
   sudo chown -R $USER:$USER ~/ros2_ws
   ```

## How to run

On the Pi desktop:
```bash
xhost +local:                      # allow the container to open the RViz window
docker exec -it ros_dev bash
ros2 launch pde3802_pose pose_demo.launch.py
```
To run without RViz (over SSH, or to check the frame rate):
```bash
ros2 launch pde3802_pose pose_demo.launch.py rviz:=false
```
Ctrl+C stops everything.

Two commands we found useful in a second terminal inside the container:
```bash
ros2 run tf2_ros tf2_echo camera_link aruco_object_1   # live pose of one object
ros2 run tf2_tools view_frames                          # saves frames_<date>.pdf of the TF tree
```

### Setting up for the demo

- Put the objects 0.6 to 1.0 m from the camera, facing it, a few cm apart, on a plain light background.
- Keep anything dark (monitor, cables, bags, clothes) or brightly coloured out of the picture.
- Keep the ArUco tags away from the controller box, since both are black.
- Close the test tools before launching. Only one program can use the camera.

## Expected output

Every 2 seconds the terminal prints the frame rate, how many of the 5 objects it can see, and the pose of each one. This is from one of our test runs:
```
[pose_node]: 7.3 FPS, 4/5 objects
  aruco_object_2  x=-0.035 y=-0.092 z=0.334 m  roll=-177.1 pitch=  +2.6 yaw=+177.3 deg
  aruco_object_1  x=+0.105 y=-0.056 z=0.389 m  roll=-165.1 pitch=  +1.0 yaw=-178.0 deg
  controller_box  x=+0.036 y=+0.017 z=0.387 m  roll= +21.9 pitch= +21.5 yaw= -10.9 deg
  juice_box       x=-0.096 y=+0.016 z=0.414 m  roll=  -1.1 pitch= -16.4 yaw= +86.7 deg
```
x is to the right, y is down and z is straight out from the lens, all in metres. Angles are in degrees.

In RViz each detected object has its own labelled axes in front of `camera_link`, and they move and turn with the object. When an object leaves the view its frame fades out after about 2 seconds. The Detections panel shows the camera image with the outline, axes and distance drawn on each object.

A couple of the angles look odd at first. A tag facing the camera reads roll of about ±180°, because in the ArUco convention the tag's z axis points back at the camera. A box standing on its end reads yaw of about 90°, because its x axis follows the long edge.

## Calibration and tuning

Run these on the Pi desktop (not in Docker), from `~/ros2_ws/src/AI-in-Robotics-Coursework-2`.

| Task | Command |
|---|---|
| Check the camera | `python3 tools/test_camera.py` |
| Camera calibration, tape method (the one we used) | `python3 tools/calibrate_tape.py --cols 9 --rows 6 --square <square size in m>` |
| Camera calibration, chessboard | `python3 tools/calibrate_camera.py --cols 9 --rows 6 --square <square size in m>` |
| Tune an object's colour | `python3 tools/hsv_tuner.py` (`p` prints the range, `s` saves images) |
| Test the ArUco objects | `python3 tools/test_aruco_detector.py` |
| Test the colour objects | `python3 tools/test_colour_detector.py --config config/colour_objects.yaml --calib config/calib.npz` |
| Accuracy test | `python3 tools/accuracy_test.py --distance 0.80 --label "conditions"` |

Changes to the YAML files are picked up the next time you start the launch file. You don't need to rebuild.

## Results

The accuracy runs are saved in `results/`. Each run averages 30 frames from `tools/accuracy_test.py`.

All 5 objects are detected and tracked, and we've had up to 4 in view at once. With RViz running on the Pi 4 it manages about 7 FPS.

The tags are very steady, with about 1 mm of jitter at 0.8 to 1.0 m. The boxes are steady between 0.6 and 1.0 m and get noisier beyond that.

Distance was the hardest part. Our first chessboard calibration overestimated distances by 30 to 50% (see `accuracy_before_calibration_fix.csv`). After switching to the tape-measure calibration, four different objects placed at the same distance read within about 3 cm of each other. They still read short of the tape measurement by a fairly constant amount, and we think that comes from where we measured the tape from rather than from the detection (see Limitations).

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `Cannot open camera` | A test tool, the tuner or a running launch already has the camera | Close it, or run `docker restart ros_dev`. `sudo fuser -v /dev/video*` shows what's holding it |
| Camera worked before but now fails | Re-plugging gave it a new `/dev/videoN` number | The code opens it by its fixed name in `/dev/v4l/by-id/`, so just re-plug and wait 5 s |
| RViz window doesn't open | The container isn't allowed to use the display | Run `xhost +local:` on the Pi desktop and launch again |
| `ros2: command not found` | You're on the Pi, not in the container | Run `docker exec -it ros_dev bash` first |
| "Permission denied" when editing or committing | Files made by the container belong to root | `sudo chown -R $USER:$USER ~/ros2_ws` |
| An object has no frame in RViz | It isn't being detected (check the Detections panel) | Tags: flat, fully visible, not glossy. Boxes: re-tune with `hsv_tuner.py` under the current lighting |
| Outline jumps to another object or the background | Something else in view has the same colour | Move the objects apart, clear the background or narrow the HSV range |
| Controller box frame is tilted when the box is straight | The outline includes the lighter top of the box | Lower its V high in `config/colour_objects.yaml` (e.g. 75) |
| Distances off by a fixed percentage | Wrong tag size, box size or calibration | Measure the tag's black square and the box faces in metres, then re-run `calibrate_tape.py` |
| Low FPS | RViz uses a lot of CPU in Docker | Compare with `rviz:=false`. The RViz file already caps it at 15 FPS |
| `git push` asks for a password and fails | GitHub needs a personal access token | Make one at github.com/settings/tokens with the `repo` scope and paste it as the password |

There's more on the colour side in `docs/colour_objects_guide.md`.

## Limitations

- The colour ranges were tuned in one room. A different room or different lighting may need re-tuning, and the background can't be the same colour as the boxes.
- The controller box is found by how dark it is, so other dark things in view can get mistaken for it.
- The match box range accepts almost any strong colour. Brightness and shape checks keep it separate from the other boxes, but only if the boxes aren't touching.
- A plain box looks the same rotated by 180°, so its frame can flip. The boxes need to stay upright.
- The camera has a narrow view, so objects have to be roughly 0.6 to 1.0 m away to fit in the picture and stay stable.
- Distances still read short of the tape measure (see Results). We'd redo the calibration with the tape measured carefully from the lens to fix this.
- At about 7 FPS with RViz, fast movements lag a little.

## Team and responsibilities

| Member | Responsibilities |
|---|---|
| Member 1: chota chanda  (M01034342) | Docker and ROS 2 setup, workspace and package structure, opening the camera by its fixed device path, chessboard calibration tools, ArUco detector (objects 1-2) and its test tool, `pose_node`, launch file, RViz detection view, full-system testing in ROS |
| Member 2: Nigel Gambiza (M00951628) | Colour detector (objects 3-5), choosing and measuring the 3 boxes, HSV tuning tool and colour tuning, colour test tool, first RViz configuration, colour objects guide, tape-measure calibration, accuracy and robustness tests, results |

We worked on the system design, testing, README and presentation together.

## Credits

- `pde3802_pose/pose_utils.py` comes from the PDE3802 Week 11 lab starter code (calibration loading, rotation conversions, PnP helpers, pose smoothing and sending images without cv_bridge).
- The Docker image and compose setup are from the PDE3802 labs.
- OpenCV's ArUco and solvePnP documentation.
