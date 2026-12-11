# Markerless objects: setup guide and troubleshooting

Owner: Member 2. This covers objects 3–5, which have no ArUco tag. The text can be pasted into the README's "Object/colour setup" and "Troubleshooting" sections.

## How it works

1. The frame is converted to HSV. Each object has its own colour range in `config/colour_objects.yaml`.
2. The mask is cleaned (open/close), and the largest box-shaped contour is kept. A contour is box-shaped if it fills at least 75% of its fitted rectangle.
3. Four corners are found (`approxPolyDP`, falling back to `minAreaRect`) and ordered TL, TR, BR, BL. The longer image edge is matched to the longer real edge.
4. `cv2.solvePnP(..., SOLVEPNP_IPPE)` with the measured face size gives the pose of the face centre. The frame is then moved back by half the box depth, so it sits at the centre of the box.
5. `pose_node.py` publishes each result as a TF frame from `camera_link`. Each object has its own frame: `red_box`, `blue_box` and `green_box`.

Object frame: x along the long edge, y along the short edge, z pointing away from the camera. This matches the OpenCV and ArUco convention.

## Choosing objects
- They must be **box-shaped**, each with **one solid, saturated colour**, and the 3 colours must differ from each other (for example red, blue and green).
- Use **matte** surfaces. Shiny packaging creates white highlights that break the mask.
- The colour of one object must not appear anywhere else in the scene: not on the background, the other objects, or clothing.
- A good size is 8–30 cm. Small boxes give noisy depth at 80 cm.

## Measuring the faces
- Measure the face the camera will see in the demo, to the millimetre, in **metres** (150 mm = `0.150`).
- `face_w_m` is the long edge, `face_h_m` the short edge, and `depth_m` the front-to-back depth.
- Two people should measure, and you take the average.

## Tuning colours (`tools/hsv_tuner.py`)
1. Run it on the Pi desktop, in the room and lighting you will demo in.
2. Adjust the sliders until only the object is white in the mask.
3. Press `p` and paste the printed line under that object's `hsv:` in the YAML.
4. For red, tune 0–10 and 170–179 separately and list both ranges.
5. Leave a small margin, because tight ranges fail when the light changes.

## Testing (`tools/test_colour_detector.py`)
- **Live:** the yellow outline should hug the face, and the axes should lie along its edges.
- **Accuracy test:** put each object at 0.30, 0.50 and 0.80 m from the lens. Record the reported z against the tape measure. Use the results table on the results slide.
- **Background test:** run it on the desk, on cardboard and on a cloth, and under room light and window light. Record which combinations fail. These go on the limitations slide.

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| Object not detected | HSV range too tight, or lighting changed | Re-tune with `hsv_tuner.py` under the current light |
| Detected, but the outline jumps to something else | Same colour in the background | Change the background, or narrow the range |
| Outline covers only part of the face | Shadows or highlights | Use more even lighting, lower `V low`, use a matte object |
| Distance wrong by a constant factor | Sizes not in metres, or calibration not at 640×480 | Check the YAML units, then recalibrate at 640×480 |
| Frame flips 90° | Long and short edges swapped in the YAML, or the box is nearly square | Check `face_w_m` > `face_h_m`; avoid square faces |
| Frame flips 180° when the box is upside down | A solid-colour face looks the same rotated 180° | Known limitation. Keep the box upright in the demo |
| TF jittery in RViz | Noisy corners | Raise `smoothing_alpha` (e.g. 0.7) or improve lighting |
| Hand covering the object is detected | Skin matches a red or orange range | Raise `S low`, or raise `min_fill_ratio` |

## Known limitations (for the slides)
- Needs distinct colours and a background that doesn't match them, so it is sensitive to lighting.
- Only the visible face is modelled. A box seen edge-on, or tilted more than about 60°, loses its quadrilateral.
- Symmetry: a solid-colour rectangle looks identical when rotated 180°, so orientation is ambiguous to that extent.
- The trade-off against YOLO-pose: no dataset or training is needed, and it runs fast on a Pi 4. The cost is robustness and the range of objects that can be used.
