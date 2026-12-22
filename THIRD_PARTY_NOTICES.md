# Third-party notices

MIT covers Advaet Chintakunta's original code, not dependencies or pretrained
weights, and does not override obligations for a combined distribution.

| Component | Version | Upstream license |
|---|---|---|
| Ultralytics / YOLO11n pose weights | 8.3.203 / v8.3.0 assets | AGPL-3.0 |
| PyTorch / torchvision | 2.8.0+cpu / 0.23.0+cpu | BSD-style; retain bundled notices |
| NumPy | 2.2.6 | BSD-3-Clause and bundled notices |
| opencv-python | 4.12.0.88 | Apache-2.0 and bundled notices |
| PySide6 / Qt | 6.9.2 | LGPL/GPL or commercial terms, depending on modules |
| YuNet face detector (`face_detection_yunet_2023mar.onnx`, optional, OpenCV Zoo) | 2023mar | MIT |
| SFace face recogniser (`face_recognition_sface_2021dec.onnx`, optional, OpenCV Zoo) | 2021dec | Apache-2.0 |

The transitive ultralytics-thop dependency also declares AGPL-3.0.
Consult full license texts shipped with all installed distributions.
This inventory does not replace those notices.

- [Pinned Ultralytics license](https://github.com/ultralytics/ultralytics/blob/v8.3.203/LICENSE)
- [Ultralytics software/model licensing](https://www.ultralytics.com/license)
- [Official weight release](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
- [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html)
- [OpenCV Zoo YuNet (MIT)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [OpenCV Zoo SFace (Apache-2.0)](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

The two face models are used only by the optional demo identities feature;
they are placed by hand in `models/` and are not part of the repository.
