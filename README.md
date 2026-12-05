# Mood detection

A local face-mood reader. OpenCV grabs the frame and finds faces. A small FER+ network labels each face as neutral, happy, surprised, sad, angry, disgusted, afraid, or contemptuous.

It can run three ways:

- a webcam window
- one photo or a video file
- a local page in the browser

The browser app stays on your machine. Frames are sent to `127.0.0.1` and are not uploaded anywhere else.

## What it uses

| Piece | Role |
| --- | --- |
| OpenCV | Camera, video, YuNet face detection, drawing |
| ONNX Runtime | FER+ expression model |
| FastAPI | Local page for the webcam and photo upload |

YuNet is the 2023 OpenCV Zoo face detector. FER+ is the ONNX Model Zoo emotion network trained on the FER+ labels. Both files download on the first run (about 35 MB) into `models/`.

## Setup

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Webcam (press `Q` to quit, `S` to save a snapshot into `outputs/`):

```powershell
.\.venv\Scripts\python.exe app.py
```

One photo. An annotated copy is written to `outputs/`:

```powershell
.\.venv\Scripts\python.exe app.py --image photo.jpg
```

A video file, with an optional annotated copy:

```powershell
.\.venv\Scripts\python.exe app.py --source clip.mp4 --save outputs\clip.mp4
```

Browser UI:

```powershell
.\.venv\Scripts\python.exe app.py --web
```

Then open http://127.0.0.1:8000 . Start the camera, or upload a photo. The preview is mirrored so it feels like a mirror; the detector scores that same mirrored frame.

Download the models without opening a camera:

```powershell
.\.venv\Scripts\python.exe app.py --download
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## How a frame is scored

1. Shrink very wide frames to 1280 px for detection. Expression crops still come from the original frame.
2. YuNet returns each face box.
3. A padded square is cut around the face so the face is not stretched.
4. That crop becomes a 64×64 grayscale image, pixels left in the 0–255 range FER+ expects.
5. The network's eight scores are turned into probabilities. The top score is the mood. Below 45% confidence the label is shown as "Maybe …".

## Limits

FER+ is a 2016 research model. It was trained on small, roughly frontal faces. Dim light, profile views, hands over the mouth, and sunglasses make it less reliable. A high percentage means the model is sure among its eight classes. It does not mean a clinical reading of how someone feels.

## Layout

```
app.py                 command line entry
mood/detector.py       YuNet + FER+ pipeline
mood/visualize.py      camera overlay
mood/models.py         first-run model download
web/                   local browser app
models/                downloaded ONNX files (not committed)
```

## Model licenses

- YuNet: Apache-2.0, from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- FER+: MIT, from the [ONNX Model Zoo](https://github.com/onnx/models/blob/main/validated/vision/body_analysis/emotion_ferplus/README.md)

If a download is blocked, place these two files in `models/` yourself:

- `face_detection_yunet_2023mar.onnx`
- `emotion-ferplus-8.onnx`
