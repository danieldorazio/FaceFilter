# FaceFilter 🕶️🧔

Real-time face filter in C# using OpenCV (OpenCvSharp).
Detects your face via webcam and overlays sunglasses and a beard that follow your movements in real time.

## Demo
> Wear sunglasses and a fake beard without leaving your chair 😄

## Tech Stack
- C# / .NET 9
- OpenCvSharp4
- Haar Cascade — face detection
- LBF Facial Landmark Detection — 68 facial keypoints
- CSRT Tracker — maintains face position between detections

## Features
- 🕶️ Sunglasses overlay — aligned and rotated to follow your eyes
- 🧔 Beard overlay — aligned to mouth and chin landmarks
- 📍 68 facial landmark points visible in debug mode
- 📦 CSRT Tracker — smooth tracking between detector runs
- 📊 Info panel — shows face size in pixels and estimated distance from webcam
- 🎯 Tolerance zone — avoids unnecessary tracker reinitialization
- 🖥️ Fullscreen support

## How it works
1. Every 30 frames the Haar Cascade detector finds the face
2. Between detections the CSRT tracker maintains the position (faster, smoother)
3. If the tracked position drifts more than 30px or size changes by 25%, the tracker reinitializes
4. LBF landmark detector finds 68 keypoints on the detected face
5. Sunglasses are placed on landmarks 36 and 45 (eye corners)
6. Beard is placed on landmarks 48, 54 (mouth corners) and 8 (chin)
7. LERP smoothing (factor 0.8) is applied to all accessory positions to eliminate flickering

## Landmark map
```
0-16:  face contour
17-21: left eyebrow
22-26: right eyebrow
27-35: nose
36-41: left eye
42-47: right eye
48-67: mouth and chin
```

## Requirements
- .NET 9 SDK
- Webcam

## NuGet Packages
```
OpenCvSharp4
OpenCvSharp4.runtime.win
OpenCvSharp4.Extensions
```

## Setup
1. Clone the repo
2. Download `lbfmodel.yaml` (53MB, too large for GitHub):
   👉 https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml
3. Place `lbfmodel.yaml` in the project root and in `bin/Debug/net9.0/`
4. Add your own `sunglasses.png` and `beard.png` (transparent PNG) in `img/` folder
5. Run with `dotnet run` or press F5 in Visual Studio

## Notes
- Minimum detected face size: 60x60px
- Recommended distance from webcam: 40–80cm
- Press **ESC** to exit