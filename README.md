# FaceFilter 🕶️

Real-time face filter in C# using OpenCV (OpenCvSharp).
Detects your face via webcam and overlays sunglasses that follow your movements.

## Tech Stack
- C# / .NET 9
- OpenCvSharp4
- Haar Cascade face detection
- LBF facial landmark detection

## How to run
1. Clone the repo
2. Add `lbfmodel.yaml` (too large for GitHub, download from [here](https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml))
3. Run with `dotnet run`