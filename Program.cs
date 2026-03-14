using OpenCvSharp;
using OpenCvSharp.Face;

class Program
{
    // Smoothing: posizione precedente degli occhiali
    static float smoothX = -1, smoothY = -1, smoothW = -1, smoothA = 0;
    const float SMOOTH = 0.6f; // 0 = nessuno smoothing, 1 = massimo smoothing

    static void Main()
    {
        string basePath = AppDomain.CurrentDomain.BaseDirectory;
        string cascadePath = Path.Combine(basePath, "haarcascade_frontalface_default.xml");
        string landmarkPath = Path.Combine(basePath, "lbfmodel.yaml");
        string sunglassesPath = Path.Combine(basePath, "sunglasses.png");

        var faceCascade = new CascadeClassifier(cascadePath);
        var landmarkDetector = FacemarkLBF.Create();
        landmarkDetector.LoadModel(landmarkPath);

        var sunglasses = Cv2.ImRead(sunglassesPath, ImreadModes.Unchanged);
        if (sunglasses.Empty())
        {
            Console.WriteLine("Errore: sunglasses.png non trovato!");
            return;
        }

        var capture = new VideoCapture(0);
        if (!capture.IsOpened())
        {
            Console.WriteLine("Errore: webcam non trovata!");
            return;
        }

        Console.WriteLine("Premi ESC per uscire.");
        var frame = new Mat();

        while (true)
        {
            capture.Read(frame);
            if (frame.Empty()) continue;

            var gray = new Mat();
            Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
            Cv2.EqualizeHist(gray, gray);

            // Fix 1: minNeighbors=8 e dimensione minima più grande → meno falsi positivi
            var faces = faceCascade.DetectMultiScale(
                gray, 1.1, 8,
                HaarDetectionTypes.ScaleImage,
                new Size(120, 120));

            if (faces.Length > 0)
            {
                // Prendi solo il volto più grande (il principale)
                var biggestFace = faces.OrderByDescending(f => f.Width * f.Height).First();
                var facesArray = new Rect[] { biggestFace };

                Point2f[][] landmarks;
                var facesInputArray = InputArray.Create(facesArray);
                bool success = landmarkDetector.Fit(gray, facesInputArray, out landmarks);
                facesInputArray.Dispose();

                if (success && landmarks.Length > 0)
                {
                    var points = landmarks[0];

                    var leftEye = points[36];
                    var rightEye = points[45];

                    float eyeWidth = rightEye.X - leftEye.X;
                    float centerX = (leftEye.X + rightEye.X) / 2f;
                    float centerY = (leftEye.Y + rightEye.Y) / 2f;
                    double angle = Math.Atan2(rightEye.Y - leftEye.Y, rightEye.X - leftEye.X) * 180.0 / Math.PI;
                    float scale = (eyeWidth * 1.8f) / sunglasses.Width;
                    int newW = (int)(sunglasses.Width * scale);
                    int newH = (int)(sunglasses.Height * scale);

                    // Fix 2: smoothing sulla posizione
                    if (smoothX < 0)
                    {
                        // Prima rilevazione: inizializza direttamente
                        smoothX = centerX - newW / 2f;
                        smoothY = centerY - newH / 2f;
                        smoothW = newW;
                        smoothA = (float)angle;
                    }
                    else
                    {
                        // Interpola tra posizione precedente e quella attuale
                        smoothX = smoothX * SMOOTH + (centerX - newW / 2f) * (1 - SMOOTH);
                        smoothY = smoothY * SMOOTH + (centerY - newH / 2f) * (1 - SMOOTH);
                        smoothW = smoothW * SMOOTH + newW * (1 - SMOOTH);
                        smoothA = smoothA * SMOOTH + (float)angle * (1 - SMOOTH);
                    }

                    int finalW = (int)smoothW;
                    int finalH = (int)(sunglasses.Height * (finalW / (float)sunglasses.Width));

                    var resized = new Mat();
                    Cv2.Resize(sunglasses, resized, new Size(finalW, finalH));

                    var rotMatrix = Cv2.GetRotationMatrix2D(new Point2f(finalW / 2f, finalH / 2f), smoothA, 1.0);
                    var rotated = new Mat();
                    Cv2.WarpAffine(resized, rotated, rotMatrix, new Size(finalW, finalH),
                        flags: InterpolationFlags.Linear,
                        borderMode: BorderTypes.Constant,
                        borderValue: Scalar.All(0));

                    OverlayPng(frame, rotated, (int)smoothX, (int)smoothY);
                }
            }
            else
            {
                // Nessun volto rilevato: resetta lo smoothing
                smoothX = -1;
            }

            Cv2.ImShow("Face Filter - ESC per uscire", frame);

            if (Cv2.WaitKey(1) == 27)
                break;
        }

        capture.Release();
        Cv2.DestroyAllWindows();
    }

    static void OverlayPng(Mat background, Mat overlay, int x, int y)
    {
        if (overlay.Channels() < 4) return;

        for (int row = 0; row < overlay.Rows; row++)
        {
            int bgY = y + row;
            if (bgY < 0 || bgY >= background.Rows) continue;

            for (int col = 0; col < overlay.Cols; col++)
            {
                int bgX = x + col;
                if (bgX < 0 || bgX >= background.Cols) continue;

                var src = overlay.At<Vec4b>(row, col);
                double alpha = src.Item3 / 255.0;
                if (alpha < 0.01) continue;

                var dst = background.At<Vec3b>(bgY, bgX);
                dst.Item0 = (byte)(src.Item0 * alpha + dst.Item0 * (1 - alpha));
                dst.Item1 = (byte)(src.Item1 * alpha + dst.Item1 * (1 - alpha));
                dst.Item2 = (byte)(src.Item2 * alpha + dst.Item2 * (1 - alpha));
                background.Set(bgY, bgX, dst);
            }
        }
    }
}