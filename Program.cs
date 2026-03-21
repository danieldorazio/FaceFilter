using OpenCvSharp;
using OpenCvSharp.Face;
using OpenCvSharp.Tracking;

class Program
{
    // -------------------------------------------------------------------------
    // Variabili di smoothing per gli OCCHIALI
    // -------------------------------------------------------------------------
    static float glassX = -1, glassY = -1, glassW = -1, glassA = 0;

    // -------------------------------------------------------------------------
    // Variabili di smoothing per la BARBA
    // -------------------------------------------------------------------------
    static float beardX = -1, beardY = -1, beardW = -1, beardA = 0;

    // -------------------------------------------------------------------------
    // Fattore di smoothing: 0 = nessuno smoothing (scattoso), 1 = massimo (lentissimo)
    // -------------------------------------------------------------------------
    const float SMOOTH = 0.8f;

    // -------------------------------------------------------------------------
    // Costanti per la stima della distanza dalla webcam
    // Formula pinhole: distanza = (larghezza_reale * focale) / larghezza_pixel
    // -------------------------------------------------------------------------
    const float FACE_REAL_CM = 16.0f;
    const float FOCAL_LENGTH = 600.0f;

    // -------------------------------------------------------------------------
    // Ogni quanti frame eseguire il face detector completo
    // Il tracker gestisce i frame intermedi (molto più veloce)
    // -------------------------------------------------------------------------
    const int DETECT_EVERY_N_FRAMES = 30;

    static void Main()
    {
        string basePath = AppDomain.CurrentDomain.BaseDirectory;
        string cascadePath = Path.Combine(basePath, "haarcascade_frontalface_default.xml");
        string landmarkPath = Path.Combine(basePath, "lbfmodel.yaml");
        string sunglassesPath = Path.Combine(basePath, "img/sunglasses.png");
        string beardPath = Path.Combine(basePath, "img/beard.png");

        var faceCascade = new CascadeClassifier(cascadePath);

        var landmarkDetector = FacemarkLBF.Create();
        landmarkDetector.LoadModel(landmarkPath);

        var sunglasses = Cv2.ImRead(sunglassesPath, ImreadModes.Unchanged);
        if (sunglasses.Empty()) { Console.WriteLine("Errore: sunglasses.png non trovato!"); return; }

        var beard = Cv2.ImRead(beardPath, ImreadModes.Unchanged);
        if (beard.Empty()) { Console.WriteLine("Errore: beard.png non trovato!"); return; }

        var capture = new VideoCapture(0);
        if (!capture.IsOpened()) { Console.WriteLine("Errore: webcam non trovata!"); return; }

        Console.WriteLine("Premi ESC per uscire.");

        var frame = new Mat();
        int frameCount = 0;

        // -------------------------------------------------------------------------
        // CSRT Tracker: tracker visuale robusto basato su filtri discriminativi
        // Mantiene la posizione del volto tra un rilevamento e l'altro
        // È più lento di KCF ma molto più preciso, specialmente con movimenti bruschi
        // -------------------------------------------------------------------------
        TrackerCSRT tracker = TrackerCSRT.Create();
        bool trackerInit = false;   // true = tracker inizializzato e attivo
        Rect2d trackedFace = new Rect2d();

        while (true)
        {
            capture.Read(frame);
            if (frame.Empty()) continue;

            frameCount++;

            var gray = new Mat();
            Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
            Cv2.EqualizeHist(gray, gray);

            Rect? detectedFace = null;

            // -------------------------------------------------------------------------
            // Ogni DETECT_EVERY_N_FRAMES frame esegui il face detector completo
            // oppure se il tracker non è ancora inizializzato
            // -------------------------------------------------------------------------
            if (!trackerInit || frameCount % DETECT_EVERY_N_FRAMES == 0)
            {
                var faces = faceCascade.DetectMultiScale(
                    gray, 1.05, 6,
                    HaarDetectionTypes.ScaleImage,
                    new Size(60, 60));

                if (faces.Length > 0)
                {
                    var biggest = faces.OrderByDescending(f => f.Width * f.Height).First();
                    detectedFace = biggest;

                    // -------------------------------------------------------------------------
                    // Zona di tolleranza: reinizializza il tracker SOLO se il volto rilevato
                    // si è spostato significativamente rispetto a quello tracciato.
                    // Evita il "salto" ogni DETECT_EVERY_N_FRAMES frame quando il tracker
                    // sta già seguendo bene il soggetto.
                    // -------------------------------------------------------------------------
                    bool shouldReinit = !trackerInit;

                    if (trackerInit)
                    {
                        // Calcola quanto si è spostato il centro del volto tra tracker e detector
                        float prevCx = glassX + glassW / 2f;
                        float prevCy = glassY + glassW / 2f;
                        float newCx = biggest.X + biggest.Width / 2f;
                        float newCy = biggest.Y + biggest.Height / 2f;
                        float drift = (float)Math.Sqrt(Math.Pow(newCx - prevCx, 2) + Math.Pow(newCy - prevCy, 2));

                        // Reinizializza solo se il centro si è spostato di più di 30 pixel
                        // o se la dimensione del volto è cambiata di più del 25%
                        float sizeDiff = Math.Abs(biggest.Width - glassW) / glassW;
                        shouldReinit = drift > 30f || sizeDiff > 0.25f;
                    }

                    if (shouldReinit)
                    {
                        tracker.Dispose();
                        tracker = TrackerCSRT.Create();
                        Rect initRect = new Rect(biggest.X, biggest.Y, biggest.Width, biggest.Height);
                        tracker.Init(frame, initRect);
                        trackerInit = true;
                    }
                }
                else
                {
                    trackerInit = false;
                    glassX = -1;
                    beardX = -1;
                }
            }
            else if (trackerInit)
            {
                Rect updatedRect = new Rect();
                bool ok = tracker.Update(frame, ref updatedRect);
                if (ok)
                {
                    detectedFace = updatedRect;
                }
                else
                {
                    trackerInit = false;
                    glassX = -1;
                    beardX = -1;
                }
            }

            // -------------------------------------------------------------------------
            // Se abbiamo una posizione del volto (da detector o tracker)
            // procedi con i landmark e i filtri
            // -------------------------------------------------------------------------
            if (detectedFace.HasValue)
            {
                var faceRect = detectedFace.Value;
                var facesArray = new Rect[] { faceRect };

                // Stima distanza dalla webcam
                float distanceCm = (FACE_REAL_CM * FOCAL_LENGTH) / faceRect.Width;

                Point2f[][] landmarks;
                var facesInputArray = InputArray.Create(facesArray);
                bool success = landmarkDetector.Fit(gray, facesInputArray, out landmarks);
                facesInputArray.Dispose();

                if (success && landmarks.Length > 0)
                {
                    var points = landmarks[0];

                    // Disegna i 68 landmark come punti verdi
                    for (int i = 0; i < points.Length; i++)
                    {
                        Cv2.Circle(frame,
                            new Point((int)points[i].X, (int)points[i].Y),
                            2, Scalar.FromRgb(0, 255, 0), -1);

                        Cv2.PutText(frame, i.ToString(),
                            new Point((int)points[i].X + 3, (int)points[i].Y - 3),
                            HersheyFonts.HersheySimplex, 0.25,
                            Scalar.FromRgb(255, 255, 0), 1);
                    }

                    // Rettangolo intorno al volto
                    // Azzurro = rilevato dal detector, Verde = tracciato dal tracker
                    var boxColor = (frameCount % DETECT_EVERY_N_FRAMES == 0)
                        ? Scalar.FromRgb(255, 150, 0)
                        : Scalar.FromRgb(0, 255, 100);
                    Cv2.Rectangle(frame, faceRect, boxColor, 2);

                    // Pannello info
                    DrawInfoPanel(frame, faceRect.Width, faceRect.Height, distanceCm,
                        frameCount % DETECT_EVERY_N_FRAMES == 0 ? "DETECT" : "TRACK");

                    // -----------------------------------------------------------------
                    // OCCHIALI
                    // -----------------------------------------------------------------
                    var leftEye = points[36];
                    var rightEye = points[45];

                    float eyeWidth = rightEye.X - leftEye.X;
                    float eyeCenterX = (leftEye.X + rightEye.X) / 2f;
                    float eyeCenterY = (leftEye.Y + rightEye.Y) / 2f;
                    double eyeAngle = Math.Atan2(rightEye.Y - leftEye.Y, rightEye.X - leftEye.X) * 180.0 / Math.PI;

                    int glassNewW = (int)(eyeWidth * 1.8f);
                    int glassNewH = (int)(sunglasses.Height * (glassNewW / (float)sunglasses.Width));

                    ApplySmooth(ref glassX, ref glassY, ref glassW, ref glassA,
                        eyeCenterX - glassNewW / 2f,
                        eyeCenterY - glassNewH / 2f,
                        glassNewW, (float)eyeAngle);

                    OverlayAccessory(frame, sunglasses, (int)glassX, (int)glassY, (int)glassW, glassA);

                    // -----------------------------------------------------------------
                    // BARBA
                    // -----------------------------------------------------------------
                    var mouthLeft = points[48];
                    var mouthRight = points[54];

                    float mouthWidth = mouthRight.X - mouthLeft.X;
                    float beardNewW = mouthWidth * 2.2f;
                    float beardCenterX = (mouthLeft.X + mouthRight.X) / 2f;
                    int beardFinalW = (int)beardNewW;
                    double beardAngle = Math.Atan2(mouthRight.Y - mouthLeft.Y, mouthRight.X - mouthLeft.X) * 180.0 / Math.PI;

                    float beardPosX = beardCenterX - beardFinalW / 2f;
                    float beardPosY = mouthLeft.Y;

                    ApplySmooth(ref beardX, ref beardY, ref beardW, ref beardA,
                        beardPosX, beardPosY, beardFinalW, (float)beardAngle);

                    OverlayAccessory(frame, beard, (int)beardX, (int)beardY, (int)beardW, beardA);
                }
            }
            else
            {
                Cv2.PutText(frame, "Nessun volto rilevato",
                    new Point(10, 30), HersheyFonts.HersheySimplex, 0.8,
                    Scalar.FromRgb(0, 0, 255), 2);
            }

            Cv2.ImShow("Face Filter - ESC per uscire", frame);

            if (Cv2.WaitKey(1) == 27)
                break;
        }

        tracker.Dispose();
        capture.Release();
        Cv2.DestroyAllWindows();
    }

    // -------------------------------------------------------------------------
    // DrawInfoPanel: pannello info con dimensione volto, distanza e modalità
    // modalità = "DETECT" quando usa il face detector, "TRACK" quando usa il tracker
    // -------------------------------------------------------------------------
    static void DrawInfoPanel(Mat frame, int faceW, int faceH, float distanceCm, string mode)
    {
        int panelX = 10, panelY = 10, panelW = 300, panelH = 100;

        Cv2.Rectangle(frame, new Rect(panelX, panelY, panelW, panelH), Scalar.FromRgb(0, 0, 0), -1);
        Cv2.Rectangle(frame, new Rect(panelX, panelY, panelW, panelH), Scalar.FromRgb(255, 255, 255), 1);

        Cv2.PutText(frame, $"Volto: {faceW} x {faceH} px",
            new Point(panelX + 8, panelY + 28),
            HersheyFonts.HersheySimplex, 0.6,
            Scalar.FromRgb(0, 255, 255), 1);

        Cv2.PutText(frame, $"Distanza: ~{distanceCm:F0} cm",
            new Point(panelX + 8, panelY + 58),
            HersheyFonts.HersheySimplex, 0.6,
            Scalar.FromRgb(0, 255, 150), 1);

        // Modalità: verde = tracker attivo, giallo = detector
        var modeColor = mode == "TRACK" ? Scalar.FromRgb(0, 255, 0) : Scalar.FromRgb(0, 200, 255);
        Cv2.PutText(frame, $"Modalita: {mode}",
            new Point(panelX + 8, panelY + 88),
            HersheyFonts.HersheySimplex, 0.6,
            modeColor, 1);
    }

    // -------------------------------------------------------------------------
    // ApplySmooth: interpolazione lineare (LERP) sulla posizione dell'accessorio
    // -------------------------------------------------------------------------
    static void ApplySmooth(ref float sx, ref float sy, ref float sw, ref float sa,
                             float newX, float newY, float newW, float newA)
    {
        if (sx < 0) { sx = newX; sy = newY; sw = newW; sa = newA; }
        else
        {
            sx = sx * SMOOTH + newX * (1 - SMOOTH);
            sy = sy * SMOOTH + newY * (1 - SMOOTH);
            sw = sw * SMOOTH + newW * (1 - SMOOTH);
            sa = sa * SMOOTH + newA * (1 - SMOOTH);
        }
    }

    // -------------------------------------------------------------------------
    // OverlayAccessory: ridimensiona, ruota e sovrappone un accessorio PNG
    // -------------------------------------------------------------------------
    static void OverlayAccessory(Mat background, Mat overlay, int x, int y, int width, float angle)
    {
        int height = (int)(overlay.Height * (width / (float)overlay.Width));
        if (width <= 0 || height <= 0) return;

        var resized = new Mat();
        Cv2.Resize(overlay, resized, new Size(width, height));

        var rotMatrix = Cv2.GetRotationMatrix2D(new Point2f(width / 2f, height / 2f), angle, 1.0);
        var rotated = new Mat();
        Cv2.WarpAffine(resized, rotated, rotMatrix, new Size(width, height),
            flags: InterpolationFlags.Linear,
            borderMode: BorderTypes.Constant,
            borderValue: Scalar.All(0));

        OverlayPng(background, rotated, x, y);
    }

    // -------------------------------------------------------------------------
    // OverlayPng: sovrappone PNG con trasparenza usando alpha blending pixel per pixel
    // -------------------------------------------------------------------------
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