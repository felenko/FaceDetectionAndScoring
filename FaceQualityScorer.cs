using System.Drawing;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Face;
using Emgu.CV.Structure;
using Emgu.CV.Util;

namespace FaceRecognitionScoring;

public class FaceQualityScorer
{
    private readonly CascadeClassifier _faceDetector;
    private readonly CascadeClassifier _eyeDetector;
    private readonly FacemarkLBF _facemark;

    public FaceQualityScorer()
    {
        // Initialize the face and eye detectors
        _faceDetector = new CascadeClassifier("haarcascade_frontalface_default.xml");
        _eyeDetector = new CascadeClassifier("haarcascade_eye.xml");

        // Initialize facial landmark detector

        var param = new FacemarkLBFParams();
        _facemark = new FacemarkLBF(param);
        //_facemark.LoadModel("lbfmodel.yaml");
    }
    public static class ImageSizeQuality
    {
        /// <summary>
        /// Whole-number quality 0..100 from image dimensions.
        /// 0 if any dimension < minPx; linearly ramps to 100 by maxPx.
        /// </summary>
        public static int Score(int widthPx, int heightPx, int minPx = 50, int maxPx = 50)
        {
            if (widthPx <= 0 || heightPx <= 0) return 0;

            int dMin = Math.Min(widthPx, heightPx);
            if (dMin < minPx) return 0;
            if (dMin >= maxPx) return 100;

            double t = (double)(dMin - minPx) / (maxPx - minPx); // 0..1
            int score = (int)Math.Round(t * 100.0, MidpointRounding.AwayFromZero);
            return Math.Clamp(score, 0, 100);
        }
    }
    public int ScoreFaceImage(string imagePath, Rectangle[] faces)
    {
        try
        {
            Console.WriteLine($"Processing image: {imagePath}");
            // Load the image
            using (var image = new Image<Bgr, byte>(imagePath))
            {
                // Convert to grayscale for processing
                var grayImage = image.Convert<Gray, byte>();

                // Detect faces
                

                // If no face is detected, return 0
                if (faces.Length == 0)
                    return 0;

                // Get the largest face (assuming it's the main subject)
                var mainFace = faces.OrderByDescending(f => f.Width * f.Height).First();

                // Extract face region
                var faceRegion = grayImage.Copy(mainFace);

                // Calculate scores based on multiple factors
                int finalScore = 0;

                // 1. Face size score (25 points)
                int faceSize = mainFace.Width * mainFace.Height;
                int imageTotalSize = grayImage.Width * grayImage.Height;
                double faceRatio = (double)faceSize / imageTotalSize;
                int faceScoreSize = (int)(((double)ImageSizeQuality.Score(mainFace.Width, mainFace.Height))/100*30);

                // 3. Brightness and contrast score (20 points)
                double mean = faceRegion.GetAverage().Intensity;
                double stdDev = GetStandardDeviation(faceRegion);
                int brightnessScore = (int)(10 * (1 - Math.Abs(mean - 128) / 128));
                int contrastScore = (int)(Math.Min(stdDev / 10, 1) * 10);

                // 4. Eye detection score (20 points)
                var eyes = _eyeDetector.DetectMultiScale(faceRegion);
                int eyeScore = eyes.Length >= 2 ? 20 : (eyes.Length == 1 ? 10 : 0);

                // 5. Face tilt score (10 points) - Now properly calculated
                int tiltScore = CalculateFaceTiltScore(grayImage, faces);

                // 6. Blur detection score (10 points)
                double blurScore = DetectBlur(faceRegion);
                int blurScorePoints = (int)(15 * (1 - Math.Min(blurScore / 100, 1)));

                // Calculate final score
                finalScore = faceScoreSize + brightnessScore + contrastScore + eyeScore + tiltScore + blurScorePoints;
                Console.WriteLine($"Face Size Score: {faceScoreSize}");
                Console.WriteLine($"Brightness Score: {brightnessScore}");
                Console.WriteLine($"Contrast Score: {contrastScore}");
                Console.WriteLine($"Eye Detection Score: {eyeScore}");
                Console.WriteLine($"Blur Detection Score: {blurScorePoints}");
                // Ensure score is between 0 and 100
                return Math.Max(0, Math.Min(100, finalScore));
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error processing image: {ex.Message}");
            return 0;
        }
    }

    private int CalculateFaceTiltScore(Image<Gray, byte> image, Rectangle[] faces)
    {
        try
        {
            // Detect facial landmarks for the faces
            VectorOfVectorOfPointF landmarks = new VectorOfVectorOfPointF();
            VectorOfRect facesVector = new VectorOfRect(faces);
            bool success = _facemark.Fit(image, facesVector, landmarks);

            if (!success || landmarks.Size == 0)
            {
                // If landmarks detection fails, fall back to eye-based tilt calculation
                return CalculateTiltFromEyes(image, faces[0]);
            }

            // Get the largest face landmarks
            PointF[] facePoints = landmarks[0].ToArray();

            // Get eye positions (typically indices 36-41 for left eye, 42-47 for right eye in 68-point model)
            PointF leftEyeCenter = new PointF(
                (facePoints[36].X + facePoints[37].X + facePoints[38].X + facePoints[39].X + facePoints[40].X + facePoints[41].X) / 6,
                (facePoints[36].Y + facePoints[37].Y + facePoints[38].Y + facePoints[39].Y + facePoints[40].Y + facePoints[41].Y) / 6);

            PointF rightEyeCenter = new PointF(
                (facePoints[42].X + facePoints[43].X + facePoints[44].X + facePoints[45].X + facePoints[46].X + facePoints[47].X) / 6,
                (facePoints[42].Y + facePoints[43].Y + facePoints[44].Y + facePoints[45].Y + facePoints[46].Y + facePoints[47].Y) / 6);

            // Calculate angle
            double deltaY = rightEyeCenter.Y - leftEyeCenter.Y;
            double deltaX = rightEyeCenter.X - leftEyeCenter.X;
            double angleInDegrees = Math.Atan2(deltaY, deltaX) * 180.0 / Math.PI;

            // Calculate tilt score (0-10) based on angle deviation from horizontal
            double tiltDeviation = Math.Abs(angleInDegrees);
            int tiltScore = (int)(15 * Math.Max(0, 1 - tiltDeviation / 45.0));

            return tiltScore;
        }
        catch (Exception)
        {
            // If any error occurs, fall back to a simpler method
            return CalculateTiltFromEyes(image, faces[0]);
        }
    }

    private int CalculateTiltFromEyes(Image<Gray, byte> image, Rectangle face)
    {
        try
        {
            // Extract just the face region
            using (var faceRegion = image.Copy(face))
            {
                // Detect eyes in the face region
                var eyes = _eyeDetector.DetectMultiScale(faceRegion);

                if (eyes.Length < 2)
                    return 5; // Middle score if we can't detect both eyes

                // Get the two largest eyes
                var largestEyes = eyes.OrderByDescending(e => e.Width * e.Height).Take(2).ToArray();

                // Calculate eye centers
                Point leftEyeCenter = new Point(
                    largestEyes[0].X + largestEyes[0].Width / 2,
                    largestEyes[0].Y + largestEyes[0].Height / 2);

                Point rightEyeCenter = new Point(
                    largestEyes[1].X + largestEyes[1].Width / 2,
                    largestEyes[1].Y + largestEyes[1].Height / 2);

                // Ensure left eye is left of right eye
                if (leftEyeCenter.X > rightEyeCenter.X)
                {
                    var temp = leftEyeCenter;
                    leftEyeCenter = rightEyeCenter;
                    rightEyeCenter = temp;
                }

                // Calculate angle
                double deltaY = rightEyeCenter.Y - leftEyeCenter.Y;
                double deltaX = rightEyeCenter.X - leftEyeCenter.X;
                double angleInDegrees = Math.Atan2(deltaY, deltaX) * 180.0 / Math.PI;

                // Calculate tilt score (0-10) based on angle deviation from horizontal
                double tiltDeviation = Math.Abs(angleInDegrees);
                int tiltScore = (int)(10 * Math.Max(0, 1 - tiltDeviation / 45.0));

                return tiltScore;
            }
        }
        catch (Exception)
        {
            // If we can't calculate tilt at all, return middle score
            return 5;
        }
    }

    private double GetStandardDeviation(Image<Gray, byte> image)
    {
        Mat mean = new Mat();
        Mat stdDev = new Mat();
        CvInvoke.MeanStdDev(image, mean, stdDev);
        return stdDev.GetData().Cast<double>().First();
    }

    private double DetectBlur(Image<Gray, byte> image)
    {
        // Laplacian method for blur detection
        Mat laplacian = new Mat();
        CvInvoke.Laplacian(image, laplacian, DepthType.Cv64F);

        Mat mean = new Mat();
        Mat stdDev = new Mat();
        CvInvoke.MeanStdDev(laplacian, mean, stdDev);

        double variance = Math.Pow(stdDev.GetData().Cast<double>().First(), 2);
        return variance;
    }
}