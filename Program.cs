using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Dnn;
using Emgu.CV.Structure;
using FaceDetection;
using FaceDetectionYunet;
using System.Drawing;
using System.Drawing.Imaging;
using System.Xml.Linq;
using DnnBackend = Emgu.CV.Dnn.Backend;
bool useWebcam = false;
new diagnostics().Diagnostics();

string modelPath = "face_detection_yunet_2022mar.onnx";
bool renderConfidence = true;

string sfaceModelPath = "face_recognition_sface_2021dec.onnx";
float SIMILARITY_THRESHOLD = 0.55f; // higher = stricter (cosine similarity in [0..1])
string uniquesOutDir = "unique_faces";
Directory.CreateDirectory(uniquesOutDir);
string windowName = "Face detection (press any key to exit)";
CvInvoke.NamedWindow(windowName, WindowFlags.AutoSize);



// Pick the right backend explicitly (helps a lot on Windows)

string videoPath = "examples/doorbell2.mp4";

using var capture = useWebcam
    ? new VideoCapture(0, VideoCapture.API.DShow)        // try DShow; MSMF can be flaky
    : new VideoCapture(System.IO.Path.GetFullPath(videoPath));

if (!capture.IsOpened)
    throw new InvalidOperationException("Cannot open video source.");

// Optional: force a sane size/FPS for webcams
// capture.Set(CapProp.FrameWidth, 1280);
// capture.Set(CapProp.FrameHeight, 720);
// capture.Set(CapProp.Fps, 30);

var frame = new Mat();
bool got = false;

// Try Read() with warm-up
for (int i = 0; i < 30; i++)
{
    got = capture.Read(frame) && !frame.IsEmpty;
    if (got) break;
    Thread.Sleep(33); // ~1 frame @30fps
}

if (!got)
{
    // Fallback: Grab/Retrieve sometimes succeeds when Read() doesn’t
    for (int i = 0; i < 30 && !got; i++)
    {
        if (capture.Grab())
        {
            capture.Retrieve(frame);
            got = !frame.IsEmpty;
        }
        if (!got) Thread.Sleep(33);
    }
}

if (!got)
    throw new InvalidOperationException("Failed to read initial frame after retries.");

// Grab first non-empty frame so we know dimensions

for (int i = 0; i < 10 && (frame.IsEmpty || frame.Width == 0); i++)
{
    capture.Read(frame);
    CvInvoke.WaitKey(1);
}
if (frame.IsEmpty) throw new InvalidOperationException("Failed to read initial frame.");

// Create detector with the *actual* frame size
using var detector = new FaceDetectorYN(
    model: modelPath,
    config: string.Empty,
    inputSize: new Size(frame.Width, frame.Height), // no SetInputSize needed
    scoreThreshold: 0.9f,
    nmsThreshold: 0.3f,
    topK: 5000,
    backendId: DnnBackend.Default,
    targetId: Target.Cpu);

using var recognizer = new FaceRecognizerSF(sfaceModelPath, "", 0, 0);
var uniqueFaces = new List<UniqueFace>();   // memory of identities
CvInvoke.NamedWindow("Unique faces", WindowFlags.AutoSize);
var faces = new Mat();

// Main loop
while (true)
{
    if (!capture.Read(frame) || frame.IsEmpty)
        break; // EOF / camera hiccup

    detector.Detect(frame, faces);
    if (recognizer != null) Extract(recognizer);
    DrawDetectedFaces(frame, faces, renderConfidence);

    CvInvoke.Imshow(windowName, frame);
    int key = CvInvoke.WaitKey(1);
    if (key >= 0 && key != 255) break;
}

FaceDetectorYN InitializeFaceDetectionModel(Size inputSize) => new FaceDetectorYN(
    model: "face_detection_yunet_2022mar.onnx",
    config: string.Empty,
    inputSize: inputSize,
    scoreThreshold: 0.9f,
    nmsThreshold: 0.3f,
    topK: 5000,
    backendId: Emgu.CV.Dnn.Backend.Default,
    targetId: Target.Cpu);


void DrawText(string text, Mat frame2)
{
    
    int margin = 10;
    int fontScale = 1;
    int thickness = 2;
    var  baseline = 0;
    var textSize = CvInvoke.GetTextSize(text, FontFace.HersheySimplex, fontScale, thickness, ref  baseline );
    var textPoint = new Point(margin, frame2.Height - margin);

    CvInvoke.PutText(
        frame2,
        text,
        textPoint,
        FontFace.HersheySimplex,
        fontScale,
        new MCvScalar(0, 255, 0),
        thickness);
}

void DrawDetectedFaces(Mat frame, Mat faces, bool renderConfidence)
{
    if (faces.Rows <= 0)
    {
        return;
    }

    // facesData is multidimensional array.
    // The first dimension is the index of the face, the second dimension is the data for that face.
    // The data for each face is 15 elements long:
    //  - the first 4 elements are the bounding box of the face (x, y, width, height)
    //  - the next 10 elements are the x and y coordinates of 5 facial landmarks:
    //      right eye, left eye, nose tip, right mouth corner, left mouth corner
    //  - the last element is the confidence score
    var facesData = (float[,])faces.GetData(jagged: true);

    for (var i = 0; i < facesData.GetLength(0); i++)
    {
        DrawFaceRectangle(frame, (int)facesData[i, 0], (int)facesData[i, 1], (int)facesData[i, 2], (int)facesData[i, 3]);
        DrawFaceLandMarks(frame, i, facesData);

        if (renderConfidence)
        {
            DrawConfidenceText(frame, (int)facesData[i, 0], (int)facesData[i, 1] - 5, facesData[i, 14]);
        }
    }
}

void DrawFaceRectangle(Mat frame, int x, int y, int width, int height)
{
    var faceRectangle = new Rectangle(x, y, width, height);
    CvInvoke.Rectangle(frame, faceRectangle, new MCvScalar(0, 255, 0), 1);
}

void DrawFaceLandMarks(Mat frame, int faceIndex, float[,] facesData)
{
    var landMarkColors = new MCvScalar[]
    {
        new MCvScalar(255, 0, 0),   // right eye
        new MCvScalar(0, 0, 255),   // left eye
        new MCvScalar(0, 255, 0),   // nose tip
        new MCvScalar(255, 0, 255), // right mouth corner
        new MCvScalar(0, 255, 255)  // left mouth corner
    };

    for (var landMark = 0; landMark < 5; landMark++)
    {
        var x = (int)facesData[faceIndex, 4 + landMark * 2];
        var y = (int)facesData[faceIndex, 4 + landMark * 2 + 1];
        CvInvoke.Circle(frame, new Point(x, y), 2, landMarkColors[landMark], -1);
    }
}

void DrawConfidenceText(Mat frame, int x, int y, float confidence)
{
    CvInvoke.PutText(frame, $"{confidence:N4}", new Point(x, y), FontFace.HersheyComplex, 0.3, new MCvScalar(0, 0, 255), 1);
}

Bitmap MatToBitmap(Mat mat)
{
    var image = mat.ToImage<Bgr, byte>();
    var bitmap = image.ToBitmap();
    return bitmap;
}

static Rectangle ClampRect(Rectangle r, Size s)
{
    int x = Math.Max(0, Math.Min(r.X, s.Width - 1));
    int y = Math.Max(0, Math.Min(r.Y, s.Height - 1));
    int w = Math.Max(1, Math.Min(r.Width, s.Width - x));
    int h = Math.Max(1, Math.Min(r.Height, s.Height - y));
    return new Rectangle(x, y, w, h);
}

// build 5-point landmark Mat (shape 1x5x2 or 5x2 float) expected by FaceRecognizerSF.AlignCrop
static Mat BuildLandmarkMat(float[,] facesData, int i)
{
    // YuNet order: re, le, nose, rm, lm  (5 points)
    var lm = new float[10];
    for (int p = 0; p < 5; p++)
    {
        lm[p * 2 + 0] = facesData[i, 4 + p * 2];
        lm[p * 2 + 1] = facesData[i, 4 + p * 2 + 1];
    }
    var m = new Mat(5, 2, DepthType.Cv32F, 1);
    m.SetTo<float>(lm);
    return m;
}

// tile thumbnails into a single image
static Mat MakeGallery(IReadOnlyList<UniqueFace> items, int tileW = 96, int tileH = 96, int perRow = 8)
{
    if (items.Count == 0) return new Mat(1, 1, DepthType.Cv8U, 3);
    int rows = (int)Math.Ceiling(items.Count / (double)perRow);
    var canvas = new Mat(rows * tileH, perRow * tileW, DepthType.Cv8U, 3);
    canvas.SetTo(new MCvScalar(32, 32, 32));
    for (int idx = 0; idx < items.Count; idx++)
    {
        int r = idx / perRow, c = idx % perRow;
        var dstRoi = new Rectangle(c * tileW, r * tileH, tileW, tileH);
        using var resized = new Mat();
        CvInvoke.Resize(items[idx].ThumbBgr, resized, new Size(tileW, tileH), 0, 0, Inter.Linear);
        resized.CopyTo(new Mat(canvas, dstRoi));
        CvInvoke.PutText(canvas, $"#{items[idx].Id} ({items[idx].Hits})",
            new Point(dstRoi.X + 4, dstRoi.Y + tileH - 6),
            FontFace.HersheySimplex, 0.35, new MCvScalar(255, 255, 255), 1);
    }
    return canvas;
}

void Extract(FaceRecognizerSF recognizer)
{
    if (faces.Rows > 0)
    {
        var facesData = (float[,])faces.GetData(jagged: true);

        for (int i = 0; i < facesData.GetLength(0); i++)
        {
            int x = (int)facesData[i, 0], y = (int)facesData[i, 1];
            int w = (int)facesData[i, 2], h = (int)facesData[i, 3];
            var box = ClampRect(new Rectangle(x, y, w, h), frame.Size);

            // Build landmark Mat
            using var lm = BuildLandmarkMat(facesData, i);

            // Align + crop to standard chip (112x112 expected by SFace)
            using var aligned = new Mat();
            recognizer.AlignCrop(frame, lm, aligned);

            // Optional: skip tiny or low-confidence faces
            float conf = facesData[i, 14];
            if (conf < 0.90f) continue;

            // Feature embedding
            using var feat = new Mat();
            recognizer.Feature(aligned, feat); // row vector

            // Compare to existing unique faces (cosine similarity)
            float bestSim = 0f;
            int bestIdx = -1;
            for (int u = 0; u < uniqueFaces.Count; u++)
            {
                double sim = recognizer.Match(feat, uniqueFaces[u].Feature, FaceRecognizerSF.DisType.Cosine);
                if (sim > bestSim)
                {
                    bestSim = (float)sim;
                    bestIdx = u;
                }
            }

            // Create a nice thumbnail from the original frame region
            using var thumb = new Mat(frame, box);

            if (bestSim >= SIMILARITY_THRESHOLD && bestIdx >= 0)
            {
                // same identity; update stats (optional: replace thumbnail if sharper)
                uniqueFaces[bestIdx].Hits++;
            }
            else
            {
                // new identity
                int newId = uniqueFaces.Count + 1;
                // persist copies: feat.Clone() and thumb.Clone() because locals will Dispose
                var featCloned = feat.Clone();
                var thumbCloned = thumb.Clone();
                uniqueFaces.Add(new UniqueFace(newId, featCloned, thumbCloned));

                // also save to disk
                string outPath = Path.Combine(uniquesOutDir, $"face_{newId:D3}.png");
                thumbCloned.Save(outPath);
            }
        }

        // render/update gallery window
        using var gallery = MakeGallery(uniqueFaces);
        CvInvoke.Imshow("Unique faces", gallery);
    }
}