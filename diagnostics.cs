using Emgu.CV;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.CvEnum;
using System;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Threading.Tasks;
namespace FaceDetectionYunet
{
    internal class diagnostics
    {
        static string FourCCToString(double fourccVal)
            {
                int v = (int)fourccVal;
                char c1 = (char)(v & 0xFF);
                char c2 = (char)((v >> 8) & 0xFF);
                char c3 = (char)((v >> 16) & 0xFF);
                char c4 = (char)((v >> 24) & 0xFF);
                return new string(new[] { c1, c2, c3, c4 });
            }

            static void TryOpen(string path, VideoCapture.API api)
            {
                Console.WriteLine($"> Trying {api} …");
                using var cap = new VideoCapture(path, api);

                if (!cap.IsOpened)
                {
                    Console.WriteLine("  not opened");
                    return;
                }

                // Some files need a seek to start
                cap.Set(CapProp.PosFrames, 0);

                Console.WriteLine("  opened");
                Console.WriteLine($"  width={cap.Get(CapProp.FrameWidth)} height={cap.Get(CapProp.FrameHeight)} " +
                                  $"fps={cap.Get(CapProp.Fps)} frames={cap.Get(CapProp.FrameCount)}");
                Console.WriteLine($"  codec={FourCCToString(cap.Get(CapProp.FourCC))}");

                using var frame = new Mat();

                // Try Read(); if false, try Grab()+Retrieve()
                bool ok = cap.Read(frame);
                if (!ok || frame.IsEmpty)
                {
                    bool grabbed = cap.Grab();
                    bool retrieved = grabbed && cap.Retrieve(frame);
                    ok = grabbed && retrieved && !frame.IsEmpty;
                    Console.WriteLine($"  Read() failed => fallback Grab/Retrieve: grabbed={grabbed} retrieved={retrieved}");
                }

                Console.WriteLine($"  first frame ok={ok}, empty={frame.IsEmpty}");
                Console.WriteLine(ok ? $"  SUCCESS with {api}" : $"  FAIL with {api}");
                Console.WriteLine();
            }

            
        
        public void Diagnostics()
        {
            Console.WriteLine(CvInvoke.BuildInformation);
            var path = System.IO.Path.GetFullPath(@"examples/doorbell1.mp4");
            var apis = new[]
                { VideoCapture.API.Ffmpeg, VideoCapture.API.DShow, VideoCapture.API.Any };

            foreach (var api in apis)
            {
                TryOpen(path, api);
            }
        }
    }
}
