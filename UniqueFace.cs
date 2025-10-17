using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace FaceDetectionYunet
{
    public class UniqueFace
    {
        public Mat Feature { get; } // 1xN float row vector
        public Mat ThumbBgr { get; } // thumbnail BGR
        public int Hits { get; set; }
        public readonly int Id;

        public UniqueFace(int id, Mat feat, Mat thumb)
        {
            Id = id;
            Feature = feat;
            ThumbBgr = thumb;
            Hits = 1;
        }
    }
}