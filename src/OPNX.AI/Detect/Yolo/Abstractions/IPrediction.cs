#nullable disable
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public interface IPrediction
    {
        public YoloLabel Label { get; }
        public float Score { get; }
        public IReadOnlyList<IPredictionGeometry> Geometries { get; }
        public RectangleF BoundingBox { get; }
    }
}


