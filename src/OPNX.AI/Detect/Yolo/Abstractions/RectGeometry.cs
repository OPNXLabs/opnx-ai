#nullable disable
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public sealed record RectGeometry(RectangleF Rect) : IPredictionGeometry
    {
        #region Properties
        public PredictionGeometryKind Kind => PredictionGeometryKind.Rect;
        #endregion
    }
}


