#nullable disable
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public class Prediction : IPrediction
    {
        #region Properties
        public required YoloLabel Label { get; init; }
        public required float Score { get; init; }
        // 내부 저장은 배열 (핫패스 최적)
        public required IPredictionGeometry[] Geometries { get; init; }

        // 인터페이스는 IReadOnlyList로 노출
        IReadOnlyList<IPredictionGeometry> IPrediction.Geometries => Geometries;

        public required RectangleF BoundingBox { get; init; }
        #endregion
    }
}


