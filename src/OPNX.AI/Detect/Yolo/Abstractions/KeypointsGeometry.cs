#nullable disable
namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public readonly record struct KeyPointF(float X, float Y, float Confidence);

    public sealed record KeypointsGeometry(IReadOnlyList<KeyPointF> Points) : IPredictionGeometry
    {
        #region Properties
        public PredictionGeometryKind Kind => PredictionGeometryKind.Keypoints;
        #endregion
    }
}


