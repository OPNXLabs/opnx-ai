#nullable disable
namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public interface IPredictionGeometry
    {
        PredictionGeometryKind Kind { get; }
    }

    public enum PredictionGeometryKind
    {
        Rect,
        Mask,
        Keypoints,
        OrientedBox,
    }
}


