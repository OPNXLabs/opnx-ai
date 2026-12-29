#nullable disable
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models;

public abstract partial class PredictorBase
{
    #region Private / Protected Methods
    private static double RotatedIoU(OrientedBoxGeometry a, OrientedBoxGeometry b)
    {
        static Point2f[] Corners(OrientedBoxGeometry box) =>
            new RotatedRect(new Point2f(box.Center.X, box.Center.Y), new Size2f(box.Width, box.Height),
                box.AngleRadians * 180 / MathF.PI).Points();

        float intersection = Cv2.IntersectConvexConvex(Corners(a), Corners(b), out _);
        return intersection / (a.Width * a.Height + b.Width * b.Height - intersection);
    }
    #endregion
}
