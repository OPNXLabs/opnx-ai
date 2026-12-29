using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Abstractions;

public static class GeometryMath
{
    #region Public Methods
    public static RectangleF ObbToAabb(OrientedBoxGeometry obb)
    {
        float cosine = MathF.Abs(MathF.Cos(obb.AngleRadians));
        float sine = MathF.Abs(MathF.Sin(obb.AngleRadians));
        float dx = (cosine * obb.Width + sine * obb.Height) / 2;
        float dy = (sine * obb.Width + cosine * obb.Height) / 2;
        return RectangleF.FromLTRB(obb.Center.X - dx, obb.Center.Y - dy, obb.Center.X + dx, obb.Center.Y + dy);
    }
    #endregion
}
