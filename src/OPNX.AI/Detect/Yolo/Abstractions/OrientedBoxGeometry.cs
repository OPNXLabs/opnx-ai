#nullable disable
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public enum AngleUnit
    {
        Radians,
        Degrees,
    }

    public sealed record OrientedBoxGeometry(
        PointF Center,
        float Width,
        float Height,
        float Angle,
        AngleUnit Unit = AngleUnit.Radians
    ) : IPredictionGeometry
    {
        #region Properties
        public PredictionGeometryKind Kind => PredictionGeometryKind.OrientedBox;
        public float AngleRadians => Unit == AngleUnit.Radians ? Angle : (Angle * (MathF.PI / 180f));
        #endregion

        #region Public Methods
        public static OrientedBoxGeometry FromRectAndAngle(RectangleF rect, float angle, AngleUnit unit = AngleUnit.Radians)
        {
            var center = new PointF(rect.Left + rect.Width / 2f, rect.Top + rect.Height / 2f);
            return new OrientedBoxGeometry(center, rect.Width, rect.Height, angle, unit);
        }
        #endregion
    }
}


