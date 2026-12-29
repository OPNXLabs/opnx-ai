#nullable disable
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Abstractions
{

    public static class PredictionBuilder
    {
        #region Public Methods
        public static Prediction Create(YoloLabel label, float score, RectangleF boundingBox, params IPredictionGeometry[] geos)
            => new()
            {
                Label = label,
                Score = score,
                BoundingBox = boundingBox,
                Geometries = geos.Length == 0 ? [] : geos
            };

        public static Prediction Detection(YoloLabel label, float score, RectangleF rect) =>
            Create(label, score, rect, new RectGeometry(rect));

        public static Prediction Pose(YoloLabel label, float score, RectangleF rect, IReadOnlyList<KeyPointF> kps) =>
            Create(label, score, rect, new RectGeometry(rect), new KeypointsGeometry(kps));

        public static Prediction Seg(YoloLabel label, float score, RectangleF rect, int mw, int mh, ReadOnlyMemory<byte> mask) =>
            Create(label, score, rect, new RectGeometry(rect), new BitPackedMaskGeometry(mw, mh, mask));

        public static Prediction Obb(YoloLabel label, float score, PointF c, float w, float h, float angle,
            AngleUnit unit = AngleUnit.Radians, RectangleF? aabbFromModel = null)
        {
            var rotated = new OrientedBoxGeometry(c, w, h, angle, unit);
            var bounds = aabbFromModel ?? GeometryMath.ObbToAabb(rotated);
            return Create(label, score, bounds, new RectGeometry(bounds), rotated);
        }

        public static Prediction Classification(YoloLabel label, float score) =>
            Create(label, score, RectangleF.Empty);
        #endregion
    }
}
