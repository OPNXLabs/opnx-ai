#nullable disable
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Metadatas;
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Models;

public abstract partial class PredictorBase
{
    #region Private / Protected Methods
    private Prediction DecodePose(Func<int, int, float> Read, int i, int extraOffset,
        KeypointShape shape, YoloLabel label, float score, RectangleF rect, int width, int height)
    {
        var points = new KeyPointF[shape.Count];
        for (int k = 0; k < points.Length; k++)
        {
            int start = extraOffset + k * shape.Channels;
            points[k] = new KeyPointF(
                Math.Clamp(SourceX(Read(i, start)), 0, width),
                Math.Clamp(SourceY(Read(i, start + 1)), 0, height),
                shape.Channels == 3 ? Read(i, start + 2) : 1f);
        }
        return PredictionBuilder.Pose(label, score, rect, points);
    }
    #endregion
}
