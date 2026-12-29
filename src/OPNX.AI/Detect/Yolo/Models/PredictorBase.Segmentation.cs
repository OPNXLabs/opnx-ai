#nullable disable
using Microsoft.ML.OnnxRuntime.Tensors;
using OPNX.AI.Detect.Yolo.Abstractions;
using System.Buffers;

namespace OPNX.AI.Detect.Yolo.Models;

public abstract partial class PredictorBase
{
    #region Private / Protected Methods
    private Prediction DecodeMask(Prediction prediction, DenseTensor<float> prototypes, float[] coefficients)
    {
        int rows = prototypes.Dimensions[2], columns = prototypes.Dimensions[3];
        var rect = prediction.BoundingBox;
        int left = (int)MathF.Floor(rect.Left), top = (int)MathF.Floor(rect.Top);
        int width = (int)MathF.Ceiling(rect.Right) - left, height = (int)MathF.Ceiling(rect.Bottom) - top;
        var data = new byte[checked((width * height + 7) / 8)];
        // Include the adjacent prototype cells required by bilinear interpolation.
        float MapX(int x) => Math.Clamp((float)(((x + 0.5) * scaleX + padLeft) * columns / Input_Size.Width - 0.5), 0, columns - 1);
        float MapY(int y) => Math.Clamp((float)(((y + 0.5) * scaleY + padTop) * rows / Input_Size.Height - 0.5), 0, rows - 1);
        int startX = (int)MapX(left), startY = (int)MapY(top);
        int endX = Math.Min((int)MapX(left + width - 1) + 1, columns - 1);
        int endY = Math.Min((int)MapY(top + height - 1) + 1, rows - 1);
        int regionWidth = endX - startX + 1;
        int regionHeight = endY - startY + 1;
        int planeSize = checked(rows * columns);
        int regionSize = checked(regionWidth * regionHeight);
        var buffer = ArrayPool<float>.Shared.Rent(regionSize);
        try
        {
            var logits = buffer.AsSpan(0, regionSize);
            logits.Clear();
            var values = prototypes.Buffer.Span;
            for (int c = 0; c < coefficients.Length; c++)
            {
                float coefficient = coefficients[c];
                for (int y = 0; y < regionHeight; y++)
                {
                    int offset = c * planeSize + (startY + y) * columns + startX;
                    var source = values.Slice(offset, regionWidth);
                    var target = logits.Slice(y * regionWidth, regionWidth);
                    for (int x = 0; x < regionWidth; x++)
                        target[x] += coefficient * source[x];
                }
            }

            for (int y = 0; y < height; y++)
            {
                float py = MapY(y + top);
                int y0 = (int)py, y1 = Math.Min(y0 + 1, endY);
                int upperRow = (y0 - startY) * regionWidth;
                int lowerRow = (y1 - startY) * regionWidth;
                for (int x = 0; x < width; x++)
                {
                    float px = MapX(x + left);
                    int x0 = (int)px, x1 = Math.Min(x0 + 1, endX);
                    int col0 = x0 - startX, col1 = x1 - startX;
                    float upper = float.Lerp(logits[upperRow + col0], logits[upperRow + col1], px - x0);
                    float lower = float.Lerp(logits[lowerRow + col0], logits[lowerRow + col1], px - x0);
                    if (float.Lerp(upper, lower, py - y0) > 0)
                    {
                        int bit = y * width + x;
                        data[bit / 8] |= (byte)(1 << (bit % 8));
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }
        return PredictionBuilder.Seg(prediction.Label, prediction.Score, rect, width, height, data);
    }
    #endregion
}
