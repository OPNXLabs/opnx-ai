#nullable disable
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models.V11;

public sealed partial class YoloV11Predictor
{
    #region Private / Protected Methods
    protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat)
        => ReadOutputs(srcMat, outputs =>
        {
            if (outputs.Length == 6)
                outputs = [DecodeHeads(outputs, Output_Array, Input_Size)];
            return ParseCandidates(outputs, srcMat.Width, srcMat.Height, YoloTask.Detection);
        });

    internal static DenseTensor<float> DecodeHeads(DenseTensor<float>[] outputs, string[] names, Size inputSize)
    {
        // Split exports expose reg1/cls1 through reg3/cls3 in NCHW order.
        List<(DenseTensor<float> Boxes, DenseTensor<float> Scores)> heads = [];
        int count = 0, classes = 0;
        for (int level = 1; level <= 3; level++)
        {
            int reg = Array.IndexOf(names, $"reg{level}");
            int cls = Array.IndexOf(names, $"cls{level}");
            if (reg < 0 || cls < 0 || outputs[reg]?.Rank != 4 || outputs[cls]?.Rank != 4)
                throw new InvalidDataException("Expected three YOLOv11 regression and classification pairs.");
            var boxes = outputs[reg];
            var scores = outputs[cls];
            var dims = boxes.Dimensions;
            if (level == 1) classes = scores.Dimensions[1];
            if (dims[0] != 1 || dims[1] != 64 || scores.Dimensions[0] != 1 || classes <= 0 ||
                scores.Dimensions[1] != classes || !dims[2..].SequenceEqual(scores.Dimensions[2..]))
                throw new InvalidDataException("Incompatible YOLOv11 head dimensions.");
            count += dims[2] * dims[3];
            heads.Add((boxes, scores));
        }

        var decoded = new DenseTensor<float>([1, 4 + classes, count]);
        int index = 0;
        foreach (var (boxes, scores) in heads)
        {
            int rows = boxes.Dimensions[2], columns = boxes.Dimensions[3];
            int size = rows * columns;
            float strideX = (float)inputSize.Width / columns, strideY = (float)inputSize.Height / rows;
            for (int pixel = 0; pixel < size; pixel++, index++)
            {
                float left = Distance(boxes, 0, pixel, size);
                float top = Distance(boxes, 1, pixel, size);
                float right = Distance(boxes, 2, pixel, size);
                float bottom = Distance(boxes, 3, pixel, size);
                decoded[0, 0, index] = (pixel % columns + 0.5f + (right - left) / 2) * strideX;
                decoded[0, 1, index] = (pixel / columns + 0.5f + (bottom - top) / 2) * strideY;
                decoded[0, 2, index] = (left + right) * strideX;
                decoded[0, 3, index] = (top + bottom) * strideY;
                for (int c = 0; c < classes; c++)
                    decoded[0, c + 4, index] = 1 / (1 + MathF.Exp(-scores.Buffer.Span[c * size + pixel]));
            }
        }
        return decoded;
    }

    private static float Distance(DenseTensor<float> boxes, int side, int pixel, int size)
    {
        const int bins = 16;
        var data = boxes.Buffer.Span;
        int start = side * bins * size + pixel;
        float max = float.NegativeInfinity;
        for (int bin = 0; bin < bins; bin++)
            max = Math.Max(max, data[start + bin * size]);
        float sum = 0, weighted = 0;
        for (int bin = 0; bin < bins; bin++)
        {
            float weight = MathF.Exp(data[start + bin * size] - max);
            sum += weight;
            weighted += bin * weight;
        }
        return weighted / sum;
    }
    #endregion
}
