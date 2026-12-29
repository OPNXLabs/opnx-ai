#nullable disable
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Metadatas;
using System.Buffers;
using System.Drawing;
using System.Numerics;

namespace OPNX.AI.Detect.Yolo.Models;

public abstract partial class PredictorBase
{
    #region Private / Protected Methods
    protected YoloLabel[] GetLabels(int count, bool useCocoFallback = true)
    {
        if (count <= 0 || (HasExplicitLabels && Labels.Length != count))
            throw new InvalidDataException($"Model output has {count} classes, but {Labels.Length} labels are configured.");
        if (count == Labels.Length && (HasExplicitLabels || useCocoFallback)) return Labels;
        return [.. Enumerable.Range(0, count).Select(id => new YoloLabel { Id = id, Name = id.ToString() })];
    }

    protected DenseTensor<float> RequireDetectionOutput(Mat srcMat, int rank, int features = 0)
    {
        return ValidateDetectionOutput(Inference(srcMat), rank, features);
    }

    private protected DenseTensor<float> ValidateDetectionOutput(DenseTensor<float>[] outputs, int rank, int features = 0)
    {
        if (outputs.Length != 1 || outputs[0] is not { } tensor || tensor.Rank != rank ||
            (rank == 3 && tensor.Dimensions[0] != 1) || (features > 0 && tensor.Dimensions[^1] != features))
            throw new InvalidDataException($"Unexpected {Version} detection output shape.");
        return tensor;
    }

    private protected IReadOnlyList<IPrediction> ParseFinalBoxes(DenseTensor<float> tensor)
    {
        var data = tensor.Buffer.Span;
        const int stride = 7;
        List<Prediction> predictions = [];
        for (int offset = 0; offset < data.Length; offset += stride)
        {
            var row = data.Slice(offset, stride);
            float score = row[6];
            int id = (int)row[5];
            if (score < Confidence || (uint)id >= (uint)Labels.Length || !Accepts(Labels[id])) continue;
            var corners = row[1..];
            float left = (corners[0] - padLeft) / (float)scaleX;
            float top = (corners[1] - padTop) / (float)scaleY;
            float width = (corners[2] - padLeft) / (float)scaleX - left;
            float height = (corners[3] - padTop) / (float)scaleY - top;
            predictions.Add(PredictionBuilder.Detection(Labels[id], score, new RectangleF(left, top, width, height)));
        }
        return Suppress(predictions);
    }

    protected IReadOnlyList<IPrediction> ParseCandidates(DenseTensor<float>[] outputs,
        int width, int height, YoloTask task, bool suppress = true)
    {
        bool segment = task == YoloTask.Segmentation;
        if (outputs.Length != (segment ? 2 : 1) || outputs.Any(t => t == null))
            throw new InvalidDataException($"Unexpected output count or tensor type for {task}.");

        var boxes = outputs.FirstOrDefault(t => t.Rank == 3);
        var prototypes = segment ? outputs.FirstOrDefault(t => t.Rank == 4) : null;
        if (boxes == null || boxes.Dimensions[0] != 1 ||
            (segment && (prototypes == null || prototypes.Dimensions[0] != 1)))
            throw new InvalidDataException($"Expected a single-image candidate tensor for {task} and NCHW prototypes for segmentation.");

        var shape = _keypointShape.Count == 0 ? new KeypointShape(17, 3) : _keypointShape;

        int extras = task switch
        {
            YoloTask.Segmentation => prototypes.Dimensions[1],
            YoloTask.Pose => checked(shape.Count * shape.Channels),
            YoloTask.OrientedBoundingBox => 1,
            _ => 0
        };
        if (segment && (extras < 1 || prototypes.Dimensions[2] < 1 || prototypes.Dimensions[3] < 1))
            throw new InvalidDataException("Empty segmentation prototypes.");
        bool endToEnd = Version == YoloVersion.V26 && IsEndToEnd(boxes, extras);
        bool rowMajor = endToEnd || Version is YoloVersion.V5 or YoloVersion.V7;
        int count = boxes.Dimensions[rowMajor ? 1 : 2];
        int features = boxes.Dimensions[rowMajor ? 2 : 1];
        int classOffset = rowMajor ? 5 : 4;
        int classCount = endToEnd ? Labels.Length : features - classOffset - extras;
        if (!endToEnd && !HasExplicitLabels && task == YoloTask.Detection && Model_Task is YoloTask.Pose or YoloTask.OrientedBoundingBox)
            throw new InvalidDataException("Detection requires explicit class labels when the model declares pose or OBB.");
        var labels = !HasExplicitLabels && task == YoloTask.Pose && classCount == 1
            ? [Labels[0]]
            : GetLabels(classCount);
        int extraOffset = endToEnd ? 6 : classOffset + labels.Length;
        List<Prediction> candidates = [];
        var maskRows = segment ? new Dictionary<Prediction, int>() : null;
        float Read(int index, int channel) => boxes.Buffer.Span[rowMajor ? index * features + channel : channel * count + index];

        float[] maxScores = null;
        try
        {
            if (!rowMajor && labels.Length >= 8)
            {
                maxScores = ArrayPool<float>.Shared.Rent(count);
                var maxima = maxScores.AsSpan(0, count);
                maxima.Fill(Confidence);
                var data = boxes.Buffer.Span;
                for (int c = 0; c < labels.Length; c++)
                {
                    var scores = data.Slice((classOffset + c) * count, count);
                    int pixel = 0;
                    for (; pixel <= count - Vector<float>.Count; pixel += Vector<float>.Count)
                    {
                        var previous = new Vector<float>(maxima[pixel..]);
                        var next = new Vector<float>(scores[pixel..]);
                        Vector.Max(next, previous).CopyTo(maxima[pixel..]);
                    }
                    for (; pixel < count; pixel++)
                        if (scores[pixel] > maxima[pixel]) maxima[pixel] = scores[pixel];
                }
            }
            for (int i = 0; i < count; i++)
            {
                if (maxScores != null && maxScores[i] <= Confidence) continue;
                int best = -1;
                float score = Confidence;
                if (endToEnd)
                {
                    score = Read(i, 4);
                    if (score <= Confidence) continue;
                    float id = Read(i, 5);
                    if (!float.IsFinite(id) || id < 0 || id >= labels.Length || id != MathF.Truncate(id))
                        throw new InvalidDataException("Invalid YOLO26 class index. Check model labels.");
                    best = (int)id;
                }
                else
                {
                    float objectness = rowMajor ? Read(i, 4) : 1f;
                    for (int c = 0; c < labels.Length; c++)
                    {
                        float value = Read(i, classOffset + c) * objectness;
                        if (value > score)
                        {
                            best = c;
                            score = value;
                        }
                    }
                }
                if (best < 0 || !float.IsFinite(score) || !Accepts(labels[best])) continue;
                var label = labels[best];
                float x = Read(i, 0), y = Read(i, 1), w = Read(i, 2), h = Read(i, 3);
                if (endToEnd && task != YoloTask.OrientedBoundingBox)
                {
                    w -= x;
                    h -= y;
                    x += w / 2;
                    y += h / 2;
                }
                if (!(w > 0 && h > 0) || !float.IsFinite(x + y + w + h)) continue;
                if (task == YoloTask.OrientedBoundingBox)
                {
                    float angle = Read(i, extraOffset);
                    if (float.IsFinite(angle))
                        candidates.Add(PredictionBuilder.Obb(label, score, new PointF(SourceX(x), SourceY(y)),
                            w / (float)scaleX, h / (float)scaleY, angle));
                    continue;
                }

                if (task == YoloTask.Detection)
                {
                    candidates.Add(PredictionBuilder.Detection(label, score, DetectionBounds(x, y, w, h, width, height)));
                    continue;
                }

                var rect = RectangleF.FromLTRB(
                    Math.Clamp(SourceX(x - w / 2), 0, width), Math.Clamp(SourceY(y - h / 2), 0, height),
                    Math.Clamp(SourceX(x + w / 2), 0, width), Math.Clamp(SourceY(y + h / 2), 0, height));
                if (rect.Width <= 0 || rect.Height <= 0) continue;

                if (task == YoloTask.Pose)
                    candidates.Add(DecodePose(Read, i, extraOffset, shape, label, score, rect, width, height));
                else
                {
                    var prediction = PredictionBuilder.Detection(label, score, rect);
                    candidates.Add(prediction);
                    if (segment) maskRows.Add(prediction, i);
                }
            }

        }
        finally
        {
            if (maxScores != null) ArrayPool<float>.Shared.Return(maxScores);
        }

        var selected = suppress && !endToEnd ? Suppress(candidates) : candidates;
        if (!segment) return selected;

        // Decode masks only for surviving boxes. Each mask is local to the integer pixel bounds.
        var coefficients = new float[extras];
        for (int i = 0; i < selected.Count; i++)
        {
            var prediction = selected[i];
            for (int channel = 0; channel < extras; channel++)
                coefficients[channel] = Read(maskRows[prediction], extraOffset + channel);
            selected[i] = DecodeMask(prediction, prototypes, coefficients);
        }
        return selected;
    }

    private bool IsEndToEnd(DenseTensor<float> boxes, int extras)
    {
        bool rows = boxes.Dimensions[2] == 6 + extras;
        bool channels = boxes.Dimensions[1] > 4 + extras &&
            (!HasExplicitLabels || boxes.Dimensions[1] == 4 + extras + Labels.Length);
        if (rows && channels && HasExplicitLabels)
            throw new InvalidDataException("Ambiguous YOLO26 output dimensions.");
        if (rows) return true;
        if (channels) return false;
        throw new InvalidDataException("Expected YOLO26 [1, count, 6 + extras] or [1, 4 + classes + extras, count].");
    }

    protected float SourceX(float x) => (float)((x - padLeft) / scaleX);
    protected float SourceY(float y) => (float)((y - padTop) / scaleY);
    #endregion
}
