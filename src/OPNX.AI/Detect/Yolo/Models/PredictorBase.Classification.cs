#nullable disable
using Microsoft.ML.OnnxRuntime.Tensors;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models;

public abstract partial class PredictorBase
{
    #region Private / Protected Methods
    private IReadOnlyList<IPrediction> ParseClassification(DenseTensor<float>[] outputs)
    {
        if (outputs.Length != 1 || outputs[0] is not { } tensor ||
            (tensor.Rank != 1 && (tensor.Rank != 2 || tensor.Dimensions[0] != 1)))
            throw new InvalidDataException("Classification requires one [1, classes] or [classes] output.");

        var scores = tensor.Buffer.Span;
        var labels = GetLabels(scores.Length, useCocoFallback: false);
        double total = 0;
        float max = float.NegativeInfinity;
        bool outsideRange = false;
        foreach (var score in scores)
        {
            if (!float.IsFinite(score)) throw new InvalidDataException("Invalid classification score.");
            total += score;
            max = Math.Max(max, score);
            outsideRange |= score < 0 || score > 1;
        }

        // YOLOv5 exports logits. Modern classification heads normally export probabilities.
        bool logits = Version == YoloVersion.V5 || Math.Abs(total - 1) > 0.001 || outsideRange;
        if (logits)
        {
            total = 0;
            for (int i = 0; i < scores.Length; i++)
                total += scores[i] = MathF.Exp(scores[i] - max);
        }

        List<Prediction> results = [];
        for (int i = 0; i < labels.Length; i++)
        {
            float score = logits ? (float)(scores[i] / total) : scores[i];
            if (score >= Confidence && Accepts(labels[i]))
                results.Add(PredictionBuilder.Classification(labels[i], score));
        }
        results.Sort((a, b) => b.Score.CompareTo(a.Score));
        return results;
    }
    #endregion
}
