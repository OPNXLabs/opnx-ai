#nullable disable
using OpenCvSharp;

namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public interface IPredictor : IDisposable
    {
        IReadOnlyList<IPrediction> Predict(Mat srcMat, float confidence = 0.20f, string[] detectedObjectNames = null);

        /// <summary>Runs the requested task once. None uses DefaultTask.</summary>
        IReadOnlyList<IPrediction> Predict(Mat srcMat, YoloTask task, float confidence = 0.20f,
            string[] detectedObjectNames = null) =>
            task == YoloTask.None || task == DefaultTask
                ? Predict(srcMat, confidence, detectedObjectNames)
                : throw new NotSupportedException($"This predictor does not implement {task}.");

        /// <summary>Creation override, then ONNX task metadata, then Detection.</summary>
        YoloTask DefaultTask => YoloTask.Detection;
        YoloVersion Version { get; }
    }
}


