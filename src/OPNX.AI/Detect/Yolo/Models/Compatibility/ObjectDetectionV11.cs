#nullable disable
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Models.V8;

namespace OPNX.AI.Detect.Yolo.Models.V11;

/// <summary>Compatibility entry point. New callers can use <see cref="YoloV11Predictor"/>.</summary>
public sealed class ObjectDetectionV11 : ObjectDetectionV8
{
    #region Constructors
    public ObjectDetectionV11(string modelPath, string labelPath, Device_Providor_Types providor)
        : this(modelPath, labelPath, providor, YoloTask.None) { }

    public ObjectDetectionV11(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        : base(modelPath, labelPath, providor, task) { }
    #endregion

    #region Properties
    public override YoloVersion Version => YoloVersion.V11;
    #endregion

    #region Private / Protected Methods
    protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat)
        => ReadOutputs(srcMat, outputs =>
        {
            if (outputs.Length == 6)
                outputs = [YoloV11Predictor.DecodeHeads(outputs, Output_Array, Input_Size)];
            return ParseCandidates(outputs, srcMat.Width, srcMat.Height, YoloTask.Detection);
        });
    #endregion

    #region Public Methods
    public static new IPredictor Create(string modelPath, string labelPath, Device_Providor_Types providor) =>
        Create(modelPath, labelPath, providor, YoloTask.None);

    public static new IPredictor Create(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None) =>
        new ObjectDetectionV11(modelPath, labelPath, providor, task);
    #endregion
}
