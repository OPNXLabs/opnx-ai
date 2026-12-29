#nullable disable
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models.V9;

/// <summary>Compatibility entry point. New callers can use <see cref="YoloV9Predictor"/>.</summary>
public class ObjectDetectionV9 : YoloV9Predictor
{
    #region Constructors
    private ObjectDetectionV9(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        : base(modelPath, labelPath, providor, task) { }
    #endregion

    #region Public Methods
    public static IPredictor Create(string modelPath, string labelPath, Device_Providor_Types providor) =>
        Create(modelPath, labelPath, providor, YoloTask.None);

    public static new IPredictor Create(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None) =>
        new ObjectDetectionV9(modelPath, labelPath, providor, task);
    #endregion
}
