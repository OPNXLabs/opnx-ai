#nullable disable
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Models.V8;

namespace OPNX.AI.Detect.Yolo.Models.V12;

/// <summary>Compatibility entry point. New callers can use <see cref="YoloV12Predictor"/>.</summary>
public sealed class ObjectDetectionV12 : ObjectDetectionV8
{
    #region Constructors
    public ObjectDetectionV12(string modelPath, string labelPath, Device_Providor_Types providor)
        : this(modelPath, labelPath, providor, YoloTask.None) { }

    public ObjectDetectionV12(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        : base(modelPath, labelPath, providor, task) { }
    #endregion

    #region Properties
    public override YoloVersion Version => YoloVersion.V12;
    #endregion

    #region Public Methods
    public static new IPredictor Create(string modelPath, string labelPath, Device_Providor_Types providor) =>
        Create(modelPath, labelPath, providor, YoloTask.None);

    public static new IPredictor Create(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None) =>
        new ObjectDetectionV12(modelPath, labelPath, providor, task);
    #endregion
}
