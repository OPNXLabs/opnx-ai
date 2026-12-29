#nullable disable
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Models.V8;

namespace OPNX.AI.Detect.Yolo.Models.V11;

public sealed partial class YoloV11Predictor(
    string modelPath,
    string labelPath = null,
    Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
    : YoloV8Predictor(modelPath, labelPath, providor, task)
{
    #region Properties
    public override YoloVersion Version => YoloVersion.V11;
    #endregion

    #region Public Methods
    public static new IPredictor Create(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None) =>
        new YoloV11Predictor(modelPath, labelPath, providor, task);
    #endregion
}

