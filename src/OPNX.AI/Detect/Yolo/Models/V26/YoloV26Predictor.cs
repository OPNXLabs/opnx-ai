#nullable disable
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Models.V8;

namespace OPNX.AI.Detect.Yolo.Models.V26;

public sealed class YoloV26Predictor(
    string modelPath,
    string labelPath = null,
    Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
    : YoloV8Predictor(modelPath, labelPath, providor, task)
{
    #region Properties
    public override YoloVersion Version => YoloVersion.V26;
    #endregion

    #region Public Methods
    public static new IPredictor Create(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None) =>
        new YoloV26Predictor(modelPath, labelPath, providor, task);
    #endregion
}

