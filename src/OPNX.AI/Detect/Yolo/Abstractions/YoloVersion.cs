#nullable disable
namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public enum YoloVersion
    {
        None,
        V4,
        V5,
        V6,
        V7,
        V8,
        V9,
        V10,
        V11,
        V12,
        X,
        V26
    }

    public static class YoloVersionExtensions
    {
        #region Public Methods
        public static bool Supports(this YoloVersion version, YoloTask task) => task switch
        {
            YoloTask.None or YoloTask.Detection => version != YoloVersion.None,
            YoloTask.Segmentation => version is YoloVersion.V5 or YoloVersion.V8 or YoloVersion.V9
                or YoloVersion.V11 or YoloVersion.V12 or YoloVersion.V26,
            YoloTask.Classification => version is YoloVersion.V5 or YoloVersion.V8 or YoloVersion.V11 or YoloVersion.V12 or YoloVersion.V26,
            YoloTask.Pose when version == YoloVersion.V7 => true,
            YoloTask.Pose or YoloTask.OrientedBoundingBox => version is YoloVersion.V8 or YoloVersion.V11 or YoloVersion.V12 or YoloVersion.V26,
            _ => false
        };
        #endregion
    }
}
