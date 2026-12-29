#nullable disable
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models.V7
{
    public class YoloV7Predictor : PredictorBase
    {
        #region Static Functions
        /// <summary>
        /// Create a YOLO predictor.
        /// </summary>
        /// <param name="modelPath">Path to the ONNX format model to load.</param>
        /// <param name="labelPath">Labels associated with model. If not provided, standard COCO labels are used.</param>
        /// <param name="providor">Use GPU/CUDA.  NOTE: Requires CUDA drivers AND CUDNN be installed.</param>
        /// <param name="task">Task override. None uses the ONNX metadata.</param>
        /// <returns>IPredictor</returns>
        public static IPredictor Create(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        {
            return new YoloV7Predictor(modelPath, labelPath, providor, task);
        }
        #endregion

        #region Constructors
        public YoloV7Predictor(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
            : base(modelPath, labelPath, providor, task)
        {
        }
        #endregion

        #region Fields
        public override YoloVersion Version => YoloVersion.V7;
        #endregion

        #region Private / Protected Methods
        protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat) =>
            ReadOutputs(srcMat, outputs => ParseFinalBoxes(ValidateDetectionOutput(outputs, 2, 7)));
        #endregion
    }
}
