#nullable disable
using Microsoft.ML.OnnxRuntime.Tensors;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models.V8
{
    public class YoloV8Predictor(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        : PredictorBase(modelPath, labelPath, providor, task)
    {
        #region Private / Protected Methods
        protected List<Prediction> ParseOutput(DenseTensor<float> output, int width, int height) =>
            [.. ParseCandidates([output], width, height, YoloTask.Detection, suppress: false).Cast<Prediction>()];
        #endregion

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
            return new YoloV8Predictor(modelPath, labelPath, providor, task);
        }
        #endregion

        #region Properties
        public override YoloVersion Version => YoloVersion.V8;
        #endregion
    }
}
