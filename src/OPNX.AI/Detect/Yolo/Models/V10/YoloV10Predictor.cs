#nullable disable
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Models.V10
{
    public class YoloV10Predictor : PredictorBase
    {
        #region Properties
        public override YoloVersion Version => YoloVersion.V10;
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
            return new YoloV10Predictor(modelPath, labelPath, providor, task);
        }
        #endregion

        #region Constructors
        internal YoloV10Predictor(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
            : base(modelPath, labelPath, providor, task) { }
        #endregion

        #region Private / Protected Methods
        protected override void OutputMetadataParse(IReadOnlyDictionary<string, NodeMetadata> metadata)
        {
            base.OutputMetadataParse(metadata);
        }

        private List<Prediction> ParseDetect(DenseTensor<float> output, int width, int height)
        {
            List<Prediction> result = [];

            var (xGain, yGain) = (scaleX, scaleY);
            var (xPad, yPad) = (padLeft, padTop);

            var buffer = output.Buffer.Span;
            int stride = output.Strides[1];
            int numDetections = output.Dimensions[1];

            for (int i = 0; i < numDetections; i++)
            {
                var span = buffer[(i * stride)..];
                var score = span[4];

                if (score < Confidence)
                    continue;

                float xMin = (span[0] - xPad) / (float)xGain;
                float yMin = (span[1] - yPad) / (float)yGain;
                float widthBox = (span[2] - span[0]) / (float)xGain;
                float heightBox = (span[3] - span[1]) / (float)yGain;

                int index = (int)span[5];
                if (index < 0 || index >= Labels.Length || !Accepts(Labels[index])) continue;
                YoloLabel label = Labels[index];

                var rect = new RectangleF(xMin, yMin, widthBox, heightBox);

                result.Add(PredictionBuilder.Detection(label, score, rect));
            }

            return result;
        }
        #endregion

        #region Public Methods
        protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat)
            => ReadOutputs(srcMat, outputs =>
            {
                return ParseDetect(ValidateDetectionOutput(outputs, 3, 6), srcMat.Width, srcMat.Height);
            });
        #endregion
    }
}
