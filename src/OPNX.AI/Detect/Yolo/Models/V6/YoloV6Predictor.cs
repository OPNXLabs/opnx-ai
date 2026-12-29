#nullable disable
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Models.V6
{
    public class YoloV6Predictor : PredictorBase
    {
        #region Static Functions
        /// <summary>
        /// Create a YoloV6 Predictor.
        /// </summary>
        /// <param name="modelPath">Path to the ONNX format model to load.</param>
        /// <param name="labelPath">Labels associated with model. If not provided, standard COCO labels are used.</param>
        /// <param name="providor">Use GPU/CUDA.  NOTE: Requires CUDA drivers AND CUDNN be installed.</param>
        /// <param name="task">Task override. None uses the ONNX metadata.</param>
        /// <returns>IPredictor</returns>
        public static IPredictor Create(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        {
            return new YoloV6Predictor(modelPath, labelPath, providor, task);
        }
        #endregion

        #region Constructors
        internal YoloV6Predictor(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
            : base(modelPath, labelPath, providor, task) { }
        #endregion

        #region Properties
        public override YoloVersion Version => YoloVersion.V6;
        public float NonMaximumSuppression { get; set; } = 0.5f;
        public int Output_Classes { get; set; }
        #endregion

        #region Private / Protected Methods
        protected override void OutputMetadataParse(IReadOnlyDictionary<string, NodeMetadata> metadata)
        {
            if (!TryReadPrimaryOutput(metadata, out var output)) return;

            var dimensions = output.Dimensions;
            Output_Classes = dimensions[2] - 5;
            Output_Dimensions = dimensions[1];
            Output_UseDetect = true;
        }

        protected List<Prediction> ParseOutput(DenseTensor<float> output, Mat srcMat)
        {
            var labels = GetLabels(output.Dimensions[2] - 5);
            int features = labels.Length + 5;
            var data = output.Buffer.Span;
            List<Prediction> results = [];
            for (int offset = 0; offset < data.Length; offset += features)
            {
                var row = data.Slice(offset, features);
                if (row[4] < Confidence) continue;
                int best = 0;
                for (int c = 1; c < labels.Length; c++)
                    if (row[c + 5] > row[best + 5]) best = c;
                float score = row[4] * row[best + 5];
                if (score < Confidence || !Accepts(labels[best])) continue;
                var rect = RectangleF.FromLTRB(
                    (row[0] - row[2] / 2 - padLeft) / (float)scaleX, (row[1] - row[3] / 2 - padTop) / (float)scaleY,
                    (row[0] + row[2] / 2 - padLeft) / (float)scaleX, (row[1] + row[3] / 2 - padTop) / (float)scaleY);
                results.Add(PredictionBuilder.Detection(labels[best], score, rect));
            }
            return results;
        }
        #endregion

        #region Public Methods
        protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat)
            => ReadOutputs(srcMat, outputs =>
            {
                return Suppress(ParseOutput(ValidateDetectionOutput(outputs, 3), srcMat));
            });

        public override void Dispose()
        {
            base.Dispose();
            GC.SuppressFinalize(this);
        }
        #endregion
    }
}
