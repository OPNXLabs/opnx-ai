#nullable disable
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Extentions;
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Models.V5
{
    public class YoloV5Predictor : PredictorBase
    {
        #region Static Functions
        /// <summary>
        /// Create a YoloV5 Predictor.
        /// </summary>
        /// <param name="modelPath">Path to the ONNX format model to load.</param>
        /// <param name="labelPath">Labels associated with model. If not provided, standard COCO labels are used.</param>
        /// <param name="providor">Use GPU/CUDA.  NOTE: Requires CUDA drivers AND CUDNN be installed.</param>
        /// <param name="task">Task override. None uses the ONNX metadata.</param>
        /// <returns>IPredictor</returns>
        public static IPredictor Create(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        {
            return new YoloV5Predictor(modelPath, labelPath, providor, task);
        }
        #endregion

        #region Constructors
        public YoloV5Predictor(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
            : base(modelPath, labelPath, providor, task) { }
        #endregion

        #region Properties
        public override YoloVersion Version => YoloVersion.V5;

        public int[] Strides { get; set; } = [8, 16, 32];

        public int[][][] Anchors { get; set; } =
        [
            [[10, 13], [16, 30], [33, 23]],
            [[30, 61], [62, 45], [59, 119]],
            [[116, 90], [156, 198], [373, 326]]
        ];

        public int[] Shapes { get; set; } = [80, 40, 20];
        #endregion

        #region Private / Protected Methods
        protected override void OutputMetadataParse(IReadOnlyDictionary<string, NodeMetadata> metadata)
        {
            Output_Array = [.. _inferenceSession.OutputMetadata.Keys];

            Output_ColumnName = Output_Array.First();

            if (metadata.ContainsKey(Output_ColumnName))
            {
                Output_Dimensions = metadata[Output_ColumnName].Dimensions.LastOrDefault();
                Output_UseDetect = true;
            }
        }

        private List<Prediction> ParseDetect(DenseTensor<float> output, Mat srcMat)
        {
            int stride = output.Dimensions[2];
            var labels = GetLabels(stride - 5);
            var rows = output.Buffer.Span;
            List<Prediction> predictions = [];
            for (int offset = 0; offset < rows.Length; offset += stride)
            {
                var row = rows.Slice(offset, stride);
                if (row[4] <= Confidence) continue;

                var bounds = RectangleF.FromLTRB(
                    Math.Clamp((row[0] - row[2] / 2 - padLeft) / (float)scaleX, 0, srcMat.Width),
                    Math.Clamp((row[1] - row[3] / 2 - padTop) / (float)scaleY, 0, srcMat.Height),
                    Math.Clamp((row[0] + row[2] / 2 - padLeft) / (float)scaleX, 0, srcMat.Width - 1),
                    Math.Clamp((row[1] + row[3] / 2 - padTop) / (float)scaleY, 0, srcMat.Height - 1));
                for (int c = 0; c < labels.Length; c++)
                {
                    float score = row[4] * row[5 + c];
                    if (score > MulConfidence && Accepts(labels[c]))
                        predictions.Add(PredictionBuilder.Detection(labels[c], score, bounds));
                }
            }
            return predictions;
        }

        protected List<Prediction> ParseOutput(DenseTensor<float>[] output, Mat srcMat)
        {
            if (Output_UseDetect) return ParseDetect(output[0], srcMat);
            List<Prediction> predictions = [];
            for (int level = 0; level < output.Length; level++)
            {
                var values = output[level].Buffer.Span;
                int side = Shapes[level];
                int cells = side * side;
                int stride = Output_Dimensions;
                for (int i = 0; i < cells * Anchors[level].Length; i++)
                {
                    var row = values.Slice(i * stride, stride);
                    float confidence = Utils.Sigmoid(row[4]);
                    if (confidence <= Confidence) continue;
                    int best = 0;
                    for (int c = 1; c < stride - 5; c++)
                        if (row[5 + c] > row[5 + best]) best = c;
                    float score = confidence * Utils.Sigmoid(row[5 + best]);
                    if (score <= MulConfidence || !Accepts(Labels[best])) continue;
                    var anchor = Anchors[level][i / cells];
                    float cx = (i % side + Utils.Sigmoid(row[0]) * 2 - 0.5f) * Strides[level];
                    float cy = (i % cells / side + Utils.Sigmoid(row[1]) * 2 - 0.5f) * Strides[level];
                    float dx = 2 * MathF.Pow(Utils.Sigmoid(row[2]), 2) * anchor[0];
                    float dy = 2 * MathF.Pow(Utils.Sigmoid(row[3]), 2) * anchor[1];
                    var bounds = RectangleF.FromLTRB(
                        Math.Clamp(SourceX(cx - dx), 0, srcMat.Width),
                        Math.Clamp(SourceY(cy - dy), 0, srcMat.Height),
                        Math.Clamp(SourceX(cx + dx), 0, srcMat.Width - 1),
                        Math.Clamp(SourceY(cy + dy), 0, srcMat.Height - 1));
                    predictions.Add(PredictionBuilder.Detection(Labels[best], score, bounds));
                }
            }
            return predictions;
        }

        #endregion

        #region Public Methods
        protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat)
            => ReadOutputs(srcMat, outputs =>
            {
                var output = outputs.FirstOrDefault(t => t?.Rank == 3);
                if (output == null || output.Dimensions[0] != 1 ||
                    outputs.Any(t => t != output && t?.Rank != 5))
                    throw new InvalidDataException("Expected decoded YOLOv5 detections and optional raw heads.");
                return Suppress(ParseDetect(output, srcMat));
            });
        #endregion
    }
}
