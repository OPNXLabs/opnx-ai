#nullable disable
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Models.V4
{
    public class YoloV4Predictor : PredictorBase
    {
        #region Fields
        private static readonly (int Width, int Height)[][] _anchors =
        [
            [(12, 16), (19, 36), (40, 28)],
            [(36, 75), (76, 55), (72, 146)],
            [(142, 110), (192, 243), (459, 401)]
        ];
        #endregion

        #region Static Functions
        /// <summary>
        /// Create a YoloV4 - OnnxRuntime Predictor.
        /// </summary>
        /// <param name="modelPath">Path to the ONNX format model to load.</param>
        /// <param name="labelPath">Labels associated with model. If not provided, standard COCO labels are used.</param>
        /// <param name="providor">Use GPU/CUDA.  NOTE: Requires CUDA drivers AND CUDNN be installed.</param>
        /// <param name="task">Task override. None uses the ONNX metadata.</param>
        /// <returns>IPredictor</returns>
        public static IPredictor Create(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        {
            return new YoloV4Predictor(modelPath, labelPath, providor, task);
        }
        #endregion

        #region Constructors
        internal YoloV4Predictor(string modelPath, string labelPath = null,
            Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
            : base(modelPath, labelPath, providor, task) { }
        #endregion

        #region Properties
        public override YoloVersion Version => YoloVersion.V4;

        protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat)
            => ReadOutputs(srcMat, outputs =>
            {
                var predictions = outputs.Length == 3
                    ? DecodeHeads(outputs, srcMat.Width, srcMat.Height)
                    : DecodeBoxes(outputs, srcMat.Width, srcMat.Height);
                return Suppress(predictions);
            });

        #endregion

        #region Private / Protected Methods
        private List<Prediction> DecodeBoxes(DenseTensor<float>[] outputs, int width, int height)
        {
            if (outputs.Length != 2 || outputs.Any(t => t == null))
                throw new InvalidDataException("Expected YOLOv4 scores and boxes.");

            bool batched = outputs[0].Rank == 4;
            var boxes = batched ? outputs[0] : outputs[1];
            var scores = batched ? outputs[1] : outputs[0];
            if (batched)
            {
                if (boxes.Dimensions[0] != 1 || boxes.Dimensions[2] != 1 || scores.Rank != 3 ||
                    scores.Dimensions[0] != 1 || boxes.Dimensions[1] != scores.Dimensions[1])
                    throw new InvalidDataException("Expected batched YOLOv4 corners and scores.");
            }
            else if (boxes.Rank != 2 || scores.Rank != 2 || boxes.Dimensions[0] != scores.Dimensions[0])
                throw new InvalidDataException("Expected YOLOv4 scores and center-format boxes.");

            if (boxes.Dimensions[^1] != 4)
                throw new InvalidDataException("Expected four YOLOv4 box coordinates.");

            var labels = GetLabels(scores.Dimensions[^1]);
            List<Prediction> result = [];
            var coordinates = boxes.Buffer.Span;
            var values = scores.Buffer.Span;
            for (int i = 0; i < coordinates.Length / 4; i++)
            {
                var box = coordinates.Slice(i * 4, 4);
                float x = box[0] * Input_Size.Width, y = box[1] * Input_Size.Height;
                float w = box[2] * Input_Size.Width, h = box[3] * Input_Size.Height;
                if (batched)
                {
                    // The static export uses normalized left, top, right, bottom.
                    w -= x;
                    h -= y;
                    x += w / 2;
                    y += h / 2;
                }
                AddCandidate(result, labels, values.Slice(i * labels.Length, labels.Length),
                    1, x, y, w, h, width, height);
            }
            return result;
        }

        private List<Prediction> DecodeHeads(DenseTensor<float>[] outputs, int width, int height)
        {
            if (outputs.Any(t => t?.Rank != 5 || t.Dimensions[0] != 1 || t.Dimensions[3] != 3))
                throw new InvalidDataException("Expected three YOLOv4 grids in [1, height, width, 3, features] order.");

            List<Prediction> result = [];
            var labels = GetLabels(outputs[0].Dimensions[4] - 5);
            float[] xyScale = [1.2f, 1.1f, 1.05f];
            for (int level = 0; level < 3; level++)
            {
                var grid = outputs[level];
                int rows = grid.Dimensions[1], columns = grid.Dimensions[2];
                int features = grid.Dimensions[4];
                int stride = 8 << level;
                if (features != labels.Length + 5 || rows * stride != Input_Size.Height ||
                    columns * stride != Input_Size.Width)
                    throw new InvalidDataException("Unexpected YOLOv4 grid dimensions.");

                var values = grid.Buffer.Span;
                float scale = xyScale[level];
                for (int i = 0; i < rows * columns * 3; i++)
                {
                    var item = values.Slice(i * features, features);
                    if (item[4] <= Confidence) continue;
                    var anchor = _anchors[level][i % 3];
                    float x = (i / 3 % columns + item[0] * scale - (scale - 1) / 2) * stride;
                    float y = (i / 3 / columns + item[1] * scale - (scale - 1) / 2) * stride;
                    AddCandidate(result, labels, item[5..], item[4], x, y,
                        MathF.Exp(item[2]) * anchor.Width, MathF.Exp(item[3]) * anchor.Height, width, height);
                }
            }
            return result;
        }

        private void AddCandidate(List<Prediction> result, YoloLabel[] labels, ReadOnlySpan<float> scores,
            float objectness, float x, float y, float w, float h, int width, int height)
        {
            int best = -1;
            float confidence = Confidence;
            for (int i = 0; i < scores.Length; i++)
            {
                float score = scores[i] * objectness;
                if (score > confidence)
                {
                    confidence = score;
                    best = i;
                }
            }
            if (best < 0 || !Accepts(labels[best]) || !float.IsFinite(x + y + w + h)) return;
            var rect = DetectionBounds(x, y, w, h, width, height);
            if (rect.Width > 0 && rect.Height > 0)
                result.Add(PredictionBuilder.Detection(labels[best], confidence, rect));
        }
        #endregion
    }
}
