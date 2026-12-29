#nullable disable
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Extentions;

namespace OPNX.AI.Detect.Yolo.Models.X;

public class YoloXPredictor : PredictorBase
{
    #region Fields
    private readonly List<GridAndStride> _gridStrides = [];
    private readonly int[] _strides = [8, 16, 32];
    private readonly float[] _meanVals = [0.485f, 0.456f, 0.406f];
    private readonly float[] _normVals = [0.229f, 0.224f, 0.225f];

    private List<NamedOnnxValue> _cachedInput;
    private float[] _pixels;
    #endregion

    #region Constructors
    public YoloXPredictor(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        : base(modelPath, labelPath, providor, task)
    {
        GenerateGridsAndStride();
    }
    #endregion

    #region Properties
    public override YoloVersion Version => YoloVersion.X;
    #endregion

    #region Static Functions
    public static IPredictor Create(string modelPath, string labelPath = null,
        Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None) =>
        new YoloXPredictor(modelPath, labelPath, providor, task);
    #endregion

    private struct GridAndStride
    {
        public int Grid0 { get; set; }
        public int Grid1 { get; set; }
        public int Stride { get; set; }
    }


    #region Private / Protected Methods
    private protected override List<NamedOnnxValue> PrepareInputs(Mat srcMat, bool classify)
    {
        (scaleX, scaleY) = (1, 1);
        (padLeft, padTop) = (0, 0);
        var image = srcMat;
        if (srcMat.Size() != Input_Size)
        {
            _letterboxBuffer ??= new Mat();
            image = Utils.CreateLetterBox(srcMat, Scalar.All(114), Input_Size,
                out scaleX, out scaleY, out padLeft, out padTop, _letterboxBuffer);
        }

        int width = image.Width, height = image.Height;
        int planeSize = width * height;
        if (_cachedInput == null)
        {
            _pixels = new float[planeSize * 3];
            var tensor = new DenseTensor<float>(_pixels, [1, 3, height, width]);
            _cachedInput = [NamedOnnxValue.CreateFromTensor(Input_ColumnName, tensor)];
        }

        Utils.FillYoloX(image, _pixels, _meanVals, _normVals);
        return _cachedInput;
    }
    #endregion

    #region Public Methods
    public override void Dispose()
    {
        _cachedInput = null;
        _pixels = null;
        base.Dispose();
    }
    #endregion

    #region Private / Protected Methods
    protected override IReadOnlyList<IPrediction> PredictDetection(Mat srcMat) =>
        ReadOutputs(srcMat, outputs =>
            Suppress(ParseOutput(ValidateDetectionOutput(outputs, 3), srcMat.Width, srcMat.Height)));

    private void GenerateGridsAndStride()
    {
        foreach (var stride in _strides)
        {
            int columns = Input_Size.Width / stride;
            int rows = Input_Size.Height / stride;
            for (int row = 0; row < rows; row++)
                for (int column = 0; column < columns; column++)
                    _gridStrides.Add(new GridAndStride { Grid0 = column, Grid1 = row, Stride = stride });
        }
    }

    private List<Prediction> ParseOutput(DenseTensor<float> output, int width, int height)
    {
        List<Prediction> result = [];
        var outputData = output.Buffer.Span;
        var labels = GetLabels(output.Dimensions[2] - 5);
        int numClasses = labels.Length;

        if (output.Dimensions[1] != _gridStrides.Count)
            throw new InvalidDataException("YOLOX candidate count does not match the input grid.");
        int featIndex = 0;
        foreach (var gridStride in _gridStrides)
        {
            System.Drawing.RectangleF? rect = null;
            float boxObjectness = outputData[featIndex + 4];
            for (int classIdx = 0; classIdx < numClasses; classIdx++)
            {
                float boxClsScore = outputData[featIndex + 5 + classIdx];
                float boxProb = boxObjectness * boxClsScore;
                if (boxProb >= Confidence && Accepts(labels[classIdx]))
                {
                    rect ??= DecodeBox(outputData, featIndex, gridStride);
                    result.Add(PredictionBuilder.Detection(labels[classIdx], boxProb, rect.Value));
                }
            }
            featIndex += (numClasses + 5);
        }
        return result;
    }

    private System.Drawing.RectangleF DecodeBox(ReadOnlySpan<float> output, int offset, GridAndStride grid)
    {
        float x = (output[offset] + grid.Grid0) * grid.Stride;
        float y = (output[offset + 1] + grid.Grid1) * grid.Stride;
        float halfW = MathF.Exp(output[offset + 2]) * grid.Stride / 2;
        float halfH = MathF.Exp(output[offset + 3]) * grid.Stride / 2;
        int left = (int)((x - halfW - padLeft) / scaleX);
        int top = (int)((y - halfH - padTop) / scaleY);
        int right = (int)((x + halfW - padLeft) / scaleX);
        int bottom = (int)((y + halfH - padTop) / scaleY);
        return new System.Drawing.RectangleF(left, top, right - left, bottom - top);
    }
    #endregion

}
