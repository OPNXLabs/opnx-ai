#nullable disable
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Extentions;
using OPNX.AI.Detect.Yolo.Metadatas;
using System.Drawing;
using System.Text.RegularExpressions;
using Size = OpenCvSharp.Size;

namespace OPNX.AI.Detect.Yolo.Models
{
    public enum Device_Providor_Types
    {
        None = 0,
        Cuda,
        TensorRT,
        OpenVINO
    }

    public abstract partial class PredictorBase : IPredictor, IYoloMetadata
    {

        #region Fields
        protected readonly InferenceSession _inferenceSession = null;

        protected double scaleX;
        protected double scaleY;
        protected int padLeft;
        protected int padTop;
        private KeypointShape _keypointShape;
        private protected Mat _letterboxBuffer;
        private bool _channelsLast;
        private DenseTensor<float> _inputTensor;
        private List<NamedOnnxValue> _inputValues;

        //protected Yolo_Label[] Labels { get; set; } = new Yolo_Label[] { };
        protected YoloLabel[] Labels { get; set; } = [];

        public float Confidence { get; protected set; } = 0.2f;
        public float MulConfidence { get; protected set; } = 0.25f;
        public float IoU { get; protected set; } = 0.45f;
        public float Overlap { get; protected set; } = 0.45f;

        public string[] DetectedObjectNames { get; protected set; } = null;

        public string Model_Author { get; protected set; }

        public string Model_Description { get; protected set; }

        public string Model_Version { get; protected set; }

        public YoloTask Model_Task { get; protected set; }
        public YoloTask DefaultTask { get; }

        private bool HasExplicitLabels { get; }

        public Size Model_ImageSize { get; protected set; }

        public IReadOnlyList<YoloClass> Model_Classes { get; protected set; }

        public string Input_ColumnName { get; protected set; }
        public Size Input_Size { get; protected set; }


        public string[] Output_Array { get; protected set; }
        public string Output_ColumnName { get; protected set; }
        public int Output_Dimensions { get; protected set; }
        public bool Output_UseDetect { get; protected set; }

        public virtual YoloVersion Version => YoloVersion.None;
        #endregion

        #region Constructors
        public PredictorBase(string modelPath, string labelPath, Device_Providor_Types providor)
            : this(modelPath, labelPath, providor, YoloTask.None) { }

        public PredictorBase(string modelPath, string labelPath = null, Device_Providor_Types providor = Device_Providor_Types.None, YoloTask task = YoloTask.None)
        {
            if (!File.Exists(modelPath))
            {
                throw new FileNotFoundException("YOLO ONNX model was not found.", modelPath);
            }

            try
            {
                switch (providor)
                {
                    case Device_Providor_Types.TensorRT:
                        {
                            string appDataPath = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                            string trtCachePath = Path.Combine(appDataPath, "TensorRT", "Cache");
                            if (!Directory.Exists(trtCachePath))
                                Directory.CreateDirectory(trtCachePath);

                            using var tensorrtProviderOptions = new OrtTensorRTProviderOptions();
                            var providerOptionsDict = new Dictionary<string, string>
                            {
                                // ["device_id"] = "0", // GPU 장치 ID 설정
                                ["trt_fp16_enable"] = "1",          // FP16 활성화 설정
                                ["trt_engine_cache_enable"] = "1",         // 엔진 캐시 활성화 설정
                                ["trt_engine_cache_path"] = trtCachePath, // 엔진 캐시 경로 설정
                                ["trt_min_subgraph_size"] = "3",
                            };

                            long freeMemoryMB = Utils.GetGpuFreeMemoryMB();
                            long maxWorkspaceMB = Math.Max(freeMemoryMB / 2, 512); // 최소 512MB
                            providerOptionsDict["trt_max_workspace_size"] = (maxWorkspaceMB * 1024 * 1024).ToString(); // Bytes                           

                            tensorrtProviderOptions.UpdateOptions(providerOptionsDict);
                            using var options = SessionOptions.MakeSessionOptionWithTensorrtProvider(tensorrtProviderOptions);
                            _inferenceSession = new InferenceSession(modelPath, options);

                            //_inferenceSession = new InferenceSession(modelPath, SessionOptions.MakeSessionOptionWithTensorrtProvider());
                        }
                        break;
                    case Device_Providor_Types.Cuda:
                        {
                            using var cudaProviderOptions = new OrtCUDAProviderOptions();
                            var providerOptionsDict = new Dictionary<string, string>()
                            {
                                ["do_copy_in_default_stream"] = "1", // GPU-CPU 메모리 복사를 기본 스트림에서 수행
                                ["enable_cuda_graph"] = "0", // CUDA 그래프 사용 (연산 캐싱으로 속도 증가)
                                ["tunable_op_enable"] = "0", // 연산 튜닝 활성화 (하드웨어에 맞게 최적화)
                                ["tunable_op_tuning_enable"] = "0" // 실행 시점에서 연산 최적화 적용
                            };

                            //providerOptionsDict["device_id"] = "0"; // GPU 0번 사용
                            //providerOptionsDict["gpu_mem_limit"] = "0"; // 제한 없음 (가능한 모든 GPU 메모리 사용)
                            //providerOptionsDict["arena_extend_strategy"] = "kSameAsRequested"; // 메모리 할당을 더 빠르게 확장
                            //providerOptionsDict["cudnn_conv_algo_search"] = "EXHAUSTIVE"; // 가장 빠른 cuDNN 컨볼루션 알고리즘 찾기
                            //providerOptionsDict["do_copy_in_default_stream"] = "1"; // GPU-CPU 메모리 복사를 기본 스트림에서 수행
                            //providerOptionsDict["cudnn_conv_use_max_workspace"] = "0"; // 최대한 큰 워크스페이스 사용 (최대 성능)
                            //providerOptionsDict["cudnn_conv1d_pad_to_nc1d"] = "1"; // 1D 컨볼루션의 패딩 최적화
                            //providerOptionsDict["enable_cuda_graph"] = "0"; // CUDA 그래프 사용 (연산 캐싱으로 속도 증가)
                            //providerOptionsDict["tunable_op_enable"] = "0"; // 연산 튜닝 활성화 (하드웨어에 맞게 최적화)
                            //providerOptionsDict["tunable_op_tuning_enable"] = "0"; // 실행 시점에서 연산 최적화 적용
                            //providerOptionsDict["enable_profiling"] = "0"; // 프로파일링 비활성화 (성능 최적화)
                            //providerOptionsDict["force_convolution_fwd_algo"] = "1"; // 가장 빠른 컨볼루션 알고리즘 강제 사용
                            cudaProviderOptions.UpdateOptions(providerOptionsDict);

                            using var options = SessionOptions.MakeSessionOptionWithCudaProvider(cudaProviderOptions);
                            _inferenceSession = new InferenceSession(modelPath, options);
                            //_inferenceSession = new InferenceSession(modelPath, SessionOptions.MakeSessionOptionWithCudaProvider());
                        }
                        break;
                    default:
                        _inferenceSession = new InferenceSession(modelPath);
                        break;
                        //case GPU_Providor_Types.OpenVINO:
                        //    {
                        //        _inferenceSession = new InferenceSession(
                        //            modelPath,
                        //            SessionOptions.MakeSessionOptionWithOpenVINOProvider(null));
                        //    }
                        //    break;
                }
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Failed to create an ONNX Runtime session for '{modelPath}'.", ex);
            }

            //if (_inferenceSession == null)
            //{
            //    _inferenceSession = new InferenceSession(modelPath);
            //}

            try
            {
                MetadataParse();
                DefaultTask = task != YoloTask.None ? task :
                    Model_Task != YoloTask.None ? Model_Task : YoloTask.Detection;
                EnsureSupported(DefaultTask);
                CreateLabels(labelPath);
                HasExplicitLabels = File.Exists(labelPath) || Model_Classes != null;
                if (HasExplicitLabels && Labels.Where((label, index) => label.Id != index).Any())
                    throw new InvalidDataException("Class IDs must be contiguous and start at zero.");
            }
            catch
            {
                _inferenceSession.Dispose();
                throw;
            }
        }
        #endregion

        #region Public Methods
        public virtual void Dispose()
        {
            _letterboxBuffer?.Dispose();
            _letterboxBuffer = null;
            _inferenceSession?.Dispose();
            _inputValues = null;
            _inputTensor = null;

            GC.SuppressFinalize(this);
        }

        protected virtual void CreateLabels(string labelPath)
        {
            if (File.Exists(labelPath))
            {
                string[] customlabels = File.ReadAllLines(labelPath);
                if (customlabels != null)
                    UseCustomLabels(customlabels);
            }
            else
            {
                if (Model_Classes != null)
                {
                    Labels =
                        [
                        .. Model_Classes.OrderBy(s => s.Id).Select(s => new YoloLabel { Id = s.Id, Name = s.Name })
                        ];
                }
                else
                {
                    UseCoCoLabels();
                }
            }
        }

        protected virtual void MetadataParse()
        {
            //Model Metadata
            ModelMetadataParse(_inferenceSession.ModelMetadata.CustomMetadataMap);

            //Input Metadata
            InputMetadataParse(_inferenceSession.InputMetadata);

            //Ouput Metadata
            OutputMetadataParse(_inferenceSession.OutputMetadata);
        }

        protected virtual void InputMetadataParse(IReadOnlyDictionary<string, NodeMetadata> metadata)
        {
            Input_ColumnName = metadata.Keys.First();
            var dimensions = metadata[Input_ColumnName].Dimensions;
            if (dimensions.Length != 4 || dimensions[0] > 1 ||
                (dimensions[1] != 3 && dimensions[3] != 3))
                throw new InvalidDataException($"Expected a single RGB image in NCHW or NHWC order. Actual shape: [{string.Join(", ", dimensions)}].");

            _channelsLast = dimensions[1] != 3;
            Input_Size = _channelsLast
                ? new Size(dimensions[2], dimensions[1])
                : new Size(dimensions[3], dimensions[2]);
        }

        protected virtual void OutputMetadataParse(IReadOnlyDictionary<string, NodeMetadata> metadata)
        {
            if (!TryReadPrimaryOutput(metadata, out var output)) return;

            Output_Dimensions = output.Dimensions.ElementAtOrDefault(1);
            if (metadata.ContainsKey("score"))
                Output_UseDetect = true;
        }

        private protected bool TryReadPrimaryOutput(IReadOnlyDictionary<string, NodeMetadata> metadata,
            out NodeMetadata output)
        {
            Output_Array = [.. _inferenceSession.OutputMetadata.Keys];
            Output_ColumnName = Output_Array.First();
            return metadata.TryGetValue(Output_ColumnName, out output);
        }

        protected virtual void ModelMetadataParse(IDictionary<string, string> metadata)
        {

            if (metadata.TryGetValue("author", out var author))
                Model_Author = author;

            if (metadata.TryGetValue("description", out var description))
                Model_Description = description;

            if (metadata.TryGetValue("version", out var version))
                Model_Version = version;

            if (metadata.TryGetValue("task", out var task))
            {
                switch (task.Trim().ToLowerInvariant())
                {
                    case "orientedboundingbox":
                    case "obb": Model_Task = YoloTask.OrientedBoundingBox; break;
                    case "pose": Model_Task = YoloTask.Pose; break;
                    case "detection":
                    case "detect": Model_Task = YoloTask.Detection; break;
                    case "segmentation":
                    case "segment": Model_Task = YoloTask.Segmentation; break;
                    case "classification":
                    case "classify": Model_Task = YoloTask.Classification; break;
                }
            }


            if (metadata.TryGetValue("imgsz", out var imgsz))
            {
                Model_ImageSize = ParseSize(imgsz);
            }

            if (metadata.TryGetValue("names", out var names))
            {
                Model_Classes = ParseClasses(names);
            }

            if (metadata.TryGetValue("kpt_shape", out var kpt_shape))
            {
                _keypointShape = ParseKeypointShape(kpt_shape);
            }
        }

        [GeneratedRegex(@"[^a-zA-Z0-9가-힣\s]")]
        private static partial Regex NonNumericRegex();
        private static Size ParseSize(string text)
        {
            var split = text.Split(',');

            var regex = NonNumericRegex();

            var x = int.Parse(regex.Replace(split[0], ""));
            var y = int.Parse(regex.Replace(split[1], ""));

            return new Size(x, y);
        }

        private static YoloClass[] ParseClasses(string text)
        {
            var input = text.Trim().Trim('{', '}');
            List<YoloClass> classes = [];
            int start = 0;
            char quote = '\0';
            for (int i = 0; i <= input.Length; i++)
            {
                char ch = i == input.Length ? ',' : input[i];
                if (quote != '\0')
                {
                    if (ch == '\\' && i + 1 < input.Length) i++;
                    else if (ch == quote) quote = '\0';
                    continue;
                }
                if (ch is '\'' or '"') quote = ch;
                if (ch != ',') continue;

                var entry = input[start..i].Trim();
                start = i + 1;
                if (entry.Length == 0) continue;
                var pair = entry.Split(':', 2);
                if (pair.Length != 2 || !int.TryParse(pair[0].Trim().Trim('\'', '"'), out int id))
                    throw new InvalidDataException("Expected a numeric class ID and name in ONNX names metadata.");
                string name = pair[1].Trim().Trim('\'', '"').Replace('_', ' ');
                classes.Add(new YoloClass(id, name));
            }
            if (quote != '\0') throw new InvalidDataException("Unterminated quote in ONNX names metadata.");
            return [.. classes];
        }

        private static KeypointShape ParseKeypointShape(string text)
        {
            var split = text.Trim().Trim('[', ']', '(', ')').Split(',');
            if (split.Length != 2 || !int.TryParse(split[0], out var count) ||
                !int.TryParse(split[1], out var channels) || count <= 0 || channels is not (2 or 3))
                throw new InvalidDataException("Invalid kpt_shape. Expected [count, 2] or [count, 3].");

            return new KeypointShape(count, channels);
        }



        //protected void GetInputDetails()
        //{            
        //    InputColumnName = _inferenceSession.InputMetadata.Keys.First();
        //    ModelInputHeight = _inferenceSession.InputMetadata[InputColumnName].Dimensions[2];
        //    ModelInputWidth = _inferenceSession.InputMetadata[InputColumnName].Dimensions[3];            

        //}

        //protected virtual void GetOutputDetails()
        //{
        //    OutputColumnName = _inferenceSession.OutputMetadata.Keys.First();
        //    modelOutputs = _inferenceSession.OutputMetadata.Keys.ToArray();
        //    ModelOutputDimensions = _inferenceSession.OutputMetadata[modelOutputs[0]].Dimensions[1];
        //    UseDetect = !(modelOutputs.Any(x => x == "score"));
        //}
        protected static bool TryGetRect(Prediction p, out RectangleF rect)
        {
            var geos = p.Geometries;
            for (int i = 0; i < geos.Length; i++)
            {
                if (geos[i] is RectGeometry rg)
                {
                    rect = rg.Rect;
                    return true;
                }
            }
            rect = default;
            return false;
        }


        private static double CalculateIoU(Prediction boxA, Prediction boxB)
        {
            if (!TryGetRect(boxA, out var rectA) || !TryGetRect(boxB, out var rectB))
                return 0d;

            if (!rectA.IntersectsWith(rectB)) return 0;

            if (boxA.Geometries.Length > 1 && boxA.Geometries[1] is OrientedBoxGeometry a &&
                boxB.Geometries.Length > 1 && boxB.Geometries[1] is OrientedBoxGeometry b)
                return RotatedIoU(a, b);

            var intersection = RectangleF.Intersect(rectA, rectB);
            float overlap = intersection.Width * intersection.Height;
            float union = rectA.Width * rectA.Height + rectB.Width * rectB.Height - overlap;
            return union > 0 ? overlap / union : 0;
        }
        #endregion

        private readonly struct NmsBox
        {
            private readonly RectangleF _bounds;
            private readonly float _area;
            private readonly OrientedBoxGeometry _rotated;

            public NmsBox(Prediction prediction)
            {
                TryGetRect(prediction, out _bounds);
                _area = _bounds.Width * _bounds.Height;
                _rotated = prediction.Geometries.Length > 1
                    ? prediction.Geometries[1] as OrientedBoxGeometry
                    : null;
            }

            public double IoU(in NmsBox other)
            {
                if (!_bounds.IntersectsWith(other._bounds)) return 0;
                if (_rotated != null && other._rotated != null)
                    return RotatedIoU(_rotated, other._rotated);

                var intersection = RectangleF.Intersect(_bounds, other._bounds);
                float overlap = intersection.Width * intersection.Height;
                float union = _area + other._area - overlap;
                return union > 0 ? overlap / union : 0;
            }
        }

        #region Private / Protected Methods
        protected List<Prediction> Suppress(List<Prediction> predictions)
        {
            return Suppress(predictions, IoU);
        }

        protected virtual List<Prediction> Suppress(List<Prediction> predictions, float iouThreshold)
        {
            if (predictions == null || predictions.Count == 0) return [];
            predictions.RemoveAll(item => item == null);
            predictions.Sort((a, b) => b.Score.CompareTo(a.Score));

            var groups = new Dictionary<string, List<Prediction>>();
            foreach (var item in predictions)
            {
                if (!groups.TryGetValue(item.Label.Name, out var group))
                    groups.Add(item.Label.Name, group = []);
                group.Add(item);
            }

            List<Prediction> selected = new(predictions.Count);
            foreach (var group in groups.Values)
            {
                group.Sort((a, b) => b.Score.CompareTo(a.Score));
                // Small groups rarely amortize the cost of renting a cache.
                if (group.Count < 16)
                {
                    int first = selected.Count;
                    foreach (var item in group)
                    {
                        int current = first;
                        while (current < selected.Count && CalculateIoU(selected[current], item) <= iouThreshold)
                            current++;
                        if (current == selected.Count) selected.Add(item);
                    }
                    continue;
                }

                var pool = System.Buffers.ArrayPool<NmsBox>.Shared;
                var retained = pool.Rent(group.Count);
                int count = 0;
                try
                {
                    foreach (var item in group)
                    {
                        var candidate = new NmsBox(item);
                        int current = 0;
                        while (current < count && retained[current].IoU(in candidate) <= iouThreshold)
                            current++;
                        if (current != count) continue;

                        retained[count++] = candidate;
                        selected.Add(item);
                    }
                }
                finally
                {
                    Array.Clear(retained, 0, count);
                    pool.Return(retained);
                }
            }
            return selected;
        }

        protected void UseCustomLabels(string[] labels)
        {
            Labels =
                [
                ..labels.Select((name, id)=>new YoloLabel{Id = id, Name = name })
                ];

            //Labels = labels.Select((s, i) => new { i, s }).ToList()
            //    .Select(x => new YoloLabel()
            //    {
            //        Id = x.i,
            //        Name = x.s
            //    }).ToArray();
        }

        protected void UseCoCoLabels()
        {
            string[] s = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"];
            UseCustomLabels(s);
        }

        protected unsafe virtual DenseTensor<float>[] Inference(Mat srcMat) =>
            RunInference(srcMat, false, outputs => outputs.Select(t => t == null ? null :
                new DenseTensor<float>(t.Buffer.ToArray(), t.Dimensions)).ToArray());

        // Keep the legacy virtual hook for external predictors that supply their own tensors.
        private protected IReadOnlyList<IPrediction> ReadOutputs(Mat srcMat,
            Func<DenseTensor<float>[], IReadOnlyList<IPrediction>> parse) =>
            GetType().Assembly != typeof(PredictorBase).Assembly
                ? parse(Inference(srcMat))
                : RunInference(srcMat, false, parse);

        private T RunInference<T>(Mat srcMat, bool classify, Func<DenseTensor<float>[], T> parse)
        {
            return RunOutputs(PrepareInputs(srcMat, classify), parse);
        }

        private protected virtual List<NamedOnnxValue> PrepareInputs(Mat srcMat, bool classify)
        {
            Mat resizedMat = null;
            List<NamedOnnxValue> inputs = null;

            (scaleX, scaleY) = (1, 1);
            (padLeft, padTop) = (0, 0);

            try
            {
                if (Input_Size.Width <= 0 || Input_Size.Height <= 0)
                    throw new InvalidDataException("YOLO requires a fixed input image size.");
                if (classify)
                {
                    double scale = Math.Max((double)Input_Size.Width / srcMat.Width,
                        (double)Input_Size.Height / srcMat.Height);
                    using var resized = new Mat();
                    Cv2.Resize(srcMat, resized, new Size(
                        Math.Max(Input_Size.Width, (int)Math.Round(srcMat.Width * scale)),
                        Math.Max(Input_Size.Height, (int)Math.Round(srcMat.Height * scale))));
                    resizedMat = new Mat(resized, new OpenCvSharp.Rect(
                        (resized.Width - Input_Size.Width) / 2, (resized.Height - Input_Size.Height) / 2,
                        Input_Size.Width, Input_Size.Height));
                }
                else if ((Input_Size.Width > 0 && Input_Size.Height > 0) &&
                   (srcMat.Width != Input_Size.Width || srcMat.Height != Input_Size.Height))
                {
                    _letterboxBuffer ??= new Mat();
                    resizedMat = Utils.CreateLetterBox(srcMat, Scalar.All(114), Input_Size,
                        out scaleX, out scaleY, out padLeft, out padTop, _letterboxBuffer);
                }
                else
                {
                    resizedMat = srcMat.Clone();
                }

                if (_inputTensor == null)
                {
                    _inputTensor = new DenseTensor<float>(_channelsLast
                        ? [1, Input_Size.Height, Input_Size.Width, 3]
                        : [1, 3, Input_Size.Height, Input_Size.Width]);
                    _inputValues = [NamedOnnxValue.CreateFromTensor(Input_ColumnName, _inputTensor)];
                }
                Utils.FillInput(resizedMat, _inputTensor, _channelsLast);
                inputs = _inputValues;
                if (classify && Version == YoloVersion.V5)
                {
                    var tensor = inputs[0].AsTensor<float>();
                    float[] mean = [0.485f, 0.456f, 0.406f];
                    float[] deviation = [0.229f, 0.224f, 0.225f];
                    for (int channel = 0; channel < 3; channel++)
                        for (int y = 0; y < resizedMat.Height; y++)
                            for (int x = 0; x < resizedMat.Width; x++)
                                tensor[0, channel, y, x] = (tensor[0, channel, y, x] - mean[channel]) / deviation[channel];
                }
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException("Failed to preprocess the YOLO input frame.", ex);
            }
            finally
            {
                if (!ReferenceEquals(resizedMat, _letterboxBuffer))
                    resizedMat?.Dispose();
            }

            return inputs;
        }

        private T RunOutputs<T>(List<NamedOnnxValue> inputs, Func<DenseTensor<float>[], T> parse)
        {
            IDisposableReadOnlyCollection<DisposableNamedOnnxValue> result;
            try
            {
                result = _inferenceSession.Run(inputs, Output_Array);
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException("YOLO inference failed.", ex);
            }
            using (result)
            {
                var outputs = new DenseTensor<float>[Output_Array.Length];
                int index = 0;
                foreach (var item in result)
                    outputs[index++] = item.Value as DenseTensor<float>;
                return parse(outputs);
            }
        }
        #endregion

        #region Public Methods
        //protected unsafe virtual DenseTensor<float>[] Inference(Mat srcMat)
        //{
        //    Mat resizedMat = null;
        //    List<NamedOnnxValue> inputs = null;
        //    IDisposableReadOnlyCollection<DisposableNamedOnnxValue> result = null;

        //    (scaleX, scaleY) = (1, 1);
        //    (padLeft, padTop) = (0, 0);

        //    try
        //    {
        //        if((Input_Size.Width >0 && Input_Size.Height > 0) && 
        //            (srcMat.Width != Input_Size.Width || srcMat.Height != Input_Size.Height))
        //        {                    
        //            resizedMat = Utils.CreateLetterBox(srcMat, new Scalar(114, 114, 114), Input_Size, out scaleX, out scaleY, out padLeft, out padTop);                    
        //        }
        //        else
        //        {
        //            resizedMat = srcMat.Clone();
        //        }                

        //        inputs = Utils.Preprocess(Input_ColumnName, resizedMat);
        //    }
        //    catch (Exception ex)
        //    {
        //        Debug.WriteLine(ex);
        //    }
        //    finally
        //    {
        //        resizedMat?.Dispose();                
        //    }

        //    try
        //    {
        //        result = _inferenceSession.Run(inputs); // run inference                            
        //        var resultDict = new Dictionary<string, DenseTensor<float>>(result.Count);
        //        foreach (var item in result)
        //        {
        //            if (item.Value is DenseTensor<float> tensor)
        //            {
        //                resultDict[item.Name] = tensor;
        //            }
        //            item.Dispose();
        //        }

        //        var output = new List<DenseTensor<float>>(Output_Array.Length);
        //        foreach (var item in Output_Array)
        //        {
        //            if (resultDict.TryGetValue(item, out var tensor))
        //            {
        //                output.Add(tensor);
        //            }
        //            else
        //            {
        //                output.Add(null);
        //            }
        //        }

        //        return [.. output];
        //    }
        //    catch (Exception ex)
        //    {
        //        LogManager.Error(ex);
        //    }
        //    finally
        //    {
        //        result?.Dispose();
        //    }

        //    return new DenseTensor<float>[0];
        //}

        public virtual IReadOnlyList<IPrediction> Predict(Mat srcMat, float confidence = 0.20f,
            string[] detectedObjectNames = null) => Predict(srcMat, YoloTask.None, confidence, detectedObjectNames);

        public IReadOnlyList<IPrediction> Predict(Mat srcMat, YoloTask task, float confidence = 0.20f,
            string[] detectedObjectNames = null)
        {
            if (task == YoloTask.None) task = DefaultTask;
            EnsureSupported(task);
            ArgumentNullException.ThrowIfNull(srcMat);
            if (srcMat.Empty() || srcMat.Type() != MatType.CV_8UC3)
                throw new ArgumentException("Expected a non-empty BGR image.", nameof(srcMat));
            if (!float.IsFinite(confidence) || confidence < 0 || confidence > 1)
                throw new ArgumentOutOfRangeException(nameof(confidence));

            Confidence = confidence;
            DetectedObjectNames = detectedObjectNames;
            if (task == YoloTask.Classification)
                return RunInference(srcMat, true, ParseClassification);
            if (task == YoloTask.Detection)
                return PredictDetection(srcMat);
            return ReadOutputs(srcMat, outputs => ParseCandidates(outputs, srcMat.Width, srcMat.Height, task));
        }

        protected virtual IReadOnlyList<IPrediction> PredictDetection(Mat srcMat) =>
            ReadOutputs(srcMat, outputs => ParseCandidates(outputs, srcMat.Width, srcMat.Height, YoloTask.Detection));

        private void EnsureSupported(YoloTask task)
        {
            if (!Version.Supports(task)) throw new NotSupportedException($"{Version} does not support {task}.");
        }

        protected bool Accepts(YoloLabel label) =>
            DetectedObjectNames == null || DetectedObjectNames.Contains(label.Name);
        #endregion
    }
}
