#nullable disable
using FFmpeg.AutoGen;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace OPNX.AI.Detect.Yolo.Extentions
{
    public static class Utils
    {
        #region Fields
        // Eight BGR pixels occupy 24 bytes. The two reads overlap by eight bytes.
        private static readonly Vector128<byte> _blueFirst = Vector128.Create((byte)0, 3, 6, 9, 12, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255);
        private static readonly Vector128<byte> _greenFirst = Vector128.Create((byte)1, 4, 7, 10, 13, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255);
        private static readonly Vector128<byte> _redFirst = Vector128.Create((byte)2, 5, 8, 11, 14, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255);
        private static readonly Vector128<byte> _blueLast = Vector128.Create((byte)255, 255, 255, 255, 255, 255, 10, 13, 255, 255, 255, 255, 255, 255, 255, 255);
        private static readonly Vector128<byte> _greenLast = Vector128.Create((byte)255, 255, 255, 255, 255, 8, 11, 14, 255, 255, 255, 255, 255, 255, 255, 255);
        private static readonly Vector128<byte> _redLast = Vector128.Create((byte)255, 255, 255, 255, 255, 9, 12, 15, 255, 255, 255, 255, 255, 255, 255, 255);

        public static long GetGpuFreeMemoryMB() => QueryMemory("free", 8000);

        public static long GetGpuTotalMemoryMB() => QueryMemory("total", 12000);

        #endregion

        #region Private / Protected Methods
        private static long QueryMemory(string metric, long fallback)
        {
            var settings = new System.Diagnostics.ProcessStartInfo("nvidia-smi",
                $"--query-gpu=memory.{metric} --format=csv,noheader,nounits")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                CreateNoWindow = true
            };
            try
            {
                using var process = System.Diagnostics.Process.Start(settings);
                string value = process.StandardOutput.ReadToEnd();
                process.WaitForExit();
                return long.TryParse(value, out long megabytes) ? megabytes : fallback;
            }
            catch (System.ComponentModel.Win32Exception)
            {
                return fallback;
            }
        }
        #endregion

        #region Public Methods
        public static float[] Xywh2xyxy(float[] source)
        {
            float dx = source[2] / 2;
            float dy = source[3] / 2;
            return [source[0] - dx, source[1] - dy, source[0] + dx, source[1] + dy];
        }

        public static Mat ResizeImage(Mat src, int target_width, int target_height)
        {
            Mat dst = new();

            Cv2.Resize(src, dst, new Size(target_width, target_height));

            return dst;
        }

        public static unsafe Tensor<float> ExtractPixels(Mat mat)
        {
            ArgumentNullException.ThrowIfNull(mat);
            if (mat.Empty() || (mat.Type() != MatType.CV_8UC3 && mat.Type() != MatType.CV_8UC4))
                throw new ArgumentException("Expected an 8-bit BGR or BGRA image.", nameof(mat));
            return ExtractPixelsInternal((byte*)mat.DataPointer, mat.Width, mat.Height,
                checked((int)mat.Step()), mat.Channels());
        }

        public static unsafe Tensor<float> ExtractPixels(AVFrame* avFrame)
        {
            if (avFrame == null) throw new ArgumentNullException(nameof(avFrame));
            if (avFrame->format != (int)AVPixelFormat.AV_PIX_FMT_BGR24)
                throw new ArgumentException("Expected AV_PIX_FMT_BGR24.", nameof(avFrame));
            return ExtractPixelsInternal(avFrame->data[0], avFrame->width, avFrame->height,
                avFrame->linesize[0], 3);
        }

        #endregion

        #region Private / Protected Methods
        private static unsafe Tensor<float> ExtractPixelsInternal(byte* data, int width, int height, int step, int channels)
        {
            if (data == null || width <= 0 || height <= 0 || Math.Abs((long)step) < (long)width * channels)
                throw new ArgumentException("Invalid pixel buffer or row stride.");
            if ((long)(height - 1) * Math.Abs((long)step) > int.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(step));

            var tensor = new DenseTensor<float>([1, 3, height, width]);
            Memory<float> tensorMemory = tensor.Buffer;

            // SIMD 지원 확인
            if (Vector.IsHardwareAccelerated && channels == 3)
            {
                ExtractPixelsSimd(data, tensorMemory, width, height, step);
            }
            else
            {
                ExtractPixelsScalar(data, tensorMemory, width, height, channels, step);
            }

            return tensor;
        }

        private static unsafe void ExtractPixelsSimd(byte* data, Memory<float> tensorMemory, int width, int height, int step)
        {
            int channelSize = height * width;

            var tensorBuffer = tensorMemory.Span;

            if (Avx2.IsSupported && width >= 8)
            {
                fixed (float* target = tensorBuffer)
                {
                    var factor = Vector256.Create(1f / 255f);
                    for (int y = 0; y < height; y++)
                    {
                        byte* pixels = data + y * step;
                        float* red = target + y * width;
                        float* green = red + channelSize;
                        float* blue = green + channelSize;
                        int x = 0;
                        for (; x <= width - 8; x += 8, pixels += 24)
                        {
                            var first = Sse2.LoadVector128(pixels);
                            var last = Sse2.LoadVector128(pixels + 8);
                            Avx.Store(red + x, Normalize(first, last, _redFirst, _redLast, factor));
                            Avx.Store(green + x, Normalize(first, last, _greenFirst, _greenLast, factor));
                            Avx.Store(blue + x, Normalize(first, last, _blueFirst, _blueLast, factor));
                        }

                        for (; x < width; x++, pixels += 3)
                        {
                            red[x] = pixels[2] / 255f;
                            green[x] = pixels[1] / 255f;
                            blue[x] = pixels[0] / 255f;
                        }
                    }
                }
                return;
            }

            for (int y = 0; y < height; y++)
            {
                byte* rowPtr = data + y * step;
                int baseIndexR = y * width;
                int baseIndexG = channelSize + baseIndexR;
                int baseIndexB = 2 * channelSize + baseIndexR;
                int x = 0;

                // 나머지 픽셀들을 스칼라 방식으로 처리
                for (; x < width; x++)
                {
                    int pixelIndex = x * 3;
                    byte r = rowPtr[pixelIndex + 2];
                    byte g = rowPtr[pixelIndex + 1];
                    byte b = rowPtr[pixelIndex + 0];

                    tensorBuffer[baseIndexR + x] = r / 255.0f;
                    tensorBuffer[baseIndexG + x] = g / 255.0f;
                    tensorBuffer[baseIndexB + x] = b / 255.0f;
                }
            }
        }

        internal static unsafe void FillYoloX(Mat image, float[] pixels, float[] mean, float[] deviation)
        {
            int width = image.Width, height = image.Height;
            int plane = width * height;
            int stride = (int)image.Step();
            byte* data = (byte*)image.DataPointer;
            var divisor = Vector256.Create(255f);
            var redMean = Vector256.Create(mean[0]);
            var greenMean = Vector256.Create(mean[1]);
            var blueMean = Vector256.Create(mean[2]);
            var redDeviation = Vector256.Create(deviation[0]);
            var greenDeviation = Vector256.Create(deviation[1]);
            var blueDeviation = Vector256.Create(deviation[2]);

            fixed (float* target = pixels)
            {
                for (int y = 0; y < height; y++)
                {
                    byte* source = data + y * stride;
                    float* red = target + y * width;
                    float* green = red + plane;
                    float* blue = green + plane;
                    int x = 0;
                    if (Avx2.IsSupported)
                    {
                        for (; x <= width - 8; x += 8, source += 24)
                        {
                            var first = Sse2.LoadVector128(source);
                            var last = Sse2.LoadVector128(source + 8);
                            Avx.Store(red + x, Standardize(first, last, _redFirst, _redLast, divisor, redMean, redDeviation));
                            Avx.Store(green + x, Standardize(first, last, _greenFirst, _greenLast, divisor, greenMean, greenDeviation));
                            Avx.Store(blue + x, Standardize(first, last, _blueFirst, _blueLast, divisor, blueMean, blueDeviation));
                        }
                    }
                    for (; x < width; x++, source += 3)
                    {
                        red[x] = (source[2] / 255f - mean[0]) / deviation[0];
                        green[x] = (source[1] / 255f - mean[1]) / deviation[1];
                        blue[x] = (source[0] / 255f - mean[2]) / deviation[2];
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> Standardize(Vector128<byte> first, Vector128<byte> last,
            Vector128<byte> firstMask, Vector128<byte> lastMask, Vector256<float> divisor,
            Vector256<float> mean, Vector256<float> deviation)
        {
            var channel = Sse2.Or(Ssse3.Shuffle(first, firstMask), Ssse3.Shuffle(last, lastMask));
            var values = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(channel));
            return Avx.Divide(Avx.Subtract(Avx.Divide(values, divisor), mean), deviation);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> Normalize(Vector128<byte> first, Vector128<byte> last,
            Vector128<byte> firstMask, Vector128<byte> lastMask, Vector256<float> factor)
        {
            var channel = Sse2.Or(Ssse3.Shuffle(first, firstMask), Ssse3.Shuffle(last, lastMask));
            return Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(channel)), factor);
        }

        private static unsafe void ExtractPixelsScalar(byte* data, Memory<float> tensorMemory,
            int width, int height, int channels, int step)
        {
            int planeSize = width * height;
            Parallel.ForEach(Partitioner.Create(0, height), rows =>
            {
                var buffer = tensorMemory.Span;
                for (int row = rows.Item1; row < rows.Item2; row++)
                {
                    int offset = row * width;
                    var red = buffer.Slice(offset, width);
                    var green = buffer.Slice(planeSize + offset, width);
                    var blue = buffer.Slice(2 * planeSize + offset, width);
                    byte* pixel = data + row * step;
                    for (int column = 0; column < width; column++, pixel += channels)
                    {
                        red[column] = pixel[2] / 255f;
                        green[column] = pixel[1] / 255f;
                        blue[column] = pixel[0] / 255f;
                    }
                }
            });
        }
        #endregion

        #region Public Methods
        public static List<NamedOnnxValue> Preprocess(string intputColumnName, Mat mat) =>
            Preprocess(intputColumnName, mat, false);

        #endregion

        #region Private / Protected Methods
        internal static unsafe List<NamedOnnxValue> Preprocess(string inputName, Mat mat, bool channelsLast)
        {
            if (!channelsLast)
                return [NamedOnnxValue.CreateFromTensor(inputName, ExtractPixels(mat))];

            var rgb = new DenseTensor<float>([1, mat.Height, mat.Width, 3]);
            FillInput(mat, rgb, channelsLast);
            return [NamedOnnxValue.CreateFromTensor(inputName, rgb)];
        }

        internal static unsafe void FillInput(Mat mat, DenseTensor<float> rgb, bool channelsLast)
        {
            ArgumentNullException.ThrowIfNull(mat);
            if (mat.Empty() || mat.Type() != MatType.CV_8UC3)
                throw new ArgumentException("Expected an 8-bit BGR image with a valid row stride.", nameof(mat));

            int step = checked((int)mat.Step());
            if (step < (long)mat.Width * 3 || (long)(mat.Height - 1) * step > int.MaxValue)
                throw new ArgumentException("Expected an 8-bit BGR image with a valid row stride.", nameof(mat));

            if (!channelsLast)
            {
                if (Vector.IsHardwareAccelerated)
                    ExtractPixelsSimd((byte*)mat.DataPointer, rgb.Buffer, mat.Width, mat.Height, step);
                else
                    ExtractPixelsScalar((byte*)mat.DataPointer, rgb.Buffer, mat.Width, mat.Height, 3, step);
                return;
            }
            var target = rgb.Buffer.Span;
            const float normalize = 1f / 255f;
            for (int y = 0; y < mat.Height; y++)
            {
                byte* row = (byte*)mat.Ptr(y);
                var destination = target.Slice(y * mat.Width * 3, mat.Width * 3);
                for (int i = 0; i < destination.Length; i += 3)
                {
                    destination[i] = row[i + 2] * normalize;
                    destination[i + 1] = row[i + 1] * normalize;
                    destination[i + 2] = row[i] * normalize;
                }
            }
        }
        #endregion

        #region Public Methods
        public unsafe static List<NamedOnnxValue> Preprocess(string intputColumnName, AVFrame* frame)
        {
            var inputTensor = ExtractPixels(frame);
            List<NamedOnnxValue> inputs = [NamedOnnxValue.CreateFromTensor(intputColumnName, inputTensor)];

            return inputs;
        }

        public static float Clamp(float value, float min, float max) => Math.Clamp(value, min, max);
        public static int Clamp(int value, int min, int max) => Math.Clamp(value, min, max);
        public static float Sigmoid(float value) => 1f / (1f + (float)Math.Exp(-value));

        public static Mat CreateLetterBox(Mat srcMat, Scalar color, Size size,
            out double scaleX, out double scaleY, out int padLeft, out int padTop,
            bool autoShape = false, bool scaleFill = false, bool scaleUp = true, int stride = 32)
        {
            return CreateLetterBox(srcMat, color, size, out scaleX, out scaleY, out padLeft, out padTop,
                null, autoShape, scaleFill, scaleUp, stride);
        }

        #endregion

        #region Private / Protected Methods
        internal static Mat CreateLetterBox(Mat srcMat, Scalar color, Size size,
            out double scaleX, out double scaleY, out int padLeft, out int padTop,
            Mat destination, bool autoShape = false, bool scaleFill = false, bool scaleUp = true, int stride = 32)
        {
            ArgumentNullException.ThrowIfNull(srcMat);
            if (srcMat.Empty()) throw new ArgumentException("Empty source image.", nameof(srcMat));
            if (size.Width <= 0 || size.Height <= 0) throw new ArgumentOutOfRangeException(nameof(size));
            if (autoShape && stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));

            float ratio = Math.Min((float)size.Width / srcMat.Width, (float)size.Height / srcMat.Height);
            if (!scaleUp) ratio = Math.Min(1f, ratio);
            var scaled = scaleFill && !autoShape ? size : new Size(
                Math.Clamp((int)(srcMat.Width * ratio), 1, size.Width),
                Math.Clamp((int)(srcMat.Height * ratio), 1, size.Height));
            scaleX = (double)scaled.Width / srcMat.Width;
            scaleY = (double)scaled.Height / srcMat.Height;
            int horizontal = size.Width - scaled.Width;
            int vertical = size.Height - scaled.Height;
            if (autoShape)
            {
                horizontal %= stride;
                vertical %= stride;
            }
            padLeft = horizontal / 2;
            padTop = vertical / 2;

            if (destination != null)
            {
                destination.Create(scaled.Height + vertical, scaled.Width + horizontal, srcMat.Type());
                if (horizontal != 0 || vertical != 0)
                    destination.SetTo(color);
                using var region = new Mat(destination, new Rect(padLeft, padTop, scaled.Width, scaled.Height));
                if (srcMat.Size() == scaled)
                    srcMat.CopyTo(region);
                else
                    Cv2.Resize(srcMat, region, scaled);
                return destination;
            }

            var result = new Mat();
            try
            {
                if (srcMat.Size() == scaled)
                    srcMat.CopyTo(result);
                else
                    Cv2.Resize(srcMat, result, scaled);
                if (horizontal != 0 || vertical != 0)
                    Cv2.CopyMakeBorder(result, result, padTop, vertical - padTop, padLeft,
                        horizontal - padLeft, BorderTypes.Constant, color);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }
        #endregion
    }
}
