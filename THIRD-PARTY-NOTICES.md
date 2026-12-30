# Third-Party Notices

The OPNX license covers only eligible OPNX-owned material. Third-party software and source-derived portions retain their own terms.

## Direct and transitive NuGet dependencies

| Component | Version | License and notices |
| --- | --- | --- |
| [FFmpeg.AutoGen](https://www.nuget.org/packages/FFmpeg.AutoGen/8.0.0) | 8.0.0 | [MIT](third_party_licenses/FFmpeg.AutoGen-MIT.txt) |
| [OpenCvSharp4](https://www.nuget.org/packages/OpenCvSharp4/4.11.0.20250507) | 4.11.0.20250507 | [Apache-2.0](third_party_licenses/Apache-2.0.txt) |
| Microsoft.ML.OnnxRuntime.Gpu | 1.18.1 | [MIT](third_party_licenses/ONNXRuntime-Gpu-MIT.txt) · [Notices](third_party_licenses/ONNXRuntime-Gpu-THIRD-PARTY-NOTICES.txt) |
| Microsoft.ML.OnnxRuntime.Gpu.Linux | 1.18.1 | [MIT](third_party_licenses/ONNXRuntime-Gpu.Linux-MIT.txt) · [Notices](third_party_licenses/ONNXRuntime-Gpu.Linux-THIRD-PARTY-NOTICES.txt) |
| Microsoft.ML.OnnxRuntime.Gpu.Windows | 1.18.1 | [MIT](third_party_licenses/ONNXRuntime-Gpu.Windows-MIT.txt) · [Notices](third_party_licenses/ONNXRuntime-Gpu.Windows-THIRD-PARTY-NOTICES.txt) |
| Microsoft.ML.OnnxRuntime.Managed | 1.18.1 | [MIT](third_party_licenses/ONNXRuntime-Managed-MIT.txt) · [Notices](third_party_licenses/ONNXRuntime-Managed-THIRD-PARTY-NOTICES.txt) |

## Native runtimes and sample

FFmpeg.AutoGen provides bindings. Native FFmpeg terms depend on the build and enabled components. Review [FFmpeg licensing](https://ffmpeg.org/legal.html) separately. GPU execution may require [CUDA](https://docs.nvidia.com/cuda/eula/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) and TensorRT under separate vendor terms. Check the exact installed versions before redistribution.

The separate YOLO sample resolves FFmpeg.AutoGen 9.0.1.1 and OpenCvSharp4 with OpenCvSharp4.runtime.win 4.13.0.20261107. Both OpenCvSharp packages declare Apache-2.0. Native binaries carry additional notices. The sample and OPNX.Lib and OPNX.UI have separate terms.

Current AI source directly declares FFmpeg.AutoGen 8.0.0, OpenCvSharp4 4.11.0.20250507 and Microsoft.ML.OnnxRuntime.Gpu 1.18.1. The consuming YOLO sample adds its own OpenCvSharp runtime; review its actual restored graph. The December 15 eight-sample ZIP predates this AI sample. This notice is not clearance for a new binary distribution.

## Source history and models

The YOLOv5 parser may incorporate material from [Yolov5Net](https://github.com/techwingslab/yolov5-net). The exact revision and extent of reuse are unknown. This attribution is included as a precaution. The MIT terms below apply to any material derived from Yolov5Net, including portions incorporated in OPNX source files.

- Copyright (c) 2021 Mentalstack
- [MIT license and copyright notice](third_party_licenses/Yolov5Net-MIT.txt)
- [Upstream license](https://github.com/techwingslab/yolov5-net/blob/master/LICENSE)

OPNX.AI requires user-supplied models. The SDK distribution excludes model weights and ONNX files. See [model sources](README.md#models). Model and exporter terms apply independently. The MIT notice for Yolov5Net covers the C# implementation, not Ultralytics models or training software.
