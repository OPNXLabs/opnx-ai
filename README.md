# OPNX.AI

[한국어](https://github.com/OPNXLabs/opnx-ai/blob/master/README.ko.md)

**A C#/.NET AI SDK for smart video monitoring and image analysis.**

Detect people, vehicles and other objects in camera frames and use the results to build alerts and smart video search. OPNX.AI runs YOLO models and returns object classes, confidence scores and locations. Compatible models also provide segmentation masks, pose keypoints, oriented boxes and image classification.

**Build on OPNX. Focus on your domain.**

Build video solutions for your industry with your C#/.NET skills, even with limited video experience. Use public source code, NuGet packages and runnable samples with your preferred coding AI to build on reusable OPNX foundations and focus on your business logic.

Use the external coding AI tools you prefer. OPNX does not include an AI coding assistant.

[Developer quick start](#start-here) · [OPNX.Samples on GitHub](https://github.com/OPNXLabs/opnx-samples) · [Discuss a project](#video-integration-and-custom-development)

![YOLO26s detecting vehicles and pedestrians in an AI-generated traffic scene](https://raw.githubusercontent.com/OPNXLabs/opnx-ai/master/docs/images/yolo-image-analysis.png)

OPNX.Samples.Yolo analyzes an AI-generated traffic scene with YOLO26s. The OPNX.UI viewer displays 31 detections, including vehicles and pedestrians, with bounding boxes and confidence scores. The log shows prediction and drawing times.

## Smart Monitoring and Video Search

| OPNX.AI output | Features you can build |
| --- | --- |
| Object classes, confidence scores and boxes | Highlight people or vehicles in a region of interest and trigger alerts |
| Segmentation masks and oriented boxes | Display object outlines and check overlap with a defined zone |
| Pose keypoints and image classification | Analyze posture and organize footage by scene |

To find **footage of people at the entrance on camera 3 between 2 and 3 p.m. yesterday**, store each detection with its camera ID and recording timestamp. Filter by object class, time and region, then open the recording at the matching time. Your application handles indexing, queries, alert rules and playback.

## Start here

To install the latest preview in a .NET 10 x64 project, run the following command and add the OpenCvSharp native runtime for your platform.

```powershell
dotnet add package OPNX.AI --prerelease
```

To use the source, reference `src/OPNX.AI/OPNX.AI.csproj` from a .NET 10 x64 application and add the OpenCvSharp native runtime for your platform. The example below requires an image and a pose model.

### YOLO Image Analysis Sample

**OPNX.Samples.Yolo** is a WPF sample built for OPNX.AI. Run an ONNX model on an image and inspect object locations and confidence scores in the OPNX.UI viewer shown above. The log reports model loading, image preparation, prediction and drawing times separately.

[View the OPNX.Samples.Yolo source](https://github.com/OPNXLabs/opnx-samples/tree/master/src/OPNX.Samples.Yolo)

The sample uses the OPNX.AI NuGet package. Install the .NET 10 SDK on Windows x64, clone [OPNX.Samples](https://github.com/OPNXLabs/opnx-samples), and run the following command from the repository root.

```powershell
dotnet run --project src/OPNX.Samples.Yolo
```

Select the model version, task, CPU or CUDA, and an ONNX file. Open an image to run inference. Repeated runs with the same settings reuse the session.

## SDK requirements

Use .NET 10 x64, OpenCvSharp and a matching native runtime. CPU is the default. CUDA and TensorRT require compatible vendor libraries. Use one predictor per worker.

## Components And Project Scope

| Component | Role |
| --- | --- |
| [OPNX.Lib](https://github.com/OPNXLabs/opnx-lib) | Video, streaming, communication and data foundations |
| [OPNX.UI](https://github.com/OPNXLabs/opnx-ui) | WPF video and monitoring controls |
| [OPNX.AI](https://github.com/OPNXLabs/opnx-ai) | ONNX YOLO inference with detection, segmentation, pose, oriented boxes and classification results |
| [OPNX Samples](https://github.com/OPNXLabs/opnx-samples) | Runnable examples and the YOLO still-image source sample |
| OPNX.V | Closed-source product example with core v1.0 implemented; deployment and field validation are being prepared |

The NuGet SDK is preview; the YOLO sample uses `0.1.0-preview.20261230.1`. Models, weights, trackers and re-ID are not included. Task/model-output compatibility follows the table below, not a claim of validation of every model or environment. Applications implement alerts, search and frame scheduling.

## Structure

`PredictionTrackingExtensions.ToTrackingDetection` converts prediction data to a detection record; it is not a tracker and does not assign persistent identities across frames.

- `Common`: shared bounding-box and detection models.
- `Detect`: YOLO inference and output parsing.


## YOLO

`OPNX.AI/Detect/Yolo` contains the ONNX Runtime and OpenCvSharp inference implementation. It supports the existing YOLO v4-v12, YOLOX and YOLO26 parsers.

Use the version-specific predictors (YoloV4Predictor through YoloV12Predictor, YoloV26Predictor, or YoloXPredictor). The ObjectDetection names remain available for existing callers.

Pass a task to the constructor or `Create` to set the default. A task passed to `Predict` applies to that call only. `None` uses the creation default, which comes from ONNX `task` metadata when omitted. Models without task metadata default to detection.

```csharp
using OPNX.AI.Detect.Yolo.Abstractions;
using OPNX.AI.Detect.Yolo.Models.V8;
using OpenCvSharp;
using System.Linq;

using var frame = Cv2.ImRead("image.jpg", ImreadModes.Color);

using var predictor = YoloV8Predictor.Create("pose.onnx", task: YoloTask.Pose);
var people = predictor.Predict(frame, YoloTask.None, confidence: 0.3f);
var points = people.SelectMany(p => p.Geometries.OfType<KeypointsGeometry>());
```

| Version | Supported ONNX tasks |
| --- | --- |
| v4, v6, v10, YOLOX | Detection |
| v5 | Detection, segmentation, classification |
| v7 | Detection, pose |
| v9 | Detection, segmentation |
| v8, v11, v12, YOLO26 | Detection, segmentation, pose, oriented bounding boxes, classification |

The selected task must match the exported model outputs. Use single-image float32 exports with fixed spatial dimensions. RGB inputs may use NCHW or NHWC order. YOLOv4 supports the three anchor grids, unbatched scores and center boxes, or batched corner boxes and scores. For v8, v9, v11 and v12, use decoded candidates in `[1, features, candidates]` order without embedded NMS. V11 also supports the six-output reg/cls format. v5 segmentation and v7 pose use `[1, candidates, features]` with objectness. Segmentation requires a second NCHW prototype tensor. Pose uses `kpt_shape` or defaults to 17 points with three values each. Classification returns scores in descending order with empty bounding boxes.

YOLO26 supports end-to-end outputs and raw candidate scores. The end-to-end path skips duplicate suppression. The sample above shows a YOLO26s detection run. Synthetic outputs were also used to test the parser.

## Models

Choose a compatible ONNX file you are entitled to use. The SDK distribution excludes weights and ONNX models. The table lists upstream software terms for orientation. Verify each checkpoint, exporter and intended use separately. The SDK grants no commercial rights to third-party models.

| Model | Official source | License |
| --- | --- | --- |
| v4 | [Darknet](https://github.com/AlexeyAB/darknet) · [TensorFlow export](https://github.com/hunglc007/tensorflow-yolov4-tflite) | Check the specific release |
| v5 | [YOLOv5](https://github.com/ultralytics/yolov5) | AGPL-3.0 / Enterprise |
| v6 | [YOLOv6](https://github.com/meituan/YOLOv6) | GPL-3.0 |
| v7 | [YOLOv7](https://github.com/WongKinYiu/yolov7) | GPL-3.0 |
| v8, v11, YOLO26 | [Ultralytics](https://github.com/ultralytics/ultralytics) · [Export](https://docs.ultralytics.com/modes/export/) | AGPL-3.0 / Enterprise |
| v9 | [YOLOv9](https://github.com/WongKinYiu/yolov9) | GPL-3.0 |
| v10 | [YOLOv10](https://github.com/THU-MIG/yolov10) | AGPL-3.0 |
| v12 | [YOLO12](https://github.com/sunsmarterjie/yolov12) | AGPL-3.0 |
| YOLOX | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 |

## OPNX SDK and OPNX.V

[OPNX.Lib](https://github.com/OPNXLabs/opnx-lib) handles video decoding and streaming. [OPNX.UI](https://github.com/OPNXLabs/opnx-ui) provides WPF monitoring controls. Explore video input in the [RTSP viewer](https://github.com/OPNXLabs/opnx-samples/tree/master/src/OPNX.Samples.RtspViewer) and event presentation in the [playback timeline](https://github.com/OPNXLabs/opnx-samples/tree/master/src/OPNX.Samples.PlaybackTimeline).

For a monitoring application, pass frames decoded by Lib to AI, then use UI to overlay detections and link event timestamps to the playback timeline.

**OPNX.V** is a closed-source distributed VMS/NVR built with Lib and UI. The screen below shows product monitoring. [Watch live monitoring, recording and playback](https://github.com/OPNXLabs/opnx-lib/blob/master/docs/images/opnx-v-live-record-playback.gif)

![OPNX.V monitoring](https://raw.githubusercontent.com/OPNXLabs/opnx-lib/master/docs/images/opnx-v-live-monitoring.png)

## Video Integration and Custom Development

For object detection and smart search integration with an existing VMS, a scoped paid PoC, custom development, OEM delivery or joint development, contact **opnx@opnx.kr** or visit [OPNX](https://www.opnx.kr/). Describe the system, expected inputs and outputs, and one workflow to demonstrate. Please keep credentials and private footage out of the initial inquiry.

## License

[OPNX License](https://github.com/OPNXLabs/opnx-ai/blob/master/LICENSE) · [한국어](https://github.com/OPNXLabs/opnx-ai/blob/master/LICENSE.ko.txt) · [Third-party notices](https://github.com/OPNXLabs/opnx-ai/blob/master/THIRD-PARTY-NOTICES.md)

Learning, research, testing and internal non-production evaluation are permitted under the license for eligible OPNX-owned material. Commercial use, production and redistribution require prior written permission. Third-party terms apply separately.

[OPNX.Lib](https://github.com/OPNXLabs/opnx-lib) · [OPNX.UI](https://github.com/OPNXLabs/opnx-ui) · [OPNX.Samples](https://github.com/OPNXLabs/opnx-samples)

---

> **“Have not I commanded thee? Be strong and of a good courage; be not afraid, neither be thou dismayed: for the LORD thy God is with thee whithersoever thou goest.”**
>
> — Joshua 1:9, King James Version (KJV)
