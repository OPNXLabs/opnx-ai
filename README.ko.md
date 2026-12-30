# OPNX.AI

[English](https://github.com/OPNXLabs/opnx-ai/blob/master/README.md)

**스마트 관제와 영상 분석을 위한 C#/.NET AI SDK입니다.**

카메라 영상에서 사람과 차량 같은 객체를 인식하고, 검출 결과를 바탕으로 알람과 스마트 검색 기능을 개발할 수 있습니다. OPNX.AI는 YOLO 모델을 실행해 객체의 종류, 신뢰도, 위치를 반환합니다. 모델에 따라 분할 마스크, 포즈 관절점, 회전 경계 상자와 이미지 분류 결과도 제공합니다.

**Build on OPNX. Focus on your domain.**

영상 분야의 전문 지식이나 경험이 많지 않아도 C#/.NET으로 본인의 산업에 필요한 영상 솔루션 개발을 시작하세요. 공개 소스·NuGet 패키지·실행 샘플과 선호하는 코딩 AI를 활용해 OPNX의 재사용 가능한 기반 기술 위에서 비즈니스 로직 개발에 집중할 수 있습니다.

코딩 AI는 개발자가 선택하는 외부 도구이며, OPNX에 내장된 기능이 아닙니다.

[개발자 시작](#시작하기) · [OPNX.Samples GitHub](https://github.com/OPNXLabs/opnx-samples) · [프로젝트 상담](#영상-연동과-맞춤-개발)

![AI로 생성한 교통 장면에서 YOLO26s로 차량과 보행자를 검출한 화면](https://raw.githubusercontent.com/OPNXLabs/opnx-ai/master/docs/images/yolo-image-analysis.png)

AI로 생성한 교통 장면을 OPNX.Samples.Yolo에서 YOLO26s로 분석한 예시입니다. OPNX.UI 뷰어에 차량과 보행자 등 31건의 검출 결과를 경계 상자와 신뢰도로 표시합니다. 실행 로그에는 추론과 그리기 시간이 기록됩니다.

## 스마트 관제와 스마트 검색

| OPNX.AI가 제공하는 결과 | 응용 프로그램에서 개발할 수 있는 기능 |
| --- | --- |
| 객체 종류·신뢰도·경계 상자 | 관심 구역에 들어온 사람이나 차량 표시, 감지 이벤트와 알람 |
| 분할 마스크·회전 경계 상자 | 객체가 차지하는 영역 표시, 지정 구역과의 겹침 판정 |
| 포즈 관절점·이미지 분류 | 자세 분석과 장면별 영상 분류 |

예를 들어 **어제 오후 2시부터 3시 사이에 3번 카메라의 출입구에 사람이 나타난 영상**을 찾으려면, 응용 프로그램에서 검출 결과에 카메라 ID와 녹화 시각을 붙여 저장합니다. 객체 종류와 시간, 관심 구역으로 검색한 뒤 해당 시각의 녹화 영상을 재생할 수 있습니다. 검색용 데이터 저장과 조회, 알람 규칙, 녹화 재생은 응용 프로그램에서 구현합니다.

## 시작하기

.NET 10 x64 프로젝트에서 아래 명령으로 최신 프리뷰를 설치하고 운영체제에 맞는 OpenCvSharp 네이티브 런타임을 추가하세요.

```powershell
dotnet add package OPNX.AI --prerelease
```

소스에서 시작하려면 .NET 10 x64 프로젝트에 `src/OPNX.AI/OPNX.AI.csproj`를 참조하고, 운영체제에 맞는 OpenCvSharp 네이티브 런타임을 추가하세요. 아래 예제에는 이미지와 포즈 모델이 필요합니다.

### YOLO 이미지 분석 샘플

**OPNX.Samples.Yolo**는 OPNX.AI의 전용 WPF 예제입니다. 위 화면처럼 ONNX 모델로 이미지를 분석하고 OPNX.UI 뷰어에서 객체의 위치와 신뢰도를 확인할 수 있습니다. 실행 로그에서 모델 로딩, 이미지 준비, 추론, 그리기 시간도 비교할 수 있습니다.

[OPNX.Samples.Yolo 소스 보기](https://github.com/OPNXLabs/opnx-samples/tree/master/src/OPNX.Samples.Yolo)

샘플은 NuGet에서 OPNX.AI 패키지를 가져옵니다. Windows x64에 .NET 10 SDK를 설치한 뒤 [OPNX.Samples](https://github.com/OPNXLabs/opnx-samples)를 내려받고, 저장소 루트에서 아래 명령을 실행하세요.

```powershell
dotnet run --project src/OPNX.Samples.Yolo
```

모델 버전과 Task, CPU 또는 CUDA를 선택하고 ONNX 파일을 지정하세요. 이미지를 열면 분석이 시작됩니다. 같은 설정으로 재실행하면 모델 세션을 재사용합니다.

## SDK 사용 환경

.NET 10 x64와 OpenCvSharp에 맞는 네이티브 런타임이 필요합니다. 기본 장치는 CPU입니다. CUDA와 TensorRT는 호환되는 제조사 라이브러리가 필요합니다. 작업자별로 predictor를 하나씩 사용하세요.

## 구성 요소와 프로젝트 범위

| 구성 요소 | 역할 |
| --- | --- |
| [OPNX.Lib](https://github.com/OPNXLabs/opnx-lib) | 영상·통신·데이터 기반 |
| [OPNX.UI](https://github.com/OPNXLabs/opnx-ui) | WPF 영상·관제 UI |
| [OPNX.AI](https://github.com/OPNXLabs/opnx-ai) | ONNX YOLO 이미지 추론 |
| [OPNX Samples](https://github.com/OPNXLabs/opnx-samples) | 실행 예제와 YOLO 정지 이미지 소스 샘플 |
| OPNX.V | 핵심 v1.0 구현 완료, 배포·현장 검증 준비 중인 소스 비공개 제품 |

NuGet은 프리뷰이며 YOLO 샘플은 `0.1.0-preview.20261230.1`을 사용합니다. 모델·가중치·트래커·re-ID는 포함하지 않습니다. task별 호환성은 아래 표를 따르며 모든 모델·환경 검증을 의미하지 않습니다. 알람·검색·프레임 스케줄링은 애플리케이션에서 구현합니다.

## 구성

`PredictionTrackingExtensions.ToTrackingDetection`은 추론 결과를 Detection 데이터로 변환하는 어댑터이며, 프레임 간 동일성을 유지하거나 추적 ID를 부여하는 트래커가 아닙니다.

- Common은 검출 결과와 좌표를 정의합니다.
- Detect/Yolo는 ONNX 추론과 버전별 출력 해석을 담당합니다.


## YOLO

버전별 YoloV4Predictor~YoloV12Predictor, YoloV26Predictor 또는 YoloXPredictor를 사용합니다. 기존 ObjectDetection 이름도 사용할 수 있습니다. 호출 시 None이면 생성 시 기본 Task를 사용합니다. 생성 시에도 None이면 모델 메타데이터를 따르고 설정이 없으면 Detection을 사용합니다.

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

| 버전 | 지원 작업 |
| --- | --- |
| v4, v6, v10, YOLOX | 검출 |
| v5 | 검출, 분할, 분류 |
| v7 | 검출, 포즈 |
| v9 | 검출, 분할 |
| v8, v11, v12, YOLO26 | 검출, 분할, 포즈, 회전 박스, 분류 |

고정 크기 단일 이미지 float32 RGB 입력은 NCHW 또는 NHWC입니다. v4는 그리드 3개 또는 박스·점수 출력, v8·v9·v11·v12는 기본적으로 NMS 없는 후보 텐서를 사용합니다. v11은 분리된 출력 6개도 지원합니다. 분할에는 프로토타입 텐서가 필요합니다. 포즈는 kpt_shape를 읽고 기본값은 17개 점과 점당 3개 값입니다.

YOLO26은 최종 검출 결과를 반환하는 end-to-end 출력과 후보별 점수를 반환하는 출력을 지원합니다. 전자는 중복 제거를 생략합니다. 위 샘플은 YOLO26s 검출 모델을 실행한 결과입니다. 출력 해석 코드는 합성 데이터로도 확인했습니다.

## 모델

사용 권한을 확인한 ONNX 파일을 직접 선택하세요. SDK 배포본에는 모델과 가중치를 포함하지 않습니다. 표는 공식 프로젝트의 소프트웨어 조건을 안내합니다. 개별 가중치와 변환 도구의 조건은 별도로 확인하세요. SDK는 제3자 모델의 상업적 사용 권한을 부여하지 않습니다.

| 모델 | 공식 출처 | 라이선스 |
| --- | --- | --- |
| v4 | [Darknet](https://github.com/AlexeyAB/darknet) · [TensorFlow export](https://github.com/hunglc007/tensorflow-yolov4-tflite) | 릴리스별 확인 |
| v5 | [YOLOv5](https://github.com/ultralytics/yolov5) | AGPL-3.0 / Enterprise |
| v6 | [YOLOv6](https://github.com/meituan/YOLOv6) | GPL-3.0 |
| v7 | [YOLOv7](https://github.com/WongKinYiu/yolov7) | GPL-3.0 |
| v8, v11, YOLO26 | [Ultralytics](https://github.com/ultralytics/ultralytics) · [내보내기](https://docs.ultralytics.com/modes/export/) | AGPL-3.0 / Enterprise |
| v9 | [YOLOv9](https://github.com/WongKinYiu/yolov9) | GPL-3.0 |
| v10 | [YOLOv10](https://github.com/THU-MIG/yolov10) | AGPL-3.0 |
| v12 | [YOLO12](https://github.com/sunsmarterjie/yolov12) | AGPL-3.0 |
| YOLOX | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 |

## OPNX SDK와 OPNX.V

[OPNX.Lib](https://github.com/OPNXLabs/opnx-lib)는 영상 디코딩과 스트리밍을, [OPNX.UI](https://github.com/OPNXLabs/opnx-ui)는 WPF 관제 화면을 제공합니다. [RTSP 뷰어](https://github.com/OPNXLabs/opnx-samples/tree/master/src/OPNX.Samples.RtspViewer)에서 영상 입력을, [재생 타임라인](https://github.com/OPNXLabs/opnx-samples/tree/master/src/OPNX.Samples.PlaybackTimeline)에서 이벤트 표시를 살펴보세요.

영상 분석을 관제 화면에 연결하려면 Lib에서 디코딩한 프레임을 AI에 전달하고, UI에서 객체 위치를 표시하거나 감지 시각을 재생 타임라인에 연결할 수 있습니다.

**OPNX.V**는 Lib와 UI를 적용한 소스 비공개 분산형 VMS/NVR입니다. 아래 화면은 제품의 다채널 관제 예시입니다. [라이브·녹화·재생 데모](https://github.com/OPNXLabs/opnx-lib/blob/master/docs/images/opnx-v-live-record-playback.gif)

![OPNX.V 다채널 관제](https://raw.githubusercontent.com/OPNXLabs/opnx-lib/master/docs/images/opnx-v-live-monitoring.png)

## 영상 연동과 맞춤 개발

기존 VMS에 객체 인식과 스마트 검색을 연동하거나 유료 PoC, 맞춤 개발, OEM 공급, 공동 개발을 논의하려면 **opnx@opnx.kr** 또는 [OPNX 공식 홈페이지](https://www.opnx.kr/)로 문의해 주세요. 연동할 시스템, 필요한 입력·출력과 시연할 업무 흐름 한 가지를 알려주시면 좋습니다. 첫 문의에는 인증 정보나 비공개 영상을 보내지 마세요.

## 라이선스

[영문 원문](https://github.com/OPNXLabs/opnx-ai/blob/master/LICENSE) · [한국어](https://github.com/OPNXLabs/opnx-ai/blob/master/LICENSE.ko.txt) · [제3자 고지](https://github.com/OPNXLabs/opnx-ai/blob/master/THIRD-PARTY-NOTICES.md)

OPNX가 소유하고 권리를 확보한 부분은 학습·연구·테스트·비운영 내부 평가에 사용할 수 있습니다. 상업적 사용, 운영 및 재배포에는 사전 서면 허가가 필요합니다. 제3자 권리는 개별 조건을 따릅니다.

[OPNX.Lib](https://github.com/OPNXLabs/opnx-lib) · [OPNX.UI](https://github.com/OPNXLabs/opnx-ui) · [OPNX.Samples](https://github.com/OPNXLabs/opnx-samples)

---

> **“강하고 담대하라. 두려워하지 말며 놀라지 말라.”**
>
> — 여호수아 1:9
