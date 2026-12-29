#nullable disable
using OpenCvSharp;
using OPNX.AI.Detect.Yolo.Abstractions;

namespace OPNX.AI.Detect.Yolo.Metadatas
{
    public interface IYoloMetadata
    {
        string Model_Author { get; }

        string Model_Description { get; }

        string Model_Version { get; }

        YoloTask Model_Task { get; }

        Size Model_ImageSize { get; }

        IReadOnlyList<YoloClass> Model_Classes { get; }

        string Input_ColumnName { get; }
        Size Input_Size { get; }

        string[] Output_Array { get; }
        string Output_ColumnName { get; }
        int Output_Dimensions { get; }
        bool Output_UseDetect { get; }
    }
}


