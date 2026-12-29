namespace OPNX.AI.Models;

public sealed record Detection(
    BoundingBox Box,
    float Confidence,
    int ClassId = 0,
    string? ClassName = null);
