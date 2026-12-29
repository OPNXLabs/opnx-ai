namespace OPNX.AI.Models;

public readonly record struct BoundingBox(float X, float Y, float Width, float Height)
{
    #region Properties
    public float Right => X + Width;
    public float Bottom => Y + Height;
    public float Area => MathF.Max(0, Width) * MathF.Max(0, Height);
    public bool IsValid => float.IsFinite(X) && float.IsFinite(Y) &&
                           float.IsFinite(Width) && float.IsFinite(Height) &&
                           Width > 0 && Height > 0;
    #endregion

    #region Public Methods
    public static float IntersectionOverUnion(in BoundingBox left, in BoundingBox right)
    {
        var width = MathF.Max(0, MathF.Min(left.Right, right.Right) - MathF.Max(left.X, right.X));
        var height = MathF.Max(0, MathF.Min(left.Bottom, right.Bottom) - MathF.Max(left.Y, right.Y));
        var intersection = width * height;
        var union = left.Area + right.Area - intersection;
        return union <= 0 ? 0 : intersection / union;
    }
    #endregion
}
