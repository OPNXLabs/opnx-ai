#nullable disable
namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public enum MaskEncoding
    {
        BitPacked1bpp,
    }

    /// <summary>
    /// Box-local mask starting at floor(BoundingBox.Left, BoundingBox.Top).
    /// Pixels are packed row-major without padding, least significant bit first.
    /// </summary>
    public sealed record BitPackedMaskGeometry(
        int Width,
        int Height,
        ReadOnlyMemory<byte> Data,
        MaskEncoding Encoding = MaskEncoding.BitPacked1bpp
    ) : IPredictionGeometry
    {
        #region Properties
        public PredictionGeometryKind Kind => PredictionGeometryKind.Mask;
        #endregion

        #region Public Methods
        public bool IsValidMinSize()
        {
            if (Width <= 0 || Height <= 0) return false;
            if (Encoding != MaskEncoding.BitPacked1bpp) return false;

            long bitCount = (long)Width * Height;
            long minBytes = (bitCount + 7) / 8;
            return Data.Length >= minBytes;
        }
        #endregion
    }
}


