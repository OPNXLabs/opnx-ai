#nullable disable
namespace OPNX.AI.Detect.Yolo.Metadatas
{
    public readonly struct KeypointShape
    {
        #region Properties
        public int Count { get; }

        public int Channels { get; }
        #endregion

        #region Constructors
        public KeypointShape(int count, int channels)
        {
            Count = count;
            Channels = channels;
        }
        #endregion
    }
}


