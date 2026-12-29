#nullable disable
namespace OPNX.AI.Detect.Yolo.Metadatas
{
    public class YoloClass
    {
        #region Properties
        public int Id { get; }

        public string Name { get; }
        #endregion

        #region Constructors
        public YoloClass(int id, string name)
        {
            Id = id;
            Name = name;
        }
        #endregion

        #region Public Methods
        public override string ToString()
        {
            return $"{Id}: '{Name}'";
        }
        #endregion
    }
}


