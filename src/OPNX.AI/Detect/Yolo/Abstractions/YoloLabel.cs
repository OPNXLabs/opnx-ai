#nullable disable
namespace OPNX.AI.Detect.Yolo.Abstractions
{
    public class YoloLabel
    {
        #region Properties
        public int Id { get; set; }
        public string Name { get; set; }
        public YoloLabelKind Kind { get; set; } = YoloLabelKind.Generic;
        #endregion

        #region Public Methods
        public override string ToString()
        {
            return $"{Id}: '{Name}'";
        }
        #endregion
    }
}


