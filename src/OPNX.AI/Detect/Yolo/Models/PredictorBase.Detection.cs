#nullable disable
using System.Drawing;

namespace OPNX.AI.Detect.Yolo.Models;

public abstract partial class PredictorBase
{
    #region Private / Protected Methods
    protected RectangleF DetectionBounds(float x, float y, float w, float h, int width, int height)
    {
        // Preserve the original v8/v9 integer pixel convention for existing consumers.
        int left = Math.Clamp((int)((x - w / 2 - padLeft) / scaleX), 0, width - 1);
        int top = Math.Clamp((int)((y - h / 2 - padTop) / scaleY), 0, height - 1);
        int right = Math.Clamp((int)((x + w / 2 - padLeft) / scaleX), 0, width - 1);
        int bottom = Math.Clamp((int)((y + h / 2 - padTop) / scaleY), 0, height - 1);
        return RectangleF.FromLTRB(left, top, right, bottom);
    }
    #endregion
}
