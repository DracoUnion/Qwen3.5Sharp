namespace Flygon.Ggml.Kernel;

/// <summary>Mirrors <c>enum ggml_glu_op</c> (6 values, exact order).</summary>
public enum GgmlGluOp
{
    REGLU,
    GEGLU,
    SWIGLU,
    SWIGLU_OAI,
    GEGLU_ERF,
    GEGLU_QUICK,
    Count = 6,
}
