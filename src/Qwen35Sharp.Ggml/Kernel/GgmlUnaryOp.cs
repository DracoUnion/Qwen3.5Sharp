namespace Flygon.Ggml.Kernel;

/// <summary>Mirrors <c>enum ggml_unary_op</c> (22 values, exact order).</summary>
public enum GgmlUnaryOp
{
    ABS,
    SGN,
    NEG,
    STEP,
    TANH,
    ELU,
    RELU,
    SIGMOID,
    GELU,
    GELU_QUICK,
    SILU,
    HARDSWISH,
    HARDSIGMOID,
    EXP,
    EXPM1,
    SOFTPLUS,
    GELU_ERF,
    XIELU,
    FLOOR,
    CEIL,
    ROUND,
    TRUNC,
    Count = 22,
}
