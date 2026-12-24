using Flygon.Ggml.Kernel;
using Xunit;

namespace Flygon.Ggml.Tests;

/// <summary>
/// Cross-checks the quantize kernels ported from llama.cpp. For each type, a deterministic
/// float vector <c>x[i] = ((i % 13) - 6) / 6</c> is quantized with <see cref="GgmlQuant"/> and
/// dequantized back; the first eight values must match llama.cpp's own
/// <c>quantize_row_*_ref</c> + <c>dequantize_row_*</c> (golden, captured from the C reference).
/// </summary>
public sealed unsafe class GgmlQuantTests
{
    private delegate void FromFloat(float* x, byte* y, long k);
    private delegate void ToFloat(byte* x, float* y, long k);

    private readonly record struct Case(string Name, FromFloat Quant, ToFloat Dequant, int Qk, int Bsz, double[] Golden);

    private static float[] Signal(int n)
    {
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)((i % 13) - 6) / 6.0f;
        return x;
    }

    private static readonly Case[] Cases =
    {
        new("q2_K",   GgmlQuant.Q2_K,   GgmlDequant.Q2_K,   256, 84,  new double[] { -0.866455078, -0.866455078, -0.866455078, -0.288818359, -0.288818359, -0.288818359, 0.288818359, 0.288818359 }),
        new("q3_K",   GgmlQuant.Q3_K,   GgmlDequant.Q3_K,   256, 110, new double[] { -1.05767822, -0.793258667, -0.793258667, -0.528839111, -0.264419556, -0.264419556, 0, 0.264419556 }),
        new("q4_K",   GgmlQuant.Q4_K,   GgmlDequant.Q4_K,   256, 144, new double[] { -0.981010437, -0.850696564, -0.72038269, -0.459754944, -0.329441071, -0.199127197, 0.0615005493, 0.191814423 }),
        new("q5_K",   GgmlQuant.Q5_K,   GgmlDequant.Q5_K,   256, 176, new double[] { -0.999023438, -0.805303574, -0.676156998, -0.482437134, -0.353290558, -0.159570694, -0.030424118, 0.163295746 }),
        new("q6_K",   GgmlQuant.Q6_K,   GgmlDequant.Q6_K,   256, 210, new double[] { -0.989341259, -0.829770088, -0.670198917, -0.510627747, -0.319142342, -0.159571171, 0, 0.159571171 }),
        new("q8_K",   GgmlQuant.Q8_K,   GgmlDequant.Q8_K,   256, 292, new double[] { -1, -0.834645689, -0.669291317, -0.503937006, -0.330708653, -0.165354326, 0, 0.165354326 }),
        new("tq1_0",  GgmlQuant.TQ1_0,  GgmlDequant.TQ1_0,  256, 54,  new double[] { -1, -1, -1, -1, 0, 0, 0, 0 }),
        new("tq2_0",  GgmlQuant.TQ2_0,  GgmlDequant.TQ2_0,  256, 66,  new double[] { -1, -1, -1, -1, 0, 0, 0, 0 }),
        new("iq4_nl", GgmlQuant.IQ4_NL, GgmlDequant.IQ4_NL, 32,  18,  new double[] { -1.01447296, -0.830749512, -0.663002014, -0.519218445, -0.391410828, -0.175735474, 0.00798797607, 0.199699402 }),
        new("iq4_xs", GgmlQuant.IQ4_XS, GgmlDequant.IQ4_XS, 256, 136, new double[] { -1.02319336, -0.837890625, -0.668701172, -0.523681641, -0.281982422, -0.177246094, 0.00805664062, 0.201416016 }),
        new("mxfp4",  GgmlQuant.MXFP4,  GgmlDequant.MXFP4,  32,  17,  new double[] { -1, -0.75, -0.75, -0.5, -0.375, -0.125, 0, 0.125 }),
        new("nvfp4",  GgmlQuant.NVFP4,  GgmlDequant.NVFP4,  64,  36,  new double[] { -1.03125, -0.6875, -0.6875, -0.515625, -0.34375, -0.171875, 0, 0.171875 }),
        // Grid/IQ codebook quantizers (runtime-built kgrid + neighbour search, see GgmlIqCodebooks).
        // IQ2_XXS / IQ2_XS / IQ1_S use a uniform (all-ones) importance matrix on both the C
        // reference and the C# no-arg kernel; the rest use the NULL-weight fallback path.
        new("iq2_xxs", GgmlQuant.IQ2_XXS, GgmlDequant.IQ2_XXS, 256, 66,  new double[] { -1.17081928, -0.680708885, -0.680708885, -0.680708885, -0.217826843, -0.217826843, 0.217826843, 0.680708885 }),
        new("iq2_xs",  GgmlQuant.IQ2_XS,  GgmlDequant.IQ2_XS,  256, 74,  new double[] { -1.02134514, -1.02134514, -0.593805313, -0.1900177, -0.593805313, -0.1900177, 0.1900177, 0.1900177 }),
        new("iq2_s",   GgmlQuant.IQ2_S,   GgmlDequant.IQ2_S,   256, 82,  new double[] { -0.873613358, -0.873613358, -0.873613358, -0.873613358, -0.279556274, -0.279556274, 0.279556274, 0.279556274 }),
        new("iq3_xxs", GgmlQuant.IQ3_XXS, GgmlDequant.IQ3_XXS, 256, 98,  new double[] { -0.99707222, -0.815786362, -0.634500504, -0.815786362, -0.453214645, -0.271928787, 0.0906429291, 0.271928787 }),
        new("iq3_s",   GgmlQuant.IQ3_S,   GgmlDequant.IQ3_S,   256, 110, new double[] { -0.953432083, -0.953432083, -0.606729507, -0.606729507, -0.43337822, -0.260026932, 0.0866756439, 0.0866756439 }),
        new("iq1_s",   GgmlQuant.IQ1_S,   GgmlDequant.IQ1_S,   256, 50,  new double[] { -1.01657867, -1.01657867, -1.01657867, -0.112953186, -0.112953186, -0.112953186, -0.112953186, -0.112953186 }),
        new("iq1_m",   GgmlQuant.IQ1_M,   GgmlDequant.IQ1_M,   256, 56,  new double[] { -0.982795715, -0.982795715, -0.982795715, -0.109199524, -0.109199524, -0.109199524, -0.109199524, -0.109199524 }),
    };

    [Theory]
    [MemberData(nameof(Data))]
    public static void QuantizeMatchesLlamaCppReference(int i)
    {
        Case c = Cases[i];
        float[] x = Signal(c.Qk);
        fixed (float* px = x)
        fixed (byte* q = new byte[c.Bsz])
        fixed (float* deq = new float[c.Qk])
        {
            c.Quant(px, q, c.Qk);       // quantize
            c.Dequant(q, deq, c.Qk);    // dequantize back
            for (int j = 0; j < c.Golden.Length; j++)
            {
                double actual = deq[j];
                double expected = c.Golden[j];
                double scale = Math.Max(1.0, Math.Abs(expected));
                Assert.True(Math.Abs(actual - expected) <= 1e-3 * scale,
                    $"{c.Name}[{j}]: {actual:0.000000} != reference {expected:0.000000}");
            }
        }
    }

    public static IEnumerable<object[]> Data() =>
        Enumerable.Range(0, Cases.Length).Select(i => new object[] { i });
}
