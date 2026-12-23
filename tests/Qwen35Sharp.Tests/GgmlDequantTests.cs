using Flygon.Ggml.Kernel;
using Xunit;

namespace Flygon.Ggml.Tests;

/// <summary>
/// Cross-checks the dequantize kernels ported from llama.cpp against the C reference.
/// Each block is filled with the deterministic byte pattern <c>b[i] = (i*0x67+0x37)&amp;0xFF</c>
/// and the first eight dequantized values are compared to the values produced by llama.cpp's own
/// <c>dequantize_row_*</c> (golden, captured from a reference build of ggml-quants.c).
/// </summary>
public sealed unsafe class GgmlDequantTests
{
    private delegate void ToFloat(byte* x, float* y, long k);

    private readonly record struct Case(string Name, GgmlType Type, ToFloat Dequant, int Qk, int Bsz, double[] Golden);

    private static byte[] Pattern(int n)
    {
        var b = new byte[n];
        for (int i = 0; i < n; i++) b[i] = (byte)((i * 0x67u + 0x37u) & 0xFFu);
        return b;
    }

    private static readonly Case[] Cases =
    {
        new("q2_K",    GgmlType.Q2_K,    GgmlDequant.Q2_K,    256, 84,  new double[] { -537.784546, -358.518921, -179.253296, 0.0123252869, -537.784546, -358.518921, -179.253296, 0.0123252869 }),
        new("q3_K",    GgmlType.Q3_K,    GgmlDequant.Q3_K,    256, 110, new double[] { 0.056163311, -0.0374422073, 0.0187211037, -0.0748844147, 0.056163311, -0.0374422073, 0.0187211037, -0.0748844147 }),
        new("q5_K",    GgmlType.Q5_K,    GgmlDequant.Q5_K,    256, 176, new double[] { -193454.656, -193453.609, -193454.422, -193453.391, -193454.188, -193453.156, -193453.953, -193452.922 }),
        new("q8_K",    GgmlType.Q8_K,    GgmlDequant.Q8_K,    256, 292, new double[] { -2.907617e28, 3.74759543e28, -6.1383029e28, 5.16909704e27, 7.17212196e28, -2.7137759e28, 3.94143653e28, -5.94446157e28 }),
        new("tq1_0",   GgmlType.TQ1_0,   GgmlDequant.TQ1_0,   256, 54,  new double[] { 0.000187277794, 0.0, 0.000187277794, 0.0, -0.000187277794, 0.000187277794, 0.0, 0.000187277794 }),
        new("tq2_0",   GgmlType.TQ2_0,   GgmlDequant.TQ2_0,   256, 66,  new double[] { 891.5, 445.75, 0.0, -445.75, 891.5, 445.75, 0.0, -445.75 }),
        new("iq2_xxs", GgmlType.IQ2_XXS, GgmlDequant.IQ2_XXS, 256, 66,  new double[] { 0.512087345, -0.16386795, -0.512087345, -0.16386795, -0.16386795, 0.16386795, -0.16386795, -0.16386795 }),
        new("iq2_xs",  GgmlType.IQ2_XS,  GgmlDequant.IQ2_XS,  256, 74,  new double[] { -0.208628178, 0.0667610168, 0.208628178, -0.0667610168, 0.0667610168, 0.0667610168, -0.0667610168, -0.0667610168 }),
        new("iq3_xxs", GgmlType.IQ3_XXS, GgmlDequant.IQ3_XXS, 256, 98,  new double[] { 2.9162426, -0.564434052, 0.188144684, -0.188144684, -2.06959152, -0.188144684, 0.564434052, 0.940723419 }),
        new("iq1_s",   GgmlType.IQ1_S,   GgmlDequant.IQ1_S,   256, 50,  new double[] { -0.0614504814, -0.0614504814, -0.00682783127, -0.00682783127, 0.0477948189, -0.00682783127, -0.0614504814, -0.00682783127 }),
        new("iq4_nl",  GgmlType.IQ4_NL,  GgmlDequant.IQ4_NL,  32,  18,  new double[] { 0.212421417, -0.321666718, 0.394496918, -0.151729584, 0.631195068, -0.00606918335, -0.685817719, 0.133522034 }),
        new("iq3_s",   GgmlType.IQ3_S,   GgmlDequant.IQ3_S,   256, 110, new double[] { 1.80254745, -2.45801926, 1.47481155, 0.819339752, 1.47481155, 1.80254745, 2.45801926, 0.16386795 }),
        new("iq2_s",   GgmlType.IQ2_S,   GgmlDequant.IQ2_S,   256, 82,  new double[] { 0.880790234, -0.16386795, 0.16386795, -0.880790234, -0.512087345, 0.16386795, 0.512087345, 0.16386795 }),
        new("iq4_xs",  GgmlType.IQ4_XS,  GgmlDequant.IQ4_XS,  256, 136, new double[] { 8.91563034, -1.73578644, 5.44405746, -3.86606979, 2.99817657, -6.54864883, 1.02569199, -10.0202217 }),
        new("iq1_m",   GgmlType.IQ1_M,   GgmlDequant.IQ1_M,   256, 56,  new double[] { 2560.78125, 2560.78125, 284.53125, 2560.78125, 284.53125, 2560.78125, 284.53125, 2560.78125 }),
        new("mxfp4",   GgmlType.MXFP4,   GgmlDequant.MXFP4,   32,  17,  new double[] { -8.47032947e-22, 6.3527471e-22, -4.23516474e-22, 3.17637355e-22, -2.11758237e-22, 1.05879118e-22, 0.0, -1.27054942e-21 }),
        new("nvfp4",   GgmlType.NVFP4,   GgmlDequant.NVFP4,   64,  36,  new double[] { 1.40625, -0.9375, 0.46875, 0.0, -5.625, 3.75, -2.8125, 1.875 }),
    };

    [Theory]
    [MemberData(nameof(Data))]
    public static void DequantMatchesLlamaCppReference(int i)
    {
        Case c = Cases[i];
        byte[] b = Pattern(c.Bsz);
        fixed (byte* pb = b)
        fixed (float* deq = new float[c.Qk])
        {
            c.Dequant(pb, deq, c.Qk);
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
