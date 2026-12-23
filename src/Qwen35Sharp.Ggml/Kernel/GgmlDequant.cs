using System.Runtime.CompilerServices;

namespace Flygon.Ggml.Kernel;

/// <summary>
/// Dequantize (to_float) row kernels for the standard block types, ported from
/// <c>ggml-quants.c</c>. x points at the row (nb blocks of <c>BlckSize</c>), y receives
/// <c>k</c> floats. Fields are read by byte offset to avoid struct-packing assumptions.
/// Covered: Q1_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q6_K, and the K-quants Q2_K / Q3_K /
/// Q5_K / Q8_K, ternary TQ1_0 / TQ2_0, the importance-quantized IQ* types (via the GGML
/// codebook tables in <see cref="GgmlDequantTables"/>), and the microscaling MXFP4 / NVFP4.
/// (The matching FromFloatRef / quantize direction is still a stub in GgmlQuant.)
/// </summary>
public static unsafe class GgmlDequant
{
    // ---- non-K types (block size 18..36, qk 32/128) ------------------------------

    public static void Q1_0(byte* x, float* y, long k)
    {
        const int qk = 128, bsz = 18;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            for (int j = 0; j < qk; j++)
            {
                byte bit = (byte)((b[2 + j / 8] >> (j % 8)) & 1);
                y[(long)i * qk + j] = bit != 0 ? d : -d;
            }
        }
    }

    public static void Q4_0(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 18;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            for (int j = 0; j < qk / 2; j++)
            {
                byte q = b[2 + j];
                y[(long)i * qk + j] = ((q & 0x0F) - 8) * d;
                y[(long)i * qk + j + qk / 2] = ((q >> 4) - 8) * d;
            }
        }
    }

    public static void Q4_1(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 20;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            float m = GgmlMath.F16ToF32(*(ushort*)(b + 2));
            for (int j = 0; j < qk / 2; j++)
            {
                byte q = b[4 + j];
                y[(long)i * qk + j] = (q & 0x0F) * d + m;
                y[(long)i * qk + j + qk / 2] = (q >> 4) * d + m;
            }
        }
    }

    public static void Q5_0(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 22;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            uint qh = Unsafe.ReadUnaligned<uint>(b + 2);
            for (int j = 0; j < qk / 2; j++)
            {
                int xh0 = (int)(((qh >> (j + 0)) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                byte q = b[6 + j];
                y[(long)i * qk + j] = (((q & 0x0F) | xh0) - 16) * d;
                y[(long)i * qk + j + qk / 2] = (((q >> 4) | xh1) - 16) * d;
            }
        }
    }

    public static void Q5_1(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 24;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            float m = GgmlMath.F16ToF32(*(ushort*)(b + 2));
            uint qh = Unsafe.ReadUnaligned<uint>(b + 4);
            for (int j = 0; j < qk / 2; j++)
            {
                int xh0 = (int)(((qh >> (j + 0)) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                byte q = b[8 + j];
                y[(long)i * qk + j] = ((q & 0x0F) | xh0) * d + m;
                y[(long)i * qk + j + qk / 2] = ((q >> 4) | xh1) * d + m;
            }
        }
    }

    public static void Q8_0(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 34;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            for (int j = 0; j < qk; j++)
                y[(long)i * qk + j] = *(sbyte*)(b + 2 + j) * d;
        }
    }

    public static void Q8_1(byte* x, float* y, long k)
    {
        throw new NotImplementedException("Q8_1 dequantize not yet ported");
    }

    // ---- Q4_K (block 144 B, qk 256) -----------------------------------------------

    public static void Q4_K(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 144;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            float min = GgmlMath.F16ToF32(*(ushort*)(b + 2));
            byte* scales = b + 4;
            byte* q = b + 16;
            int idx = 0;
            for (int j = 0; j < qk; j += 64)
            {
                GetScaleMinK4(idx + 0, scales, out byte sc0, out byte m0);
                GetScaleMinK4(idx + 1, scales, out byte sc1, out byte m1);
                float d1 = d * sc0, m1v = min * m0;
                float d2 = d * sc1, m2v = min * m1;
                for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1v;
                for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4) - m2v;
                q += 32; idx += 2;
            }
        }
    }

    private static void GetScaleMinK4(int j, byte* q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j - 4] >> 2) << 4));
        }
    }

    // ---- Q6_K (block 210 B, qk 256) ------------------------------------------------

    public static void Q6_K(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 210;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)(b + 208));
            byte* ql = b;
            byte* qh = b + 128;
            sbyte* sc = (sbyte*)(b + 192);
            for (int n = 0; n < qk; n += 128)
            {
                for (int l = 0; l < 32; l++)
                {
                    int si = l / 16;
                    int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * sc[si + 0] * q1;
                    y[l + 32] = d * sc[si + 2] * q2;
                    y[l + 64] = d * sc[si + 4] * q3;
                    y[l + 96] = d * sc[si + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    }

    // ---- Shared helpers (from ggml-impl.h / the GGML lookups) ------------------------

    private static readonly int[] Pow3 = { 1, 3, 9, 27, 81, 243 };
    private const float Iq1sDelta = 0.125f;

    private static uint Le32(byte* p) => (uint)(p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24);
    private static ushort Le16(byte* p) => (ushort)(p[0] | p[1] << 8);
    private static byte G8(ulong v, int j) => (byte)((v >> (8 * j)) & 0xFF);
    private static byte G8(uint v, int j) => (byte)((v >> (8 * j)) & 0xFF);

    // ggml_e8m0_to_fp32_half: 2^(x-128), with x<2 as a denormal float.
    private static float E8M0Half(byte x)
    {
        uint bits = x < 2 ? 0x00200000u << x : (uint)(x - 1) << 23;
        return BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);
    }

    // ggml_ue4m3_to_fp32: unsigned E4M3 scale (bias 7), halved to match the FP4 value convention.
    private static float Ue4M3(byte x)
    {
        if (x == 0 || x == 0x7F) return 0.0f;
        int exp = (x >> 3) & 0xF;
        int man = x & 0x7;
        float raw = exp == 0 ? MathF.Pow(2f, -9f) * man : MathF.Pow(2f, (float)(exp - 7)) * (1.0f + man / 8.0f);
        return raw * 0.5f;
    }

    // ---- K-quants (super-block 256) --------------------------------------------------

    public static void Q2_K(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 84;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)(b + 80)), min = GgmlMath.F16ToF32(*(ushort*)(b + 82));
            byte* qs = b + 16;
            byte* scales = b;
            int si = 0;
            for (int n = 0; n < qk; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    byte s = scales[si++];
                    float dl = d * (s & 0xF), ml = min * (s >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * ((qs[l] >> shift) & 3) - ml;
                    s = scales[si++];
                    dl = d * (s & 0xF); ml = min * (s >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * ((qs[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
                qs += 32;
            }
        }
    }

    public static void Q3_K(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 110;
        const uint kmask1 = 0x03030303, kmask2 = 0x0F0F0F0F;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float dAll = GgmlMath.F16ToF32(*(ushort*)(b + 108));
            byte* qs = b + 32;
            byte* hm = b;
            // unpack the 12-byte 6-bit scales into 16 byte-aligned scales
            uint a0 = Le32(b + 96), a1 = Le32(b + 100), tmp = Le32(b + 104);
            uint a2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            uint a3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            a0 = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
            a1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
            byte[] sb = { (byte)a0, (byte)(a0 >> 8), (byte)(a0 >> 16), (byte)(a0 >> 24),
                          (byte)a1, (byte)(a1 >> 8), (byte)(a1 >> 16), (byte)(a1 >> 24),
                          (byte)a2, (byte)(a2 >> 8), (byte)(a2 >> 16), (byte)(a2 >> 24),
                          (byte)a3, (byte)(a3 >> 8), (byte)(a3 >> 16), (byte)(a3 >> 24) };
            int si = 0;
            for (int n = 0; n < qk; n += 128)
            {
                int shift = 0;
                int m = 1;
                for (int j = 0; j < 4; j++)
                {
                    float dl = dAll * (sb[si++] - 32);
                    for (int l = 0; l < 16; l++) *y++ = dl * (((qs[l] >> shift) & 3) - ((hm[l] & m) != 0 ? 0 : 4));
                    dl = dAll * (sb[si++] - 32);
                    for (int l = 0; l < 16; l++) *y++ = dl * (((qs[l + 16] >> shift) & 3) - ((hm[l + 16] & m) != 0 ? 0 : 4));
                    shift += 2;
                    m <<= 1;
                }
                qs += 32;
                hm += 4;
            }
        }
    }

    public static void Q5_K(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 176;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b), min = GgmlMath.F16ToF32(*(ushort*)(b + 2));
            byte* qs = b + 48;
            byte* qh = b + 16;
            byte* scales = b + 4;
            int si = 0;
            int u1 = 1, u2 = 2;
            for (int n = 0; n < qk; n += 64)
            {
                GetScaleMinK4(si + 0, scales, out byte sc, out byte m);
                float d1 = d * sc, m1 = min * m;
                GetScaleMinK4(si + 1, scales, out sc, out m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * ((qs[l] & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * ((qs[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) - m2;
                qs += 32;
                si += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    public static void Q8_K(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 292;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = *(float*)b;
            byte* qs = b + 4;
            for (int j = 0; j < qk; j++) *y++ = d * *(sbyte*)(qs + j);
        }
    }

    // ---- Ternary quants --------------------------------------------------------------

    public static void TQ1_0(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 54;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)(b + 52));
            byte* qs = b;
            byte* qh = b + 48;
            for (int n = 0; n < 5; n++)
                for (int m = 0; m < 32; m++)
                {
                    int q = qs[m] * Pow3[n];
                    *y++ = ((int)(((uint)q * 3) >> 8) - 1) * d;
                }
            for (int n = 0; n < 5; n++)
                for (int m = 0; m < 16; m++)
                {
                    int q = qs[32 + m] * Pow3[n];
                    *y++ = ((int)(((uint)q * 3) >> 8) - 1) * d;
                }
            for (int n = 0; n < 4; n++)
                for (int m = 0; m < 4; m++)
                {
                    int q = qh[m] * Pow3[n];
                    *y++ = ((int)(((uint)q * 3) >> 8) - 1) * d;
                }
        }
    }

    public static void TQ2_0(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 66;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)(b + 64));
            byte* qs = b;
            for (int j = 0; j < 64; j += 32)
                for (int l = 0; l < 4; l++)
                    for (int m = 0; m < 32; m++)
                        *y++ = (((qs[j + m] >> (l * 2)) & 3) - 1) * d;
        }
    }

    // ---- IQ (importance-quantized) types, via the GGML grid codebooks ----------------

    public static void IQ2_XXS(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 66;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                uint w0 = Le32(qs + 8 * ib32);
                uint w1 = Le32(qs + 8 * ib32 + 4);
                float db = d * (0.5f + (w1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++)
                {
                    int idx = (int)((w0 >> (8 * l)) & 0xFF);
                    int signs = GgmlDequantTables.KSignsIq2xs[(int)(w1 >> (7 * l)) & 127];
                    ulong gr = GgmlDequantTables.Iq2xxsGrid[idx];
                    int off = ib32 * 32 + l * 8;
                    for (int j = 0; j < 8; j++)
                        y[(long)i * qk + off + j] = db * G8(gr, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j]) != 0 ? -1f : 1f);
                }
            }
        }
    }

    public static void IQ2_XS(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 74;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            byte* sc = b + 66;
            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                float db0 = d * (0.5f + (sc[ib32] & 0xF)) * 0.25f;
                float db1 = d * (0.5f + (sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++)
                {
                    int code = *(ushort*)(qs + 2 * (4 * ib32 + l));
                    int signs = GgmlDequantTables.KSignsIq2xs[code >> 9];
                    ulong gr = GgmlDequantTables.Iq2xsGrid[code & 511];
                    float db = l < 2 ? db0 : db1;
                    int off = ib32 * 32 + l * 8;
                    for (int j = 0; j < 8; j++)
                        y[(long)i * qk + off + j] = db * G8(gr, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j]) != 0 ? -1f : 1f);
                }
            }
        }
    }

    public static void IQ2_S(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 82;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            byte* qh = b + 66;
            byte* sg = b + 34;
            byte* sc = b + 74;
            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                float db0 = d * (0.5f + (sc[ib32] & 0xF)) * 0.25f;
                float db1 = d * (0.5f + (sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++)
                {
                    int gidx = qs[4 * ib32 + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                    int signs = sg[4 * ib32 + l];
                    ulong gr = GgmlDequantTables.Iq2sGrid[gidx];
                    float db = l < 2 ? db0 : db1;
                    int off = ib32 * 32 + l * 8;
                    for (int j = 0; j < 8; j++)
                        y[(long)i * qk + off + j] = db * G8(gr, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j]) != 0 ? -1f : 1f);
                }
            }
        }
    }

    public static void IQ3_XXS(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 98;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            byte* ss = b + 66;
            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                uint aux = Le32(ss + 4 * ib32);
                float db = d * (0.5f + (aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++)
                {
                    int signs = GgmlDequantTables.KSignsIq2xs[(int)(aux >> (7 * l)) & 127];
                    uint g1 = GgmlDequantTables.Iq3xxsGrid[qs[8 * ib32 + 2 * l] & 0xFF];
                    uint g2 = GgmlDequantTables.Iq3xxsGrid[qs[8 * ib32 + 2 * l + 1] & 0xFF];
                    int off = ib32 * 32 + l * 8;
                    for (int j = 0; j < 4; j++)
                    {
                        y[(long)i * qk + off + j] = db * G8(g1, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j]) != 0 ? -1f : 1f);
                        y[(long)i * qk + off + 4 + j] = db * G8(g2, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j + 4]) != 0 ? -1f : 1f);
                    }
                }
            }
        }
    }

    public static void IQ3_S(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 110;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            byte* qh = b + 66;
            byte* sig = b + 74;
            byte* sc = b + 106;
            for (int ib32 = 0; ib32 < 8; ib32 += 2)
            {
                float db1 = d * (1 + 2 * (sc[ib32 / 2] & 0xF));
                float db2 = d * (1 + 2 * (sc[ib32 / 2] >> 4));
                int elb = (ib32 / 2) * 64;
                for (int l = 0; l < 4; l++)
                {
                    int g1 = qs[8 * ib32 + 2 * l] | ((qh[ib32] << (8 - 2 * l)) & 256);
                    int g2 = qs[8 * ib32 + 2 * l + 1] | ((qh[ib32] << (7 - 2 * l)) & 256);
                    int signs = sig[4 * ib32 + l];
                    uint a = GgmlDequantTables.Iq3sGrid[g1];
                    uint b2 = GgmlDequantTables.Iq3sGrid[g2];
                    int e = elb + l * 8;
                    for (int j = 0; j < 4; j++)
                    {
                        y[(long)i * qk + e + j] = db1 * G8(a, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j]) != 0 ? -1f : 1f);
                        y[(long)i * qk + e + 4 + j] = db1 * G8(b2, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j + 4]) != 0 ? -1f : 1f);
                    }
                }
                for (int l = 0; l < 4; l++)
                {
                    int g1 = qs[8 * ib32 + 8 + 2 * l] | ((qh[ib32 + 1] << (8 - 2 * l)) & 256);
                    int g2 = qs[8 * ib32 + 8 + 2 * l + 1] | ((qh[ib32 + 1] << (7 - 2 * l)) & 256);
                    int signs = sig[4 * ib32 + 4 + l];
                    uint a = GgmlDequantTables.Iq3sGrid[g1];
                    uint b2 = GgmlDequantTables.Iq3sGrid[g2];
                    int e = elb + 32 + l * 8;
                    for (int j = 0; j < 4; j++)
                    {
                        y[(long)i * qk + e + j] = db2 * G8(a, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j]) != 0 ? -1f : 1f);
                        y[(long)i * qk + e + 4 + j] = db2 * G8(b2, j) * ((signs & GgmlDequantTables.KMaskIq2xs[j + 4]) != 0 ? -1f : 1f);
                    }
                }
            }
        }
    }

    public static void IQ1_S(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 50;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            ushort* qh = (ushort*)(b + 34);
            for (int ib = 0; ib < 8; ib++)
            {
                ushort q = qh[ib];
                float dl = d * (2 * ((q >> 12) & 7) + 1);
                float delta = (q & 0x8000) != 0 ? -Iq1sDelta : Iq1sDelta;
                for (int l = 0; l < 4; l++)
                {
                    int idx = qs[4 * ib + l] | (((q >> (3 * l)) & 7) << 8);
                    ulong gr = GgmlDequantTables.Iq1sGrid[idx];
                    int off = ib * 32 + l * 8;
                    for (int j = 0; j < 8; j++)
                        y[(long)i * qk + off + j] = dl * ((sbyte)G8(gr, j) + delta);
                }
            }
        }
    }

    public static void IQ1_M(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 56;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            ushort[] sc = { Le16(b + 48), Le16(b + 50), Le16(b + 52), Le16(b + 54) };
            ushort su = (ushort)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
            float d = GgmlMath.F16ToF32(su);
            byte* qs = b;
            byte* qh = b + 32;
            for (int ib = 0; ib < 8; ib++)
            {
                ushort S = sc[ib / 2];
                float dl1 = d * (2 * ((S >> (6 * (ib % 2) + 0)) & 7) + 1);
                float dl2 = d * (2 * ((S >> (6 * (ib % 2) + 3)) & 7) + 1);
                int idx0 = qs[4 * ib] | ((qh[2 * ib] << 8) & 0x700);
                int idx1 = qs[4 * ib + 1] | ((qh[2 * ib] << 4) & 0x700);
                int idx2 = qs[4 * ib + 2] | ((qh[2 * ib + 1] << 8) & 0x700);
                int idx3 = qs[4 * ib + 3] | ((qh[2 * ib + 1] << 4) & 0x700);
                float dl0 = (qh[2 * ib] & 0x08) != 0 ? -Iq1sDelta : Iq1sDelta;
                float dl1d = (qh[2 * ib] & 0x80) != 0 ? -Iq1sDelta : Iq1sDelta;
                float dl2d = (qh[2 * ib + 1] & 0x08) != 0 ? -Iq1sDelta : Iq1sDelta;
                float dl3d = (qh[2 * ib + 1] & 0x80) != 0 ? -Iq1sDelta : Iq1sDelta;
                int[] idx = { idx0, idx1, idx2, idx3 };
                float[] delta = { dl0, dl1d, dl2d, dl3d };
                for (int l = 0; l < 4; l++)
                {
                    float s = l < 2 ? dl1 : dl2;
                    ulong gr = GgmlDequantTables.Iq1sGrid[idx[l]];
                    int off = ib * 32 + l * 8;
                    for (int j = 0; j < 8; j++)
                        y[(long)i * qk + off + j] = s * ((sbyte)G8(gr, j) + delta[l]);
                }
            }
        }
    }

    public static void IQ4_NL(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 18;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            byte* qs = b + 2;
            for (int j = 0; j < qk / 2; j++)
            {
                y[(long)i * qk + j] = d * GgmlDequantTables.KValuesIq4nl[qs[j] & 0xF];
                y[(long)i * qk + j + qk / 2] = d * GgmlDequantTables.KValuesIq4nl[qs[j] >> 4];
            }
        }
    }

    public static void IQ4_XS(byte* x, float* y, long k)
    {
        const int qk = 256, bsz = 136;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = GgmlMath.F16ToF32(*(ushort*)b);
            ushort sh = Le16(b + 2);
            byte* sl = b + 4;
            byte* qs = b + 8;
            for (int ib = 0; ib < 8; ib++)
            {
                int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++)
                {
                    y[(long)i * qk + ib * 32 + j] = dl * GgmlDequantTables.KValuesIq4nl[qs[16 * ib + j] & 0xF];
                    y[(long)i * qk + ib * 32 + j + 16] = dl * GgmlDequantTables.KValuesIq4nl[qs[16 * ib + j] >> 4];
                }
            }
        }
    }

    // ---- Microscaling formats --------------------------------------------------------

    public static void MXFP4(byte* x, float* y, long k)
    {
        const int qk = 32, bsz = 17;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            float d = E8M0Half(b[0]);
            byte* qs = b + 1;
            for (int j = 0; j < qk / 2; j++)
            {
                int v0 = GgmlDequantTables.KValuesFp4[qs[j] & 0xF];
                int v1 = GgmlDequantTables.KValuesFp4[qs[j] >> 4];
                y[(long)i * qk + j] = v0 * d;
                y[(long)i * qk + j + qk / 2] = v1 * d;
            }
        }
    }

    public static void NVFP4(byte* x, float* y, long k)
    {
        const int qk = 64, sub = 16, nsub = 4, bsz = 36;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            byte* b = x + (long)i * bsz;
            byte* darr = b;
            byte* qs = b + 4;
            for (int s = 0; s < nsub; s++)
            {
                float d = Ue4M3(darr[s]);
                for (int j = 0; j < sub / 2; j++)
                {
                    int idx = s * (sub / 2) + j;
                    int v0 = GgmlDequantTables.KValuesFp4[qs[idx] & 0xF];
                    int v1 = GgmlDequantTables.KValuesFp4[qs[idx] >> 4];
                    y[(long)i * qk + s * sub + j] = v0 * d;
                    y[(long)i * qk + s * sub + j + sub / 2] = v1 * d;
                }
            }
        }
    }
}