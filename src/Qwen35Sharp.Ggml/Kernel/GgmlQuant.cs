using System.Runtime.CompilerServices;

namespace Flygon.Ggml.Kernel;

/// <summary>
/// Quantize (from_float) row kernels for the standard block types, ported from
/// <c>ggml-quants.c</c> reference implementations. x points at the source floats,
/// y receives the quantized block. k is the number of elements (must be multiple of block size).
/// </summary>
public static unsafe class GgmlQuant
{
    // ---- non-K types ----------------------------------------------------------

    /// <summary>Q1_0: 1-bit quantization (sign only), block size 128, 18 bytes/block.</summary>
    public static void Q1_0(float* x, byte* y, long k)
    {
        const int qk = 128;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float sumAbs = 0f;
            for (int j = 0; j < qk; j++)
                sumAbs += Math.Abs(x[i * qk + j]);
            float d = sumAbs / qk;

            // delta as fp16
            *(ushort*)(y + i * 18) = GgmlMath.F32ToF16(d);

            // Clear all bits first
            for (int j = 0; j < qk / 8; j++)
                y[i * 18 + 2 + j] = 0;

            // Store sign bits
            for (int j = 0; j < qk; j++)
            {
                if (x[i * qk + j] >= 0f)
                {
                    int bitIndex = j;
                    int byteIndex = bitIndex / 8;
                    int bitOffset = bitIndex % 8;
                    y[i * 18 + 2 + byteIndex] |= (byte)(1 << bitOffset);
                }
            }
        }
    }

    /// <summary>Q4_0: 4-bit quantization, block size 32, 18 bytes/block.</summary>
    public static void Q4_0(float* x, byte* y, long k)
    {
        const int qk = 32;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float amax = 0f, max = 0f;
            for (int j = 0; j < qk; j++)
            {
                float v = x[i * qk + j];
                float av = Math.Abs(v);
                if (amax < av) { amax = av; max = v; }
            }

            float d = max / -8f;
            float id = d != 0f ? 1f / d : 0f;

            *(ushort*)(y + i * 18) = GgmlMath.F32ToF16(d);

            for (int j = 0; j < qk / 2; j++)
            {
                float x0 = x[i * qk + j] * id;
                float x1 = x[i * qk + qk / 2 + j] * id;
                byte xi0 = (byte)Math.Min(15, (int)(x0 + 8.5f));
                byte xi1 = (byte)Math.Min(15, (int)(x1 + 8.5f));
                y[i * 18 + 2 + j] = (byte)(xi0 | (xi1 << 4));
            }
        }
    }

    /// <summary>Q4_1: 4-bit quantization with min, block size 32, 20 bytes/block.</summary>
    public static void Q4_1(float* x, byte* y, long k)
    {
        const int qk = 32;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float min = float.MaxValue, max = float.MinValue;
            for (int j = 0; j < qk; j++)
            {
                float v = x[i * qk + j];
                if (v < min) min = v;
                if (v > max) max = v;
            }

            float d = (max - min) / 15f;
            float id = d != 0f ? 1f / d : 0f;

            *(ushort*)(y + i * 20) = GgmlMath.F32ToF16(d);
            *(ushort*)(y + i * 20 + 2) = GgmlMath.F32ToF16(min);

            for (int j = 0; j < qk / 2; j++)
            {
                float x0 = (x[i * qk + j] - min) * id;
                float x1 = (x[i * qk + qk / 2 + j] - min) * id;
                byte xi0 = (byte)Math.Min(15, (int)(x0 + 0.5f));
                byte xi1 = (byte)Math.Min(15, (int)(x1 + 0.5f));
                y[i * 20 + 4 + j] = (byte)(xi0 | (xi1 << 4));
            }
        }
    }

    /// <summary>Q5_0: 5-bit quantization, block size 32, 22 bytes/block.</summary>
    public static void Q5_0(float* x, byte* y, long k)
    {
        const int qk = 32;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float amax = 0f, max = 0f;
            for (int j = 0; j < qk; j++)
            {
                float v = x[i * qk + j];
                float av = Math.Abs(v);
                if (amax < av) { amax = av; max = v; }
            }

            float d = max / -16f;
            float id = d != 0f ? 1f / d : 0f;

            *(ushort*)(y + i * 22) = GgmlMath.F32ToF16(d);

            uint qh = 0u;
            for (int j = 0; j < qk / 2; j++)
            {
                float x0 = x[i * qk + j] * id;
                float x1 = x[i * qk + qk / 2 + j] * id;
                byte xi0 = (byte)Math.Min(31, (int)(x0 + 16.5f));
                byte xi1 = (byte)Math.Min(31, (int)(x1 + 16.5f));

                y[i * 22 + 2 + j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));

                qh |= ((uint)(xi0 & 0x10) >> 4) << (j + 0);
                qh |= ((uint)(xi1 & 0x10) >> 4) << (j + qk / 2);
            }
            // Write qh as 4 bytes (little-endian)
            y[i * 22 + 18] = (byte)qh;
            y[i * 22 + 19] = (byte)(qh >> 8);
            y[i * 22 + 20] = (byte)(qh >> 16);
            y[i * 22 + 21] = (byte)(qh >> 24);
        }
    }

    /// <summary>Q5_1: 5-bit quantization with min, block size 32, 24 bytes/block.</summary>
    public static void Q5_1(float* x, byte* y, long k)
    {
        const int qk = 32;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float min = float.MaxValue, max = float.MinValue;
            for (int j = 0; j < qk; j++)
            {
                float v = x[i * qk + j];
                if (v < min) min = v;
                if (v > max) max = v;
            }

            float d = (max - min) / 31f;
            float id = d != 0f ? 1f / d : 0f;

            *(ushort*)(y + i * 24) = GgmlMath.F32ToF16(d);
            *(ushort*)(y + i * 24 + 2) = GgmlMath.F32ToF16(min);

            uint qh = 0u;
            for (int j = 0; j < qk / 2; j++)
            {
                float x0 = (x[i * qk + j] - min) * id;
                float x1 = (x[i * qk + qk / 2 + j] - min) * id;
                byte xi0 = (byte)(x0 + 0.5f);
                byte xi1 = (byte)(x1 + 0.5f);

                y[i * 24 + 4 + j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));

                qh |= ((uint)(xi0 & 0x10) >> 4) << (j + 0);
                qh |= ((uint)(xi1 & 0x10) >> 4) << (j + qk / 2);
            }
            y[i * 24 + 20] = (byte)qh;
            y[i * 24 + 21] = (byte)(qh >> 8);
            y[i * 24 + 22] = (byte)(qh >> 16);
            y[i * 24 + 23] = (byte)(qh >> 24);
        }
    }

    /// <summary>Q8_0: 8-bit quantization, block size 32, 34 bytes/block.</summary>
    public static void Q8_0(float* x, byte* y, long k)
    {
        const int qk = 32;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float amax = 0f;
            for (int j = 0; j < qk; j++)
            {
                float v = Math.Abs(x[i * qk + j]);
                if (amax < v) amax = v;
            }

            float d = amax / 127f;
            float id = d != 0f ? 1f / d : 0f;

            *(ushort*)(y + i * 34) = GgmlMath.F32ToF16(d);

            for (int j = 0; j < qk; j++)
            {
                float x0 = x[i * qk + j] * id;
                y[i * 34 + 2 + j] = (byte)(Math.Round(x0) + 128);
            }
        }
    }

    /// <summary>Q8_1: 8-bit quantization with sum, block size 32, 36 bytes/block.</summary>
    public static void Q8_1(float* x, byte* y, long k)
    {
        const int qk = 32;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            float amax = 0f;
            for (int j = 0; j < qk; j++)
            {
                float v = Math.Abs(x[i * qk + j]);
                if (amax < v) amax = v;
            }

            float d = amax / 127f;
            float id = d != 0f ? 1f / d : 0f;

            *(ushort*)(y + i * 36) = GgmlMath.F32ToF16(d);

            int sum = 0;
            for (int j = 0; j < qk / 2; j++)
            {
                float v0 = x[i * qk + j] * id;
                float v1 = x[i * qk + qk / 2 + j] * id;
                byte q0 = (byte)(Math.Round(v0) + 128);
                byte q1 = (byte)(Math.Round(v1) + 128);
                y[i * 36 + 2 + j] = q0;
                y[i * 36 + 2 + qk / 2 + j] = q1;
                sum += q0 - 128;
                sum += q1 - 128;
            }
            *(ushort*)(y + i * 36 + 34) = GgmlMath.F32ToF16(sum * d);
        }
    }

    // ---- K-quants (super-block, 256 elements) ---------------------------------

    // ggml's nearest_int: round-to-nearest via the float bias trick (matches C exactly).
    private static int NearestInt(float fval)
    {
        float val = fval + 12582912f;
        int i = BitConverter.ToInt32(BitConverter.GetBytes(val));
        return (i & 0x007fffff) - 0x00400000;
    }

    // ggml_fp32_to_ue4m3 / ggml_ue4m3_to_fp32 (UE4M3 per-group FP4 scales).
    private static byte Fp32ToUe4M3(float x)
    {
        if (!(x > 0f)) return 0;
        if (x > 448f) x = 448f;
        int i = BitConverter.ToInt32(BitConverter.GetBytes(x));
        uint bits = (uint)i;
        int fp32_exp = ((int)(bits >> 23) & 0xFF) - 127;
        int fp32_man = (int)(bits >> 20) & 0x7;
        int ue4m3_exp = fp32_exp + 7;
        if (ue4m3_exp <= 0)
        {
            int man = (int)(x * 512f + 0.5f);
            if (man > 7) man = 7;
            if (man < 1) return 0;
            return (byte)man;
        }
        if (ue4m3_exp >= 15) return 0x7E;
        int roundBit = (int)(bits >> 19) & 1;
        int ue4m3_man = fp32_man + roundBit;
        if (ue4m3_man > 7) { ue4m3_man = 0; ue4m3_exp++; if (ue4m3_exp >= 15) return 0x7E; }
        return (byte)((ue4m3_exp << 3) | ue4m3_man);
    }

    private static float Ue4M3ToFloat(byte x)
    {
        if (x == 0 || x == 0x7F) return 0f;
        int exp = (x >> 3) & 0xF;
        int man = x & 0x7;
        float raw = exp == 0 ? MathF.Pow(2f, -9f) * man : MathF.Pow(2f, (float)(exp - 7)) * (1f + man / 8f);
        return raw * 0.5f;
    }

    // best_index_mxfp4: nearest E2M1 (doubled) code to x, scaled by the E8M0 scale e.
    private static byte BestIndexMxfp4(float x, float e)
    {
        int bestIndex = 0;
        float bestErr = Math.Abs(GgmlDequantTables.KValuesFp4[0] * e - x);
        for (int i = 1; i < 16; i++)
        {
            float err = Math.Abs(GgmlDequantTables.KValuesFp4[i] * e - x);
            if (err < bestErr) { bestIndex = i; bestErr = err; }
        }
        return (byte)bestIndex;
    }

    private static int[] KValuesIq4nl = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

    private static int BestIndexIq4nl(float[] mid, float x)
    {
        int l = 15;
        for (int k = 0; k < 15; k++) if (x < mid[k]) l--;
        return l;
    }

    // ggml make_qkx2_quants: fit an L array of n values (0..nmax) to x with per-value weight.
    private static float MakeQkx2Quants(int n, int nmax, float* x, float* weights, byte* L, out float theMin,
        byte* Laux, float rmin, float rdelta, int nstep, bool useMad)
    {
        float min = x[0], max = x[0];
        float sumW = weights[0], sumX = sumW * x[0];
        for (int i = 1; i < n; i++)
        {
            if (x[i] < min) min = x[i];
            if (x[i] > max) max = x[i];
            float w = weights[i];
            sumW += w;
            sumX += w * x[i];
        }
        if (min > 0f) min = 0f;
        if (max == min)
        {
            for (int i = 0; i < n; i++) L[i] = 0;
            theMin = -min;
            return 0f;
        }
        float iscale = nmax / (max - min);
        float scale = 1f / iscale;
        float bestError = 0f;
        for (int i = 0; i < n; i++)
        {
            int l = NearestInt(iscale * (x[i] - min));
            L[i] = (byte)Math.Max(0, Math.Min(nmax, l));
            float diff = scale * L[i] + min - x[i];
            diff = useMad ? Math.Abs(diff) : diff * diff;
            bestError += weights[i] * diff;
        }
        if (nstep < 1)
        {
            theMin = -min;
            return scale;
        }
        for (int istep = 0; istep <= nstep; istep++)
        {
            iscale = (rmin + rdelta * istep + nmax) / (max - min);
            float sumL = 0, sumL2 = 0, sumXL = 0;
            for (int i = 0; i < n; i++)
            {
                int l = NearestInt(iscale * (x[i] - min));
                l = Math.Max(0, Math.Min(nmax, l));
                Laux[i] = (byte)l;
                float w = weights[i];
                sumL += w * l;
                sumL2 += w * l * l;
                sumXL += w * l * x[i];
            }
            float D = sumW * sumL2 - sumL * sumL;
            if (D > 0)
            {
                float thisScale = (sumW * sumXL - sumX * sumL) / D;
                float thisMin = (sumL2 * sumX - sumL * sumXL) / D;
                if (thisMin > 0f) { thisMin = 0f; thisScale = sumXL / sumL2; }
                float curError = 0f;
                for (int i = 0; i < n; i++)
                {
                    float diff = thisScale * Laux[i] + thisMin - x[i];
                    diff = useMad ? Math.Abs(diff) : diff * diff;
                    curError += weights[i] * diff;
                }
                if (curError < bestError)
                {
                    for (int i = 0; i < n; i++) L[i] = Laux[i];
                    bestError = curError;
                    scale = thisScale;
                    min = thisMin;
                }
            }
        }
        theMin = -min;
        return scale;
    }

    // ggml make_q3_quants (rmse): fit signed nmax-scale quants to a group of n values.
    private static float MakeQ3Quants(int n, int nmax, float* x, sbyte* L, bool doRmse)
    {
        float max = 0f, amax = 0f;
        for (int i = 0; i < n; i++)
        {
            float ax = Math.Abs(x[i]);
            if (ax > amax) { amax = ax; max = x[i]; }
        }
        if (amax < 1e-15f)
        {
            for (int i = 0; i < n; i++) L[i] = 0;
            return 0f;
        }
        float iscale = -nmax / max;
        if (doRmse)
        {
            float sumLx = 0, sumL2 = 0;
            for (int i = 0; i < n; i++)
            {
                int l = NearestInt(iscale * x[i]);
                l = Math.Max(-nmax, Math.Min(nmax - 1, l));
                L[i] = (sbyte)l;
                float w = x[i] * x[i];
                sumLx += w * x[i] * l;
                sumL2 += w * l * l;
            }
            for (int itry = 0; itry < 5; itry++)
            {
                int nChanged = 0;
                for (int i = 0; i < n; i++)
                {
                    float w = x[i] * x[i];
                    float slx = sumLx - w * x[i] * L[i];
                    if (slx > 0f)
                    {
                        float sl2 = sumL2 - w * L[i] * L[i];
                        int newL = NearestInt(x[i] * sl2 / slx);
                        newL = Math.Max(-nmax, Math.Min(nmax - 1, newL));
                        if (newL != L[i])
                        {
                            slx += w * x[i] * newL;
                            sl2 += w * newL * newL;
                            if (sl2 > 0f && slx * slx * sumL2 > sumLx * sumLx * sl2)
                            {
                                L[i] = (sbyte)newL;
                                sumLx = slx;
                                sumL2 = sl2;
                                nChanged++;
                            }
                        }
                    }
                }
                if (nChanged == 0) break;
            }
            for (int i = 0; i < n; i++) L[i] = (sbyte)(L[i] + nmax);
            return sumL2 > 0f ? sumLx / sumL2 : 0f;
        }
        for (int i = 0; i < n; i++)
        {
            int l = NearestInt(iscale * x[i]);
            l = Math.Max(-nmax, Math.Min(nmax - 1, l));
            L[i] = (sbyte)(l + nmax);
        }
        return 1f / iscale;
    }

    // ggml make_qkx3_quants: same shape as make_qkx2_quants with optional squared weights.
    private static float MakeQkx3Quants(int n, int nmax, float* x, float* weights, byte* L, out float theMin,
        byte* Laux, float rmin, float rdelta, int nstep, bool useMad)
    {
        float min = x[0], max = x[0];
        float sumW = weights != null ? weights[0] : x[0] * x[0];
        float sumX = sumW * x[0];
        for (int i = 1; i < n; i++)
        {
            if (x[i] < min) min = x[i];
            if (x[i] > max) max = x[i];
            float w = weights != null ? weights[i] : x[i] * x[i];
            sumW += w;
            sumX += w * x[i];
        }
        if (min > 0f) min = 0f;
        if (max <= min)
        {
            for (int i = 0; i < n; i++) L[i] = 0;
            theMin = -min;
            return 0f;
        }
        float iscale = nmax / (max - min);
        float scale = 1f / iscale;
        float bestMad = 0f;
        for (int i = 0; i < n; i++)
        {
            int l = NearestInt(iscale * (x[i] - min));
            L[i] = (byte)Math.Max(0, Math.Min(nmax, l));
            float diff = scale * L[i] + min - x[i];
            diff = useMad ? Math.Abs(diff) : diff * diff;
            bestMad += (weights != null ? weights[i] : x[i] * x[i]) * diff;
        }
        if (nstep < 1)
        {
            theMin = -min;
            return scale;
        }
        for (int istep = 0; istep <= nstep; istep++)
        {
            iscale = (rmin + rdelta * istep + nmax) / (max - min);
            float sumL = 0, sumL2 = 0, sumXL = 0;
            for (int i = 0; i < n; i++)
            {
                float v = iscale * (x[i] - min);
                int l = v > 0 ? NearestInt(Math.Min(v, nmax)) : 0;
                Laux[i] = (byte)l;
                float w = weights != null ? weights[i] : x[i] * x[i];
                sumL += w * l;
                sumL2 += w * l * l;
                sumXL += w * l * x[i];
            }
            float D = sumW * sumL2 - sumL * sumL;
            if (D > 0)
            {
                float thisScale = (sumW * sumXL - sumX * sumL) / D;
                float thisMin = (sumL2 * sumX - sumL * sumXL) / D;
                if (thisMin > 0f) { thisMin = 0f; thisScale = sumXL / sumL2; }
                float mad = 0f;
                for (int i = 0; i < n; i++)
                {
                    float diff = thisScale * Laux[i] + thisMin - x[i];
                    diff = useMad ? Math.Abs(diff) : diff * diff;
                    mad += (weights != null ? weights[i] : x[i] * x[i]) * diff;
                }
                if (mad < bestMad)
                {
                    for (int i = 0; i < n; i++) L[i] = Laux[i];
                    bestMad = mad;
                    scale = thisScale;
                    min = thisMin;
                }
            }
        }
        theMin = -min;
        return scale;
    }

    // ggml make_qx_quants (used by q6_K): signed nmax-scale quant of a group.
    private static float MakeQxQuants(int n, int nmax, float* x, sbyte* L, int rmseType)
    {
        float max = 0f, amax = 0f;
        for (int i = 0; i < n; i++)
        {
            float ax = Math.Abs(x[i]);
            if (ax > amax) { amax = ax; max = x[i]; }
        }
        if (amax < 1e-15f)
        {
            for (int i = 0; i < n; i++) L[i] = 0;
            return 0f;
        }
        float iscale = -nmax / max;
        if (rmseType == 0)
        {
            for (int i = 0; i < n; i++)
            {
                int l = NearestInt(iscale * x[i]);
                L[i] = (sbyte)(nmax + Math.Max(-nmax, Math.Min(nmax - 1, l)));
            }
            return 1f / iscale;
        }
        bool returnEarly = false;
        if (rmseType < 0) { rmseType = -rmseType; returnEarly = true; }
        float sumLx = 0, sumL2 = 0;
        for (int i = 0; i < n; i++)
        {
            int l = NearestInt(iscale * x[i]);
            l = Math.Max(-nmax, Math.Min(nmax - 1, l));
            L[i] = (sbyte)(l + nmax);
            float w = rmseType == 1 ? x[i] * x[i] : rmseType == 2 ? 1f : rmseType == 3 ? Math.Abs(x[i]) : MathF.Sqrt(Math.Abs(x[i]));
            sumLx += w * x[i] * l;
            sumL2 += w * l * l;
        }
        float scale = sumL2 != 0 ? sumLx / sumL2 : 0f;
        if (returnEarly) return sumL2 > 0 ? 0.5f * (scale + 1f / iscale) : 1f / iscale;
        float best = scale * sumLx;
        for (int istep = -9; istep <= 9; istep++)
        {
            if (istep == 0) continue;
            iscale = -(nmax + 0.1f * istep) / max;
            sumLx = sumL2 = 0;
            for (int i = 0; i < n; i++)
            {
                int l = NearestInt(iscale * x[i]);
                l = Math.Max(-nmax, Math.Min(nmax - 1, l));
                float w = rmseType == 1 ? x[i] * x[i] : rmseType == 2 ? 1f : rmseType == 3 ? Math.Abs(x[i]) : MathF.Sqrt(Math.Abs(x[i]));
                sumLx += w * x[i] * l;
                sumL2 += w * l * l;
            }
            if (sumL2 > 0 && sumLx * sumLx > best * sumL2)
            {
                for (int i = 0; i < n; i++)
                {
                    int l = NearestInt(iscale * x[i]);
                    L[i] = (sbyte)(nmax + Math.Max(-nmax, Math.Min(nmax - 1, l)));
                }
                scale = sumLx / sumL2;
                best = scale * sumLx;
            }
        }
        return scale;
    }

    // ggml get_scale_min_k4: unpack the K-quant 6-bit scale/min pairs.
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
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    /// <summary>Q2_K: 2-bit K-quant, super-block 256, 84 bytes/block.</summary>
    public static void Q2_K(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 84, q4scale = 15;
        int nb = (int)(k / qk);
        byte[] L = new byte[qk];
        byte[] Laux = new byte[16];
        float[] weights = new float[16];
        float[] mins = new float[16];
        float[] scales = new float[16];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float maxScale = 0f, maxMin = 0f;
            fixed (byte* Lp = L, Lauxp = Laux)
            fixed (float* wp = weights)
            {
                for (int j = 0; j < qk / 16; j++)
                {
                    for (int l = 0; l < 16; l++) weights[l] = Math.Abs(x[i * qk + 16 * j + l]);
                    scales[j] = MakeQkx2Quants(16, 3, x + i * qk + 16 * j, wp, Lp + 16 * j, out mins[j], Lauxp, -0.5f, 0.1f, 15, true);
                    if (scales[j] > maxScale) maxScale = scales[j];
                    if (mins[j] > maxMin) maxMin = mins[j];
                }
            }
            if (maxScale > 0)
            {
                float iscale = q4scale / maxScale;
                for (int j = 0; j < qk / 16; j++) y[b + j] = (byte)NearestInt(iscale * scales[j]);
                *(ushort*)(y + b + 80) = GgmlMath.F32ToF16(maxScale / q4scale);
            }
            else
            {
                for (int j = 0; j < qk / 16; j++) y[b + j] = 0;
                *(ushort*)(y + b + 80) = GgmlMath.F32ToF16(0f);
            }
            if (maxMin > 0)
            {
                float iscale = q4scale / maxMin;
                for (int j = 0; j < qk / 16; j++) y[b + j] |= (byte)(NearestInt(iscale * mins[j]) << 4);
                *(ushort*)(y + b + 82) = GgmlMath.F32ToF16(maxMin / q4scale);
            }
            else
            {
                *(ushort*)(y + b + 82) = GgmlMath.F32ToF16(0f);
            }
            for (int j = 0; j < qk / 16; j++)
            {
                int sb = y[b + j];
                float d = GgmlMath.F16ToF32(*(ushort*)(y + b + 80)) * (sb & 0xF);
                if (d == 0f) continue;
                float dm = GgmlMath.F16ToF32(*(ushort*)(y + b + 82)) * (sb >> 4);
                for (int ii = 0; ii < 16; ii++)
                {
                    int l = NearestInt((x[i * qk + 16 * j + ii] + dm) / d);
                    l = Math.Max(0, Math.Min(3, l));
                    L[16 * j + ii] = (byte)l;
                }
            }
            for (int j = 0; j < qk; j += 128)
                for (int l = 0; l < 32; l++)
                    y[b + 16 + j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }

    /// <summary>Q3_K: 3-bit K-quant, super-block 256, 110 bytes/block.</summary>
    public static void Q3_K(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 110;
        int nb = (int)(k / qk);
        sbyte[] L = new sbyte[qk];
        float[] scales = new float[16];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float maxScale = 0f, amax = 0f;
            fixed (sbyte* Lp = L)
            {
                for (int j = 0; j < qk / 16; j++)
                {
                    scales[j] = MakeQ3Quants(16, 4, x + i * qk + 16 * j, Lp + 16 * j, true);
                    float s = Math.Abs(scales[j]);
                    if (s > amax) { amax = s; maxScale = scales[j]; }
                }
            }
            for (int j = 0; j < 12; j++) y[b + 96 + j] = 0;
            if (maxScale != 0f)
            {
                float iscale = -32f / maxScale;
                for (int j = 0; j < qk / 16; j++)
                {
                    int l = NearestInt(iscale * scales[j]);
                    l = Math.Max(-32, Math.Min(31, l)) + 32;
                    if (j < 8) y[b + 96 + j] = (byte)(l & 0xF);
                    else y[b + 96 + j - 8] |= (byte)((l & 0xF) << 4);
                    l >>= 4;
                    y[b + 96 + j % 4 + 8] |= (byte)(l << (2 * (j / 4)));
                }
                *(ushort*)(y + b + 108) = GgmlMath.F32ToF16(1f / iscale);
            }
            else
            {
                *(ushort*)(y + b + 108) = GgmlMath.F32ToF16(0f);
            }
            for (int j = 0; j < qk / 16; j++)
            {
                int sc = j < 8 ? (y[b + 96 + j] & 0xF) : (y[b + 96 + j - 8] >> 4);
                sc = (sc | (((y[b + 96 + j % 4 + 8] >> (2 * (j / 4))) & 3) << 4)) - 32;
                float d = GgmlMath.F16ToF32(*(ushort*)(y + b + 108)) * sc;
                if (d == 0f) continue;
                for (int ii = 0; ii < 16; ii++)
                {
                    int l = NearestInt(x[i * qk + 16 * j + ii] / d);
                    l = Math.Max(-4, Math.Min(3, l));
                    L[16 * j + ii] = (sbyte)(l + 4);
                }
            }
            for (int j = 0; j < qk / 8; j++) y[b + j] = 0;
            int m = 0;
            byte hm = 1;
            for (int j = 0; j < qk; j++)
            {
                if (L[j] > 3) { y[b + m] |= hm; L[j] = (sbyte)(L[j] - 4); }
                if (++m == qk / 8) { m = 0; hm = (byte)(hm << 1); }
            }
            for (int j = 0; j < qk; j += 128)
                for (int l = 0; l < 32; l++)
                    y[b + 32 + j / 4 + l] = (byte)((L[j + l] & 0xF) | ((L[j + l + 32] & 0xF) << 2) | ((L[j + l + 64] & 0xF) << 4) | ((L[j + l + 96] & 0xF) << 6));
        }
    }

    /// <summary>Q4_K: 4-bit K-quant, super-block 256, 144 bytes/block.</summary>
    public static void Q4_K(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 144, kScale = 12;
        int nb = (int)(k / qk);
        byte[] L = new byte[qk];
        byte[] Laux = new byte[32];
        float[] weights = new float[32];
        float[] mins = new float[8];
        float[] scales = new float[8];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float maxScale = 0f, maxMin = 0f;
            fixed (byte* Lp = L, Lauxp = Laux)
            fixed (float* wp = weights)
            {
                for (int j = 0; j < qk / 32; j++)
                {
                    float sumX2 = 0f;
                    for (int l = 0; l < 32; l++) sumX2 += x[i * qk + 32 * j + l] * x[i * qk + 32 * j + l];
                    float avX = MathF.Sqrt(sumX2 / 32f);
                    for (int l = 0; l < 32; l++) weights[l] = avX + Math.Abs(x[i * qk + 32 * j + l]);
                    scales[j] = MakeQkx2Quants(32, 15, x + i * qk + 32 * j, wp, Lp + 32 * j, out mins[j], Lauxp, -1f, 0.1f, 20, false);
                    if (scales[j] > maxScale) maxScale = scales[j];
                    if (mins[j] > maxMin) maxMin = mins[j];
                }
            }
            float invScale = maxScale > 0f ? 63f / maxScale : 0f;
            float invMin = maxMin > 0f ? 63f / maxMin : 0f;
            for (int j = 0; j < qk / 32; j++)
            {
                int ls = Math.Min(63, NearestInt(invScale * scales[j]));
                int lm = Math.Min(63, NearestInt(invMin * mins[j]));
                int sj = b + 4; // y.scales base
                if (j < 4)
                {
                    y[sj + j] = (byte)ls;
                    y[sj + j + 4] = (byte)lm;
                }
                else
                {
                    y[sj + j + 4] = (byte)((ls & 0xF) | ((lm & 0xF) << 4));
                    y[sj + j - 4] |= (byte)((ls >> 4) << 6);
                    y[sj + j - 0] |= (byte)((lm >> 4) << 6);
                }
            }
            *(ushort*)(y + b + 0) = GgmlMath.F32ToF16(maxScale / 63f);
            *(ushort*)(y + b + 2) = GgmlMath.F32ToF16(maxMin / 63f);
            for (int j = 0; j < qk / 32; j++)
            {
                int sj = b + 4;
                GetScaleMinK4(j, y + sj, out byte sc, out byte mm);
                float d = GgmlMath.F16ToF32(*(ushort*)(y + b)) * sc;
                if (d == 0f) continue;
                float dm = GgmlMath.F16ToF32(*(ushort*)(y + b + 2)) * mm;
                for (int ii = 0; ii < 32; ii++)
                {
                    int l = NearestInt((x[i * qk + 32 * j + ii] + dm) / d);
                    l = Math.Max(0, Math.Min(15, l));
                    L[32 * j + ii] = (byte)l;
                }
            }
            for (int j = 0; j < qk; j += 64)
                for (int l = 0; l < 32; l++)
                    y[b + 16 + j / 64 * 32 + l] = (byte)(L[j + l] | (L[j + l + 32] << 4));
        }
    }

    /// <summary>Q5_K: 5-bit K-quant, super-block 256, 176 bytes/block.</summary>
    public static void Q5_K(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 176;
        int nb = (int)(k / qk);
        byte[] L = new byte[qk];
        byte[] Laux = new byte[32];
        float[] weights = new float[32];
        float[] mins = new float[8];
        float[] scales = new float[8];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float maxScale = 0f, maxMin = 0f;
            fixed (byte* Lp = L, Lauxp = Laux)
            fixed (float* wp = weights)
            {
                for (int j = 0; j < qk / 32; j++)
                {
                    float sumX2 = 0f;
                    for (int l = 0; l < 32; l++) sumX2 += x[i * qk + 32 * j + l] * x[i * qk + 32 * j + l];
                    float avX = MathF.Sqrt(sumX2 / 32f);
                    for (int l = 0; l < 32; l++) weights[l] = avX + Math.Abs(x[i * qk + 32 * j + l]);
                    scales[j] = MakeQkx2Quants(32, 31, x + i * qk + 32 * j, wp, Lp + 32 * j, out mins[j], Lauxp, -0.5f, 0.1f, 15, false);
                    if (scales[j] > maxScale) maxScale = scales[j];
                    if (mins[j] > maxMin) maxMin = mins[j];
                }
            }
            float invScale = maxScale > 0f ? 63f / maxScale : 0f;
            float invMin = maxMin > 0f ? 63f / maxMin : 0f;
            for (int j = 0; j < qk / 32; j++)
            {
                int ls = Math.Min(63, NearestInt(invScale * scales[j]));
                int lm = Math.Min(63, NearestInt(invMin * mins[j]));
                int sj = b + 4;
                if (j < 4)
                {
                    y[sj + j] = (byte)ls;
                    y[sj + j + 4] = (byte)lm;
                }
                else
                {
                    y[sj + j + 4] = (byte)((ls & 0xF) | ((lm & 0xF) << 4));
                    y[sj + j - 4] |= (byte)((ls >> 4) << 6);
                    y[sj + j - 0] |= (byte)((lm >> 4) << 6);
                }
            }
            *(ushort*)(y + b + 0) = GgmlMath.F32ToF16(maxScale / 63f);
            *(ushort*)(y + b + 2) = GgmlMath.F32ToF16(maxMin / 63f);
            for (int j = 0; j < qk / 32; j++)
            {
                int sj = b + 4;
                GetScaleMinK4(j, y + sj, out byte sc, out byte mm);
                float d = GgmlMath.F16ToF32(*(ushort*)(y + b)) * sc;
                if (d == 0f) continue;
                float dm = GgmlMath.F16ToF32(*(ushort*)(y + b + 2)) * mm;
                for (int ii = 0; ii < 32; ii++)
                {
                    int l = NearestInt((x[i * qk + 32 * j + ii] + dm) / d);
                    l = Math.Max(0, Math.Min(31, l));
                    L[32 * j + ii] = (byte)l;
                }
            }
            int qhBase = b + 16;
            int qlBase = b + 48;
            for (int jj = 0; jj < qk / 8; jj++) y[qhBase + jj] = 0;
            int m1 = 1, m2 = 2;
            for (int n = 0; n < qk; n += 64)
            {
                int off = n / 64 * 32;
                for (int j = 0; j < 32; j++)
                {
                    int l1 = L[n + j];
                    if (l1 > 15) { l1 -= 16; y[qhBase + j] |= (byte)m1; }
                    int l2 = L[n + j + 32];
                    if (l2 > 15) { l2 -= 16; y[qhBase + j] |= (byte)m2; }
                    y[qlBase + off + j] = (byte)((byte)l1 | ((byte)l2 << 4));
                }
                m1 <<= 2; m2 <<= 2;
            }
        }
    }

    /// <summary>Q6_K: 6-bit K-quant, super-block 256, 210 bytes/block.</summary>
    public static void Q6_K(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 210;
        int nb = (int)(k / qk);
        sbyte[] L = new sbyte[qk];
        float[] scales = new float[16];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float maxScale = 0f, maxAbsScale = 0f;
            fixed (sbyte* Lp = L)
            {
                for (int ib = 0; ib < qk / 16; ib++)
                {
                    float s = MakeQxQuants(16, 32, x + i * qk + 16 * ib, Lp + 16 * ib, 1);
                    scales[ib] = s;
                    float absS = Math.Abs(s);
                    if (absS > maxAbsScale) { maxAbsScale = absS; maxScale = s; }
                }
            }
            if (maxAbsScale < 1e-15f)
            {
                for (int j = 0; j < bsz; j++) y[b + j] = 0;
                *(ushort*)(y + b + 208) = GgmlMath.F32ToF16(0f);
                continue;
            }
            float iscale = -128f / maxScale;
            *(ushort*)(y + b + 208) = GgmlMath.F32ToF16(1f / iscale);
            for (int ib = 0; ib < qk / 16; ib++)
                y[b + 192 + ib] = (byte)Math.Min(127, NearestInt(iscale * scales[ib]));
            for (int j = 0; j < qk / 16; j++)
            {
                float d = GgmlMath.F16ToF32(*(ushort*)(y + b + 208)) * sbyte8(y[b + 192 + j]);
                if (d == 0f) continue;
                for (int ii = 0; ii < 16; ii++)
                {
                    int l = NearestInt(x[i * qk + 16 * j + ii] / d);
                    l = Math.Max(-32, Math.Min(31, l));
                    L[16 * j + ii] = (sbyte)(l + 32);
                }
            }
            for (int j = 0; j < qk; j += 128)
            {
                int off = j / 128; // ql/qh advance
                for (int l = 0; l < 32; l++)
                {
                    int q1 = L[j + l] & 0xF;
                    int q2 = L[j + l + 32] & 0xF;
                    int q3 = L[j + l + 64] & 0xF;
                    int q4 = L[j + l + 96] & 0xF;
                    y[b + 0 + off * 64 + l] = (byte)(q1 | (q3 << 4));
                    y[b + 0 + off * 64 + l + 32] = (byte)(q2 | (q4 << 4));
                    y[b + 128 + off * 32 + l] = (byte)((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
                }
            }
        }
    }

    private static int sbyte8(byte v) => (sbyte)v;

    /// <summary>Q8_K: 8-bit K-quant (fp32 delta), super-block 256, 292 bytes/block.</summary>
    public static void Q8_K(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 292;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float max = 0f, amax = 0f;
            for (int j = 0; j < qk; j++)
            {
                float ax = Math.Abs(x[i * qk + j]);
                if (ax > amax) { amax = ax; max = x[i * qk + j]; }
            }
            if (amax == 0f)
            {
                *(float*)(y + b) = 0f;
                for (int j = 0; j < qk; j++) y[b + 4 + j] = 0;
                continue;
            }
            float iscale = -127f / max;
            for (int j = 0; j < qk; j++)
                y[b + 4 + j] = (byte)Math.Min(127, NearestInt(iscale * x[i * qk + j]));
            for (int j = 0; j < qk / 16; j++)
            {
                int sum = 0;
                for (int ii = 0; ii < 16; ii++) sum += sbyte8(y[b + 4 + j * 16 + ii]);
                *(short*)(y + b + 260 + 2 * j) = (short)sum;
            }
            *(float*)(y + b) = 1f / iscale;
        }
    }

    // ---- Ternary quants --------------------------------------------------------

    /// <summary>TQ1_0: ternary 1.6875 bpw, super-block 256, 54 bytes/block.</summary>
    public static void TQ1_0(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 54;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float amax = 0f;
            for (int j = 0; j < qk; j++) amax = Math.Max(amax, Math.Abs(x[i * qk + j]));
            float d = amax;
            float id = d != 0f ? 1f / d : 0f;
            *(ushort*)(y + b + 52) = GgmlMath.F32ToF16(d);
            for (int m = 0; m < 32; m++)
            {
                int q = 0;
                for (int n = 0; n < 5; n++) q = q * 3 + Lroundf(x[i * qk + m + n * 32] * id) + 1;
                y[b + m] = (byte)((q * 256 + 242) / 243);
            }
            for (int m = 0; m < 16; m++)
            {
                int q = 0;
                for (int n = 0; n < 5; n++) q = q * 3 + Lroundf(x[i * qk + 160 + m + n * 16] * id) + 1;
                y[b + 32 + m] = (byte)((q * 256 + 242) / 243);
            }
            for (int j = 0; j < 4; j++)
            {
                int q = 0;
                for (int m = 0; m < 4; m++) q = q * 3 + Lroundf(x[i * qk + 240 + j + m * 4] * id) + 1;
                q *= 3;
                y[b + 48 + j] = (byte)((q * 256 + 242) / 243);
            }
        }
    }

    private static int Lroundf(float v) => (int)Math.Round(v, MidpointRounding.AwayFromZero);

    /// <summary>TQ2_0: ternary 2.0625 bpw, super-block 256, 66 bytes/block.</summary>
    public static void TQ2_0(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 66;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float amax = 0f;
            for (int j = 0; j < qk; j++) amax = Math.Max(amax, Math.Abs(x[i * qk + j]));
            float d = amax;
            float id = d != 0f ? 1f / d : 0f;
            *(ushort*)(y + b + 64) = GgmlMath.F32ToF16(d);
            for (int j = 0; j < 64; j += 32)
                for (int m = 0; m < 32; m++)
                {
                    int q = 0;
                    for (int n = 0; n < 4; n++) q += (Lroundf(x[i * qk + j + m + n * 32] * id) + 1) << (2 * n);
                    y[b + j + m] = (byte)q;
                }
        }
    }

    // ---- IQ (importance-quantized) types --------------------------------------

    // ggml GROUP_MAX_EPS thresholds (a group is "all zero" below these).
    private const float GroupMaxEps      = 1e-15f;
    private const float GroupMaxEpsIq1M  = 1e-7f;
    private const float GroupMaxEpsIq1S  = 1e-12f;
    private const float GroupMaxEpsIq3Xxs = 1e-8f;
    private const float GroupMaxEpsIq2S  = 1e-8f;

    private const int Iq2XxsBsz = 66, Iq2XsBsz = 74, Iq2SBsz = 82,
                     Iq3XxsBsz = 98, Iq3SBsz = 110, Iq1SBsz = 50, Iq1MBsz = 56;

    // Uniform importance matrix: the 3-arg forms of the grid quantizers that need an importance
    // matrix default to all-ones so the kernel is always usable (the C reference requires one).
    private static float[] UniformWeights(int n)
    {
        var a = new float[n];
        Array.Fill(a, 1.0f);
        return a;
    }

    private static bool MemoryEqual<T>(T[] a, T[] b, int n)
    {
        for (int i = 0; i < n; i++) if (!EqualityComparer<T>.Default.Equals(a[i], b[i])) return false;
        return true;
    }

    // ggml make_qp_quants: pick a scale + quantizer levels minimizing weighted MSE, with a few
    // scale refinement passes and a coordinate-descent refinement. xval/L/weight are length n.
    private static float MakeQpQuants(int n, int nmax, float[] x, sbyte[] L, float[] w)
    {
        float max = 0f;
        for (int i = 0; i < n; i++) if (x[i] > max) max = x[i];
        if (max < GroupMaxEps) { Array.Fill(L, (sbyte)0); return 0f; }
        float iscale = nmax / max;
        for (int i = 0; i < n; i++) L[i] = (sbyte)NearestInt(iscale * x[i]);
        float scale = 1f / iscale;
        float bestMse = 0f;
        for (int i = 0; i < n; i++) { float diff = x[i] - scale * L[i]; bestMse += w[i] * diff * diff; }
        for (int ist = -4; ist <= 4; ist++)
        {
            if (ist == 0) continue;
            float iscaleIs = (0.1f * ist + nmax) / max;
            float scaleIs = 1f / iscaleIs;
            float mse = 0f;
            for (int i = 0; i < n; i++)
            {
                int l = NearestInt(iscaleIs * x[i]); l = Math.Min(nmax, l);
                float diff = x[i] - scaleIs * l;
                mse += w[i] * diff * diff;
            }
            if (mse < bestMse) { bestMse = mse; iscale = iscaleIs; }
        }
        float sumlx = 0f, suml2 = 0f;
        for (int i = 0; i < n; i++)
        {
            int l = NearestInt(iscale * x[i]); l = Math.Min(nmax, l);
            L[i] = (sbyte)l;
            sumlx += w[i] * x[i] * l;
            suml2 += w[i] * l * l;
        }
        for (int itry = 0; itry < 5; itry++)
        {
            int nChanged = 0;
            for (int i = 0; i < n; i++)
            {
                float wi = w[i];
                float slx = sumlx - wi * x[i] * L[i];
                float sl2 = suml2 - wi * L[i] * L[i];
                if (slx > 0f && sl2 > 0f)
                {
                    int newL = NearestInt(x[i] * sl2 / slx); newL = Math.Min(nmax, newL);
                    if (newL != L[i])
                    {
                        slx += wi * x[i] * newL;
                        sl2 += wi * newL * newL;
                        if (slx * slx * suml2 > sumlx * sumlx * sl2)
                        {
                            L[i] = (sbyte)newL; sumlx = slx; suml2 = sl2; nChanged++;
                        }
                    }
                }
            }
            if (nChanged == 0) break;
        }
        return suml2 > 0f ? sumlx / suml2 : 0f;
    }

    /// <summary>IQ2_XXS: ~2 bpw, super-block 256. Needs an importance matrix; the 3-arg form
    /// falls back to uniform weights.</summary>
    public static void IQ2_XXS(float* x, byte* y, long k) => Iq2XxsImpl(x, y, k, null);

    /// <summary>IQ2_XXS with an explicit importance matrix (one float per element).</summary>
    public static void IQ2_XXS(float* x, byte* y, long k, float* quantWeights) => Iq2XxsImpl(x, y, k, quantWeights);

    private static void Iq2XxsImpl(float* x, byte* y, long k, float* quantWeights)
    {
        const int QK = 256, kMaxQ = 3;
        var g = GgmlIqCodebooks.IQ2XXS;
        int n = (int)k;
        float[] qw = quantWeights is null ? UniformWeights(n) : ToArray(quantWeights, n);
        int nb = n / QK;

        var scales = new float[QK / 32];
        var weight = new float[32];
        var waux = new float[32];
        var xval = new float[32];
        sbyte[] L = new sbyte[32];
        sbyte[] Laux = new sbyte[32];
        sbyte[] LauxPrev = new sbyte[32];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq2XxsBsz;
            var q2 = new uint[16];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = sumx2 / QK;

            for (int ib = 0; ib < QK / 32; ib++)
            {
                float* xb = xbl + 32 * ib;
                for (int i = 0; i < 32; i++) weight[i] = qw[ibl * QK + 32 * ib + i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
                for (int i = 0; i < 32; i++) waux[i] = MathF.Sqrt(weight[i]);
                var blockSigns = new byte[4];
                for (int kk = 0; kk < 4; kk++)
                {
                    int nflip = 0; byte s = 0;
                    for (int i = 0; i < 8; i++)
                    {
                        if (xb[8 * kk + i] >= 0f) xval[8 * kk + i] = xb[8 * kk + i];
                        else { xval[8 * kk + i] = -xb[8 * kk + i]; nflip++; s |= (byte)(1 << i); }
                    }
                    if (nflip % 2 != 0)
                    {
                        int imin = 0;
                        float min = weight[8 * kk + imin] * xb[8 * kk + imin] * xb[8 * kk + imin];
                        for (int i = 1; i < 8; i++)
                        {
                            float ax = weight[8 * kk + i] * xb[8 * kk + i] * xb[8 * kk + i];
                            if (ax < min) { min = ax; imin = i; }
                        }
                        xval[8 * kk + imin] = -xval[8 * kk + imin];
                        s ^= (byte)(1 << imin);
                    }
                    blockSigns[kk] = (byte)(s & 127);
                }
                float max = xval[0];
                for (int i = 1; i < 32; i++) if (xval[i] > max) max = xval[i];
                if (max < GroupMaxEps) { scales[ib] = 0f; Array.Fill(L, (sbyte)0); continue; }

                float scale = MakeQpQuants(32, kMaxQ + 1, xval, L, weight);
                float effMax = scale * kMaxQ;
                if (effMax <= 0f) { scales[ib] = 0f; Array.Fill(L, (sbyte)0); continue; }

                float best = 0f;
                for (int ist = -6; ist <= 6; ist++)
                {
                    float id = (2 * kMaxQ - 1 + ist * 0.1f) / effMax;
                    float thisScale = 1f / id;
                    for (int kk = 0; kk < 4; kk++)
                    {
                        for (int i = 0; i < 8; i++)
                            Laux[8 * kk + i] = (sbyte)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[8 * kk + i] - 1f))));
                        uint u = 0;
                        for (int i = 0; i < 8; i++) u |= (uint)Laux[8 * kk + i] << (2 * i);
                        if (g.Map[(int)u] < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 8 * kk, thisScale, Laux);
                    }
                    if (ist > -6 && MemoryEqual(Laux, LauxPrev, 32)) continue;
                    Array.Copy(Laux, LauxPrev, 32);
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 32; i++)
                    {
                        float w = weight[i], q = 2 * Laux[i] + 1;
                        sumqx += w * xval[i] * q;
                        sumq2 += w * q * q;
                    }
                    if (sumq2 > 0f && sumqx * sumqx > best * sumq2)
                    {
                        scale = sumqx / sumq2; best = scale * sumqx;
                        Array.Copy(Laux, L, 32);
                    }
                }

                if (scale > 0f)
                {
                    float id = 1f / scale;
                    for (int kk = 0; kk < 4; kk++)
                    {
                        uint u = 0;
                        for (int i = 0; i < 8; i++)
                            u |= (uint)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[8 * kk + i] - 1f)))) << (2 * i);
                        int mi = g.Map[(int)u];
                        int gridIndex = mi >= 0 ? mi : GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 8 * kk, scale, L);
                        for (int i = 0; i < 8; i++) L[8 * kk + i] = (sbyte)((g.Levels[gridIndex * g.Dim + i] - 1) / 2);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 32; i++)
                    {
                        float w = weight[i], q = 2 * L[i] + 1;
                        sumqx += w * xval[i] * q;
                        sumq2 += w * q * q;
                    }
                    if (sumq2 > 0f) scale = sumqx / sumq2;
                }
                if (scale < 0f)
                {
                    scale = -scale;
                    for (int kk = 0; kk < 4; kk++) blockSigns[kk] = (byte)(~blockSigns[kk] & 127);
                }
                for (int kk = 0; kk < 4; kk++)
                {
                    uint u = 0;
                    for (int i = 0; i < 8; i++) u |= (uint)L[8 * kk + i] << (2 * i);
                    int gridIndex = g.Map[(int)u];
                    q2[2 * ib] |= (uint)gridIndex << (8 * kk);
                    q2[2 * ib + 1] |= (uint)blockSigns[kk] << (7 * kk);
                }
                scales[ib] = scale;
                if (scale > maxScale) maxScale = scale;
            }

            *(ushort*)b = 0; // d
            if (maxScale > 0f)
            {
                float d = maxScale / 31f;
                *(ushort*)b = GgmlMath.F32ToF16(d);
                float id = 1f / d;
                for (int ib = 0; ib < QK / 32; ib++)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1f));
                    l = Math.Max(0, Math.Min(15, l));
                    q2[2 * ib + 1] |= (uint)l << 28;
                }
            }
            for (int j = 0; j < 16; j++) *(uint*)(b + 2 + 4 * j) = q2[j];
        }
    }

    private static float[] ToArray(float* p, int n)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = p[i];
        return a;
    }

    /// <summary>IQ2_XS: ~2.3 bpw, super-block 256.</summary>
    public static void IQ2_XS(float* x, byte* y, long k) => Iq2XsImpl(x, y, k, null);

    /// <summary>IQ2_XS with an explicit importance matrix.</summary>
    public static void IQ2_XS(float* x, byte* y, long k, float* quantWeights) => Iq2XsImpl(x, y, k, quantWeights);

    private static void Iq2XsImpl(float* x, byte* y, long k, float* quantWeights)
    {
        const int QK = 256, kMaxQ = 3;
        var g = GgmlIqCodebooks.IQ2XS;
        int n = (int)k;
        float[] qw = quantWeights is null ? UniformWeights(n) : ToArray(quantWeights, n);
        int nb = n / QK;

        var scales = new float[QK / 16];
        var weight = new float[16];
        var waux = new float[16];
        var xval = new float[16];
        sbyte[] L = new sbyte[16];
        sbyte[] Laux = new sbyte[16];
        sbyte[] LauxPrev = new sbyte[16];
        bool[] isOnGrid = new bool[2];
        bool[] isOnGridAux = new bool[2];
        bool[] isOnGridPrev = new bool[2];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq2XsBsz;
            var q2 = new ushort[32];
            var scalesOut = new byte[8];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = sumx2 / QK;

            for (int ib = 0; ib < QK / 16; ib++)
            {
                float* xb = xbl + 16 * ib;
                for (int i = 0; i < 16; i++) weight[i] = qw[ibl * QK + 16 * ib + i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
                for (int i = 0; i < 16; i++) waux[i] = MathF.Sqrt(weight[i]);
                var blockSigns = new byte[2];
                for (int kk = 0; kk < 2; kk++)
                {
                    int nflip = 0; byte s = 0;
                    for (int i = 0; i < 8; i++)
                    {
                        if (xb[8 * kk + i] >= 0f) xval[8 * kk + i] = xb[8 * kk + i];
                        else { xval[8 * kk + i] = -xb[8 * kk + i]; nflip++; s |= (byte)(1 << i); }
                    }
                    if (nflip % 2 != 0)
                    {
                        int imin = 0;
                        float min = weight[8 * kk + imin] * xb[8 * kk + imin] * xb[8 * kk + imin];
                        for (int i = 1; i < 8; i++)
                        {
                            float ax = weight[8 * kk + i] * xb[8 * kk + i] * xb[8 * kk + i];
                            if (ax < min) { min = ax; imin = i; }
                        }
                        xval[8 * kk + imin] = -xval[8 * kk + imin];
                        s ^= (byte)(1 << imin);
                    }
                    blockSigns[kk] = (byte)(s & 127);
                }
                float max = xval[0];
                for (int i = 1; i < 16; i++) if (xval[i] > max) max = xval[i];
                Array.Fill(L, (sbyte)0);
                if (max < GroupMaxEps) { scales[ib] = 0f; continue; }

                float best = 0f;
                float scale = max / (2 * kMaxQ - 1);
                isOnGrid[0] = isOnGrid[1] = true;
                for (int ist = -9; ist <= 9; ist++)
                {
                    float id = (2 * kMaxQ - 1 + ist * 0.1f) / max;
                    float thisScale = 1f / id;
                    for (int kk = 0; kk < 2; kk++)
                    {
                        for (int i = 0; i < 8; i++)
                            Laux[8 * kk + i] = (sbyte)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[8 * kk + i] - 1f))));
                        uint u = 0;
                        for (int i = 0; i < 8; i++) u |= (uint)Laux[8 * kk + i] << (2 * i);
                        int mi = g.Map[(int)u];
                        isOnGridAux[kk] = mi >= 0;
                        if (mi < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 8 * kk, thisScale, Laux);
                    }
                    if (ist > -9 && MemoryEqual(Laux, LauxPrev, 16)
                        && isOnGridAux[0] == isOnGridPrev[0] && isOnGridAux[1] == isOnGridPrev[1]) continue;
                    Array.Copy(Laux, LauxPrev, 16);
                    isOnGridPrev[0] = isOnGridAux[0]; isOnGridPrev[1] = isOnGridAux[1];
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 16; i++)
                    {
                        float w = weight[i], q = 2 * Laux[i] + 1;
                        sumqx += w * xval[i] * q;
                        sumq2 += w * q * q;
                    }
                    if (sumq2 > 0f && sumqx * sumqx > best * sumq2)
                    {
                        scale = sumqx / sumq2; best = scale * sumqx;
                        Array.Copy(Laux, L, 16);
                        isOnGrid[0] = isOnGridAux[0]; isOnGrid[1] = isOnGridAux[1];
                    }
                }
                int nNotOnGrid = 0;
                for (int kk = 0; kk < 2; kk++) if (!isOnGrid[kk]) nNotOnGrid++;
                if (nNotOnGrid > 0 && scale > 0f)
                {
                    float id = 1f / scale;
                    for (int kk = 0; kk < 2; kk++)
                    {
                        if (isOnGrid[kk]) continue;
                        uint u = 0;
                        for (int i = 0; i < 8; i++)
                        {
                            int l = Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[8 * kk + i] - 1f))));
                            u |= (uint)l << (2 * i);
                            L[8 * kk + i] = (sbyte)l;
                        }
                        int mi = g.Map[(int)u];
                        if (mi < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 8 * kk, scale, L);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 16; i++)
                    {
                        float w = weight[i], q = 2 * L[i] + 1;
                        sumqx += w * xval[i] * q;
                        sumq2 += w * q * q;
                    }
                    if (sumq2 > 0f) scale = sumqx / sumq2;
                }
                if (scale < 0f)
                {
                    scale = -scale;
                    for (int kk = 0; kk < 2; kk++) blockSigns[kk] = (byte)(~blockSigns[kk] & 127);
                }
                for (int kk = 0; kk < 2; kk++)
                {
                    uint u = 0;
                    for (int i = 0; i < 8; i++) u |= (uint)L[8 * kk + i] << (2 * i);
                    int gridIndex = g.Map[(int)u];
                    q2[2 * ib + kk] = (ushort)(gridIndex | (blockSigns[kk] << 9));
                }
                scales[ib] = scale;
                if (scale > maxScale) maxScale = scale;
            }

            *(ushort*)b = 0;
            if (maxScale > 0f)
            {
                float d = maxScale / 31f;
                *(ushort*)b = GgmlMath.F32ToF16(d);
                float id = 1f / d;
                for (int ib = 0; ib < QK / 16; ib++)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1f));
                    l = Math.Max(0, Math.Min(15, l));
                    if (ib % 2 == 0) scalesOut[ib / 2] = (byte)l;
                    else scalesOut[ib / 2] |= (byte)(l << 4);
                }
            }
            for (int j = 0; j < 32; j++) *(ushort*)(b + 2 + 2 * j) = q2[j];
            for (int j = 0; j < 8; j++) b[66 + j] = scalesOut[j];
        }
    }

    /// <summary>IQ3_XXS: ~3 bpw, super-block 256.</summary>
    /// <summary>IQ3_XXS: ~3 bpw, super-block 256. Uses squared-magnitude weights (the C _ref
    /// path passes no importance matrix).</summary>
    public static void IQ3_XXS(float* x, byte* y, long k)
    {
        const int QK = 256, kMaxQ = 8;
        var g = GgmlIqCodebooks.IQ3XXS;
        int nb = (int)(k / QK);

        var scales = new float[QK / 32];
        var weight = new float[32];
        var waux = new float[32];
        var xval = new float[32];
        sbyte[] L = new sbyte[32];
        sbyte[] Laux = new sbyte[32];
        var isOnGrid = new bool[8];
        var isOnGridAux = new bool[8];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq3XxsBsz;
            var q3 = new byte[64];
            var sss = new uint[8];
            var blockSigns = new byte[4];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = 2f * sumx2 / QK;

            for (int ib = 0; ib < QK / 32; ib++)
            {
                float* xb = xbl + 32 * ib;
                for (int i = 0; i < 32; i++) weight[i] = xb[i] * xb[i];
                for (int i = 0; i < 32; i++) waux[i] = MathF.Sqrt(weight[i]);
                for (int kk = 0; kk < 4; kk++)
                {
                    int nflip = 0; byte s = 0;
                    for (int i = 0; i < 8; i++)
                    {
                        if (xb[8 * kk + i] >= 0f) xval[8 * kk + i] = xb[8 * kk + i];
                        else { xval[8 * kk + i] = -xb[8 * kk + i]; nflip++; s |= (byte)(1 << i); }
                    }
                    if (nflip % 2 != 0)
                    {
                        int imin = 0;
                        float min = weight[8 * kk + imin] * xb[8 * kk + imin] * xb[8 * kk + imin];
                        for (int i = 1; i < 8; i++)
                        {
                            float ax = weight[8 * kk + i] * xb[8 * kk + i] * xb[8 * kk + i];
                            if (ax < min) { min = ax; imin = i; }
                        }
                        xval[8 * kk + imin] = -xval[8 * kk + imin];
                        s ^= (byte)(1 << imin);
                    }
                    blockSigns[kk] = (byte)(s & 127);
                }
                float max = xval[0];
                for (int i = 1; i < 32; i++) if (xval[i] > max) max = xval[i];
                Array.Fill(L, (sbyte)0);
                if (max < GroupMaxEpsIq3Xxs) { scales[ib] = 0f; continue; }

                float best = 0f;
                float scale = max / (2 * kMaxQ - 1);
                for (int kk = 0; kk < 8; kk++) isOnGrid[kk] = true;
                for (int ist = -15; ist <= 15; ist++)
                {
                    float id = (2 * kMaxQ - 1 + ist * 0.2f) / max;
                    float thisScale = 1f / id;
                    for (int kk = 0; kk < 8; kk++)
                    {
                        for (int i = 0; i < 4; i++)
                            Laux[4 * kk + i] = (sbyte)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[4 * kk + i] - 1f))));
                        uint u = 0;
                        for (int i = 0; i < 4; i++) u |= (uint)Laux[4 * kk + i] << (3 * i);
                        int mi = g.Map[(int)u];
                        isOnGridAux[kk] = mi >= 0;
                        if (mi < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 4 * kk, thisScale, Laux);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 32; i++) { float w = weight[i], q = 2 * Laux[i] + 1; sumqx += w * xval[i] * q; sumq2 += w * q * q; }
                    if (sumq2 > 0f && sumqx * sumqx > best * sumq2)
                    {
                        scale = sumqx / sumq2; best = scale * sumqx;
                        Array.Copy(Laux, L, 32);
                        for (int kk = 0; kk < 8; kk++) isOnGrid[kk] = isOnGridAux[kk];
                    }
                }
                int nNotOnGrid = 0;
                for (int kk = 0; kk < 8; kk++) if (!isOnGrid[kk]) nNotOnGrid++;
                if (nNotOnGrid > 0 && scale > 0f)
                {
                    float id = 1f / scale;
                    for (int kk = 0; kk < 8; kk++)
                    {
                        if (isOnGrid[kk]) continue;
                        uint u = 0;
                        for (int i = 0; i < 4; i++)
                            u |= (uint)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[4 * kk + i] - 1f)))) << (3 * i);
                        int mi = g.Map[(int)u];
                        int gridIndex = mi >= 0 ? mi : GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 4 * kk, scale, L);
                        for (int i = 0; i < 4; i++) L[4 * kk + i] = (sbyte)((g.Levels[gridIndex * g.Dim + i] - 1) / 2);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 32; i++) { float w = weight[i], q = 2 * L[i] + 1; sumqx += w * xval[i] * q; sumq2 += w * q * q; }
                    if (sumq2 > 0f) scale = sumqx / sumq2;
                }
                if (scale < 0f)
                {
                    scale = -scale;
                    for (int kk = 0; kk < 4; kk++) blockSigns[kk] = (byte)(~blockSigns[kk] & 127);
                }
                for (int kk = 0; kk < 8; kk++)
                {
                    uint u = 0;
                    for (int i = 0; i < 4; i++) u |= (uint)L[4 * kk + i] << (3 * i);
                    q3[8 * ib + kk] = (byte)g.Map[(int)u]; // grid 256 → fits in a byte
                }
                sss[ib] = (uint)blockSigns[0] | (uint)blockSigns[1] << 7 | (uint)blockSigns[2] << 14 | (uint)blockSigns[3] << 21;
                scales[ib] = scale;
                if (scale > maxScale) maxScale = scale;
            }

            *(ushort*)b = 0;
            if (maxScale > 0f)
            {
                float d = maxScale / 31f;
                *(ushort*)b = GgmlMath.F32ToF16(d * 1.0125f); // fudge factor, as in the reference
                float id = 1f / d;
                for (int ib = 0; ib < QK / 32; ib++)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1f));
                    l = Math.Max(0, Math.Min(15, l));
                    sss[ib] |= (uint)l << 28;
                }
            }
            for (int j = 0; j < 64; j++) b[2 + j] = q3[j];
            for (int ib = 0; ib < 8; ib++) *(uint*)(b + 66 + 4 * ib) = sss[ib];
        }
    }

    /// <summary>IQ1_S: ~1.56 bpw, super-block 256.</summary>
    /// <summary>IQ1_S: ~1.56 bpw, super-block 256. Needs an importance matrix; the 3-arg form
    /// falls back to uniform weights.</summary>
    public static void IQ1_S(float* x, byte* y, long k) => Iq1SImpl(x, y, k, null);

    /// <summary>IQ1_S with an explicit importance matrix.</summary>
    public static void IQ1_S(float* x, byte* y, long k, float* quantWeights) => Iq1SImpl(x, y, k, quantWeights);

    private static void Iq1SImpl(float* x, byte* y, long k, float* quantWeights)
    {
        const int QK = 256, blockSize = 32;
        const float Delta = 0.125f;
        var g = GgmlIqCodebooks.IQ1;
        int n = (int)k;
        float[] qw = quantWeights is null ? UniformWeights(n) : ToArray(quantWeights, n);
        int nb = n / QK;

        var xP = new[] { -1f + Delta, Delta, 1f + Delta };
        var xM = new[] { -1f - Delta, -Delta, 1f - Delta };

        var scales = new float[QK / blockSize];
        var weight = new float[blockSize];
        sbyte[] L = new sbyte[blockSize];
        var sumx = new float[blockSize + 1];
        var sumw = new float[blockSize + 1];
        var pairs = new float[2 * blockSize];
        int[] idx = new int[2 * blockSize];
        var order = new (float v, int i)[blockSize];
        var index = new ushort[blockSize / 8];
        var shifts = new sbyte[QK / blockSize];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq1SBsz;
            var qs = new byte[32];
            var qh = new ushort[8];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = 2f * sumx2 / QK;

            for (int ib = 0; ib < QK / blockSize; ib++)
            {
                float* xb = xbl + blockSize * ib;
                for (int i = 0; i < blockSize; i++) weight[i] = qw[ibl * QK + blockSize * ib + i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
                float max = Math.Abs(xb[0]);
                for (int i = 1; i < blockSize; i++) if (Math.Abs(xb[i]) > max) max = Math.Abs(xb[i]);
                if (max < GroupMaxEpsIq1S)
                {
                    scales[ib] = 0f; shifts[ib] = 1; Array.Fill(L, (sbyte)1); continue;
                }
                for (int j = 0; j < blockSize; j++) { pairs[2 * j] = xb[j]; idx[2 * j] = j; }
                for (int j = 0; j < blockSize; j++) order[j] = (xb[j], j);
                Array.Sort(order, (a, b2) => a.v.CompareTo(b2.v));
                sumx[0] = sumw[0] = 0f;
                for (int j = 0; j < blockSize; j++)
                {
                    int i = order[j].i;
                    sumx[j + 1] = sumx[j] + weight[i] * xb[i];
                    sumw[j + 1] = sumw[j] + weight[i];
                }
                float bestScore = float.NegativeInfinity, scale = max;
                int besti1 = -1, besti2 = -1, bestShift = 0;
                for (int i1 = 0; i1 <= blockSize; i1++)
                {
                    for (int i2 = i1; i2 <= blockSize; i2++)
                    {
                        float sumqx = (sumx[i1] - sumx[0]) * xP[0] + (sumx[i2] - sumx[i1]) * xP[1] + (sumx[blockSize] - sumx[i2]) * xP[2];
                        float sumq2 = (sumw[i1] - sumw[0]) * xP[0] * xP[0] + (sumw[i2] - sumw[i1]) * xP[1] * xP[1] + (sumw[blockSize] - sumw[i2]) * xP[2] * xP[2];
                        if (sumq2 > 0f && sumqx * sumqx > bestScore * sumq2)
                        { scale = sumqx / sumq2; bestScore = scale * sumqx; besti1 = i1; besti2 = i2; bestShift = 1; }
                        sumqx = (sumx[i1] - sumx[0]) * xM[0] + (sumx[i2] - sumx[i1]) * xM[1] + (sumx[blockSize] - sumx[i2]) * xM[2];
                        sumq2 = (sumw[i1] - sumw[0]) * xM[0] * xM[0] + (sumw[i2] - sumw[i1]) * xM[1] * xM[1] + (sumw[blockSize] - sumw[i2]) * xM[2] * xM[2];
                        if (sumq2 > 0f && sumqx * sumqx > bestScore * sumq2)
                        { scale = sumqx / sumq2; bestScore = scale * sumqx; besti1 = i1; besti2 = i2; bestShift = -1; }
                    }
                }
                if (besti1 < 0 || besti2 < 0 || bestShift == 0)
                {
                    scales[ib] = 0f; shifts[ib] = 1; Array.Fill(L, (sbyte)1); continue;
                }
                for (int j = 0; j < besti1; j++) L[order[j].i] = 0;
                for (int j = besti1; j < besti2; j++) L[order[j].i] = 1;
                for (int j = besti2; j < blockSize; j++) L[order[j].i] = 2;
                if (scale < 0f)
                {
                    for (int j = 0; j < blockSize; j++) L[j] = (sbyte)(2 - L[j]);
                    scale = -scale; bestShift = -bestShift;
                }
                bool allOnGrid = true;
                float[] xx = bestShift == 1 ? xP : xM;
                var xorig = new float[blockSize];
                for (int j = 0; j < blockSize; j++) xorig[j] = xb[j];
                for (int kk = 0; kk < blockSize / 8; kk++)
                {
                    uint u = 0;
                    for (int j = 0; j < 8; j++) u |= (uint)L[8 * kk + j] << (2 * j);
                    int mi = g.Map[(int)u];
                    int gridIndex;
                    if (mi >= 0) gridIndex = mi;
                    else { allOnGrid = false; gridIndex = GgmlIqCodebooks.FindNeighbourIq1(g, (int)u, xorig, weight, 8 * kk, scale, xx, L); }
                    index[kk] = (ushort)gridIndex;
                }
                if (!allOnGrid)
                {
                    float sumqx = 0f, sumq2 = 0f;
                    for (int kk = 0; kk < blockSize / 8; kk++)
                    {
                        for (int j = 0; j < 8; j++)
                        {
                            float w = weight[8 * kk + j];
                            float q = xx[(g.Levels[index[kk] * g.Dim + j] - 1) / 2];
                            sumqx += w * q * xb[8 * kk + j];
                            sumq2 += w * q * q;
                        }
                    }
                    if (sumqx > 0f && sumq2 > 0f) scale = sumqx / sumq2;
                }
                ushort h = 0;
                for (int kk = 0; kk < blockSize / 8; kk++)
                {
                    qs[blockSize / 8 * ib + kk] = (byte)index[kk];
                    h |= (ushort)((index[kk] >> 8) << (3 * kk));
                }
                qh[ib] = h;
                scales[ib] = scale;
                shifts[ib] = (sbyte)bestShift;
                if (scale > maxScale) maxScale = scale;
            }

            *(ushort*)b = 0;
            if (maxScale > 0f)
            {
                float d = maxScale / 15f;
                *(ushort*)b = GgmlMath.F32ToF16(d * 1.125f); // fudge factor
                float id = 1f / d;
                for (int ib = 0; ib < QK / blockSize; ib++)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1f));
                    l = Math.Max(0, Math.Min(7, l));
                    if (shifts[ib] == -1) l |= 8;
                    qh[ib] |= (ushort)(l << 12);
                }
            }
            for (int j = 0; j < 32; j++) b[2 + j] = qs[j];
            for (int j = 0; j < 8; j++) *(ushort*)(b + 34 + 2 * j) = qh[j];
        }
    }

    // ggml quantize_row_iq4_nl_impl: (non-)linear 4-bit group quantizer shared by IQ4_NL / IQ4_XS.
    private static void Iq4NlImpl(int superBlockSize, int blockSize, float* x,
        byte* dOut, byte* q4Out, ushort* scalesHOut, byte* scalesLOut,
        float[] scales, float[] weight, byte* L, int[] values, int ntry)
    {
        for (int j = 0; j < superBlockSize / 2; j++) q4Out[j] = 0;
        *(ushort*)dOut = GgmlMath.F32ToF16(0f);

        float[] mid = new float[15];
        float[] fval = new float[16];
        for (int k = 0; k < 15; k++) mid[k] = 0.5f * (values[k] + values[k + 1]);
        for (int k = 0; k < 16; k++) fval[k] = values[k];

        float maxScale = 0f, amaxScale = 0f;
        int nsub = superBlockSize / blockSize;
        float[] idt = new float[16], sqx = new float[16], sq2 = new float[16];
        for (int ib = 0; ib < nsub; ib++)
        {
            float* xb = x + ib * blockSize;
            byte* Lb = L + ib * blockSize;
            for (int j = 0; j < blockSize; j++) weight[j] = xb[j] * xb[j];
            float amax = 0f, max = 0f;
            for (int j = 0; j < blockSize; j++) { float ax = Math.Abs(xb[j]); if (ax > amax) { amax = ax; max = xb[j]; } }
            if (amax < 1e-15f) { scales[ib] = 0f; continue; }
            float d = ntry > 0 ? -max / values[0] : max / values[0];
            int nt = ntry >= 0 ? 2 * ntry + 2 : 1;
            idt[0] = 1f / d;
            for (int t = 1; t < nt; t++) idt[t] = (t - 1 - ntry + values[0]) / max;
            for (int t = 0; t < nt; t++) { sqx[t] = 0f; sq2[t] = 0f; }
            for (int j = 0; j < blockSize; j++) Lb[j] = (byte)BestIndexIq4nl(mid, idt[0] * xb[j]);
            for (int j = 0; j < blockSize; j++)
            {
                float w = weight[j];
                for (int t = 0; t < nt; t++)
                {
                    float q = fval[BestIndexIq4nl(mid, idt[t] * xb[j])];
                    sqx[t] += w * q * xb[j];
                    sq2[t] += w * q * q;
                }
            }
            d = sq2[0] > 0f ? sqx[0] / sq2[0] : 0f;
            float best = d * sqx[0];
            for (int t = 1; t < nt; t++)
                if (sq2[t] > 0f && sqx[t] * sqx[t] > best * sq2[t]) { d = sqx[t] / sq2[t]; best = d * sqx[t]; }
            scales[ib] = d;
            float absD = Math.Abs(d);
            if (absD > amaxScale) { amaxScale = absD; maxScale = d; }
        }

        if (nsub > 1)
        {
            int nsh = (nsub + 7) / 8;
            for (int j = 0; j < nsh; j++) scalesHOut[j] = 0;
            float d = -maxScale / 32f;
            *(ushort*)dOut = GgmlMath.F32ToF16(d);
            float id = d != 0f ? 1f / d : 0f;
            for (int ib = 0; ib < nsub; ib++)
            {
                int l = NearestInt(id * scales[ib]);
                l = Math.Max(-32, Math.Min(31, l));
                float dl = d * l;
                float idl = dl != 0f ? 1f / dl : 0f;
                byte* Lb = L + ib * blockSize;
                float* xb = x + ib * blockSize;
                for (int j = 0; j < blockSize; j++) Lb[j] = (byte)BestIndexIq4nl(mid, idl * xb[j]);
                l += 32;
                byte lL = (byte)(l & 0xF);
                byte lH = (byte)(l >> 4);
                if (ib % 2 == 0) scalesLOut[ib / 2] = lL;
                else scalesLOut[ib / 2] |= (byte)(lL << 4);
                scalesHOut[ib / 8] |= (ushort)(lH << (2 * (ib % 8)));
            }
        }
        else
        {
            *(ushort*)dOut = GgmlMath.F32ToF16(scales[0]);
            if (ntry > 0)
            {
                float id = scales[0] != 0f ? 1f / scales[0] : 0f;
                for (int j = 0; j < superBlockSize; j++) L[j] = (byte)BestIndexIq4nl(mid, id * x[j]);
            }
        }

        for (int i = 0; i < superBlockSize / 32; i++)
            for (int j = 0; j < 16; j++)
                q4Out[16 * i + j] = (byte)(L[32 * i + j] | (L[32 * i + 16 + j] << 4));
    }

    /// <summary>IQ4_NL: non-linear 4-bit, block 32, 18 bytes/block.</summary>
    public static void IQ4_NL(float* x, byte* y, long k)
    {
        const int qk4 = 32, bsz = 18;
        int nb = (int)(k / qk4);
        byte[] L = new byte[qk4];
        float[] weight = new float[qk4];
        float[] scales = new float[1];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            fixed (byte* Lp = L)
                Iq4NlImpl(qk4, 32, x + i * qk4, y + b, y + b + 2, null, null, scales, weight, Lp, KValuesIq4nl, -1);
        }
    }

    /// <summary>IQ3_S: ~3.4 bpw, super-block 256.</summary>
    /// <summary>IQ3_S: ~3.4 bpw, super-block 256. Uses squared-magnitude weights (the C _ref
    /// path passes no importance matrix).</summary>
    public static void IQ3_S(float* x, byte* y, long k)
    {
        const int QK = 256, bs = 32, kMaxQ = 8;
        var g = GgmlIqCodebooks.IQ3S; // 3-bit, grid 512
        int nb = (int)(k / QK);
        int bs4 = bs / 4, bs8 = bs / 8;

        var scales = new float[QK / bs];
        var weight = new float[bs];
        var waux = new float[bs];
        var xval = new float[bs];
        sbyte[] L = new sbyte[bs];
        sbyte[] Laux = new sbyte[bs];
        var isOnGrid = new bool[bs4];
        var isOnGridAux = new bool[bs4];
        var blockSigns = new byte[bs8];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq3SBsz;
            var qs = new byte[64];
            var qh = new byte[8];
            var signs = new byte[32];
            var scalesOut = new byte[4];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = 2f * sumx2 / QK;

            for (int ib = 0; ib < QK / bs; ib++)
            {
                float* xb = xbl + bs * ib;
                for (int i = 0; i < bs; i++) weight[i] = xb[i] * xb[i];
                for (int i = 0; i < bs; i++) waux[i] = MathF.Sqrt(weight[i]);
                for (int kk = 0; kk < bs8; kk++)
                {
                    byte s = 0;
                    for (int i = 0; i < 8; i++)
                    {
                        if (xb[8 * kk + i] >= 0f) xval[8 * kk + i] = xb[8 * kk + i];
                        else { xval[8 * kk + i] = -xb[8 * kk + i]; s |= (byte)(1 << i); }
                    }
                    blockSigns[kk] = s;
                }
                float max = xval[0];
                for (int i = 1; i < bs; i++) if (xval[i] > max) max = xval[i];
                Array.Fill(L, (sbyte)0);
                if (max == 0f) { scales[ib] = 0f; continue; }

                float best = 0f;
                float scale = max / (2 * kMaxQ - 1);
                for (int kk = 0; kk < bs4; kk++) isOnGrid[kk] = false;
                for (int ist = -9; ist <= 9; ist++)
                {
                    float id = (2 * kMaxQ - 1 + ist * 0.2f) / max;
                    float thisScale = 1f / id;
                    for (int kk = 0; kk < bs4; kk++)
                    {
                        for (int i = 0; i < 4; i++)
                            Laux[4 * kk + i] = (sbyte)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[4 * kk + i] - 1f))));
                        uint u = 0;
                        for (int i = 0; i < 4; i++) u |= (uint)Laux[4 * kk + i] << (3 * i);
                        int mi = g.Map[(int)u];
                        isOnGridAux[kk] = mi >= 0;
                        if (mi < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 4 * kk, thisScale, Laux);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < bs; i++) { float w = weight[i], q = 2 * Laux[i] + 1; sumqx += w * xval[i] * q; sumq2 += w * q * q; }
                    if (sumq2 > 0f && sumqx * sumqx > best * sumq2)
                    {
                        scale = sumqx / sumq2; best = scale * sumqx;
                        Array.Copy(Laux, L, bs);
                        for (int kk = 0; kk < bs4; kk++) isOnGrid[kk] = isOnGridAux[kk];
                    }
                }
                int nNotOnGrid = 0;
                for (int kk = 0; kk < bs4; kk++) if (!isOnGrid[kk]) nNotOnGrid++;
                if (nNotOnGrid > 0 && scale > 0f)
                {
                    float id = 1f / scale;
                    for (int kk = 0; kk < bs4; kk++)
                    {
                        uint u = 0;
                        for (int i = 0; i < 4; i++)
                            u |= (uint)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[4 * kk + i] - 1f)))) << (3 * i);
                        int mi = g.Map[(int)u];
                        int gridIndex = mi >= 0 ? mi : GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 4 * kk, scale, L);
                        for (int i = 0; i < 4; i++) L[4 * kk + i] = (sbyte)((g.Levels[gridIndex * g.Dim + i] - 1) / 2);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < bs; i++) { float w = weight[i], q = 2 * L[i] + 1; sumqx += w * xval[i] * q; sumq2 += w * q * q; }
                    if (sumq2 > 0f) scale = sumqx / sumq2;
                }
                if (scale < 0f)
                {
                    scale = -scale;
                    for (int kk = 0; kk < bs8; kk++) blockSigns[kk] = (byte)~blockSigns[kk];
                }
                for (int kk = 0; kk < bs4; kk++)
                {
                    uint u = 0;
                    for (int i = 0; i < 4; i++) u |= (uint)L[4 * kk + i] << (3 * i);
                    int gridIndex = g.Map[(int)u];
                    qs[bs4 * ib + kk] = (byte)gridIndex;
                    qh[(bs4 * ib + kk) / 8] |= (byte)((gridIndex >> 8) << ((bs4 * ib + kk) % 8));
                }
                for (int kk = 0; kk < bs8; kk++) signs[bs8 * ib + kk] = blockSigns[kk];
                scales[ib] = scale;
                if (scale > maxScale) maxScale = scale;
            }

            *(ushort*)b = 0;
            if (maxScale > 0f)
            {
                float d = maxScale / 31f;
                *(ushort*)b = GgmlMath.F32ToF16(d * 1.033f);
                float id = 1f / d;
                for (int ib = 0; ib < QK / bs; ib += 2)
                {
                    int l1 = NearestInt(0.5f * (id * scales[ib] - 1f)); l1 = Math.Max(0, Math.Min(15, l1));
                    int l2 = NearestInt(0.5f * (id * scales[ib + 1] - 1f)); l2 = Math.Max(0, Math.Min(15, l2));
                    scalesOut[ib / 2] = (byte)(l1 | (l2 << 4));
                }
            }
            for (int j = 0; j < 64; j++) b[2 + j] = qs[j];
            for (int j = 0; j < 8; j++) b[66 + j] = qh[j];
            for (int j = 0; j < 32; j++) b[74 + j] = signs[j];
            for (int j = 0; j < 4; j++) b[106 + j] = scalesOut[j];
        }
    }

    /// <summary>IQ2_S: ~2.56 bpw, super-block 256.</summary>
    /// <summary>IQ2_S: ~2.56 bpw, super-block 256. Uses the 0.25*sigma2 + x^2 weight
    /// (the C _ref path passes no importance matrix).</summary>
    public static void IQ2_S(float* x, byte* y, long k)
    {
        const int QK = 256, kMaxQ = 3;
        var g = GgmlIqCodebooks.IQ2S; // 2-bit, grid 1024
        int nb = (int)(k / QK);

        var scales = new float[QK / 16];
        var weight = new float[16];
        var waux = new float[16];
        var xval = new float[16];
        sbyte[] L = new sbyte[16];
        sbyte[] Laux = new sbyte[16];
        sbyte[] LauxPrev = new sbyte[16];
        var isOnGrid = new bool[2];
        var isOnGridAux = new bool[2];
        var isOnGridPrev = new bool[2];
        var blockSigns = new byte[2];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq2SBsz;
            var qs = new byte[64];
            var qh = new byte[8];
            var scalesOut = new byte[8];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = 2f * sumx2 / QK;

            for (int ib = 0; ib < QK / 16; ib++)
            {
                float* xb = xbl + 16 * ib;
                for (int i = 0; i < 16; i++) weight[i] = 0.25f * sigma2 + xb[i] * xb[i];
                for (int i = 0; i < 16; i++) waux[i] = MathF.Sqrt(weight[i]);
                for (int kk = 0; kk < 2; kk++)
                {
                    byte s = 0;
                    for (int i = 0; i < 8; i++)
                    {
                        if (xb[8 * kk + i] >= 0f) xval[8 * kk + i] = xb[8 * kk + i];
                        else { xval[8 * kk + i] = -xb[8 * kk + i]; s |= (byte)(1 << i); }
                    }
                    blockSigns[kk] = s;
                }
                float max = xval[0];
                for (int i = 1; i < 16; i++) if (xval[i] > max) max = xval[i];
                Array.Fill(L, (sbyte)0);
                if (max < GroupMaxEpsIq2S) { scales[ib] = 0f; continue; }

                float best = 0f;
                float scale = max / (2 * kMaxQ - 1);
                isOnGrid[0] = isOnGrid[1] = true;
                for (int ist = -9; ist <= 9; ist++)
                {
                    float id = (2 * kMaxQ - 1 + ist * 0.1f) / max;
                    float thisScale = 1f / id;
                    for (int kk = 0; kk < 2; kk++)
                    {
                        for (int i = 0; i < 8; i++)
                            Laux[8 * kk + i] = (sbyte)Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[8 * kk + i] - 1f))));
                        uint u = 0;
                        for (int i = 0; i < 8; i++) u |= (uint)Laux[8 * kk + i] << (2 * i);
                        int mi = g.Map[(int)u];
                        isOnGridAux[kk] = mi >= 0;
                        if (mi < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 8 * kk, thisScale, Laux);
                    }
                    if (ist > -9 && MemoryEqual(Laux, LauxPrev, 16)
                        && isOnGridAux[0] == isOnGridPrev[0] && isOnGridAux[1] == isOnGridPrev[1]) continue;
                    Array.Copy(Laux, LauxPrev, 16);
                    isOnGridPrev[0] = isOnGridAux[0]; isOnGridPrev[1] = isOnGridAux[1];
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 16; i++) { float w = weight[i], q = 2 * Laux[i] + 1; sumqx += w * xval[i] * q; sumq2 += w * q * q; }
                    if (sumq2 > 0f && sumqx * sumqx > best * sumq2)
                    {
                        scale = sumqx / sumq2; best = scale * sumqx;
                        Array.Copy(Laux, L, 16);
                        isOnGrid[0] = isOnGridAux[0]; isOnGrid[1] = isOnGridAux[1];
                    }
                }
                int nNotOnGrid = 0;
                for (int kk = 0; kk < 2; kk++) if (!isOnGrid[kk]) nNotOnGrid++;
                if (nNotOnGrid > 0 && scale > 0f)
                {
                    float id = 1f / scale;
                    for (int kk = 0; kk < 2; kk++)
                    {
                        if (isOnGrid[kk]) continue;
                        uint u = 0;
                        for (int i = 0; i < 8; i++)
                        {
                            int l = Math.Max(0, Math.Min(kMaxQ - 1, NearestInt(0.5f * (id * xval[8 * kk + i] - 1f))));
                            u |= (uint)l << (2 * i);
                            L[8 * kk + i] = (sbyte)l;
                        }
                        int mi = g.Map[(int)u];
                        if (mi < 0)
                            GgmlIqCodebooks.FindNeighbour(g, (int)u, xval, waux, 8 * kk, scale, L);
                    }
                    float sumqx = 0f, sumq2 = 0f;
                    for (int i = 0; i < 16; i++) { float w = weight[i], q = 2 * L[i] + 1; sumqx += w * xval[i] * q; sumq2 += w * q * q; }
                    if (sumq2 > 0f) scale = sumqx / sumq2;
                }
                if (scale < 0f)
                {
                    scale = -scale;
                    for (int kk = 0; kk < 2; kk++) blockSigns[kk] = (byte)~blockSigns[kk];
                }
                for (int kk = 0; kk < 2; kk++)
                {
                    uint u = 0;
                    for (int i = 0; i < 8; i++) u |= (uint)L[8 * kk + i] << (2 * i);
                    int gridIndex = g.Map[(int)u];
                    int i8 = 2 * ib + kk;
                    qs[i8] = (byte)gridIndex;
                    qh[i8 / 4] |= (byte)((gridIndex >> 8) << (2 * (i8 % 4)));
                    qs[QK / 8 + i8] = blockSigns[kk];
                }
                scales[ib] = scale;
                if (scale > maxScale) maxScale = scale;
            }

            *(ushort*)b = 0;
            if (maxScale > 0f)
            {
                float d = maxScale / 31f;
                *(ushort*)b = GgmlMath.F32ToF16(d * 0.9875f);
                float id = 1f / d;
                for (int ib = 0; ib < QK / 16; ib++)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1f));
                    l = Math.Max(0, Math.Min(15, l));
                    if (ib % 2 == 0) scalesOut[ib / 2] = (byte)l;
                    else scalesOut[ib / 2] |= (byte)(l << 4);
                }
            }
            for (int j = 0; j < 64; j++) b[2 + j] = qs[j];
            for (int j = 0; j < 8; j++) b[66 + j] = qh[j];
            for (int j = 0; j < 8; j++) b[74 + j] = scalesOut[j];
        }
    }

    /// <summary>IQ4_XS: ~4 bpw, super-block 256, 136 bytes/block.</summary>
    public static void IQ4_XS(float* x, byte* y, long k)
    {
        const int qk = 256, bsz = 136;
        int nb = (int)(k / qk);
        byte[] L = new byte[qk];
        float[] weight = new float[32];
        float[] scales = new float[qk / 32];
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            fixed (byte* Lp = L)
                Iq4NlImpl(qk, 32, x + i * qk, y + b, y + b + 8, (ushort*)(y + b + 2), y + b + 4, scales, weight, Lp, KValuesIq4nl, 7);
        }
    }

    /// <summary>IQ1_M: ~1.75 bpw, super-block 256.</summary>
    /// <summary>IQ1_M: ~1.75 bpw, super-block 256. Uses squared-magnitude weights (the C _ref
    /// path passes no importance matrix).</summary>
    public static void IQ1_M(float* x, byte* y, long k)
    {
        const int QK = 256, blockSize = 16;
        const float Delta = 0.125f;
        var g = GgmlIqCodebooks.IQ1;
        int nb = (int)(k / QK);
        var xP = new[] { -1f + Delta, Delta, 1f + Delta };
        var xM = new[] { -1f - Delta, -Delta, 1f - Delta };
        var masks = new byte[] { 0x00, 0x80, 0x08, 0x88 };

        var scales = new float[QK / blockSize];
        var weight = new float[blockSize];
        sbyte[] L = new sbyte[blockSize];
        var index = new ushort[blockSize / 8];
        var shifts = new sbyte[QK / blockSize];

        var order = new (float v, int i)[blockSize];
        var px = new float[2][] { new float[blockSize + 1], new float[blockSize + 1] };
        var pw = new float[2][] { new float[blockSize + 1], new float[blockSize + 1] };
        var sumqx = new float[4];
        var sumq2 = new float[4];

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* b = y + (long)ibl * Iq1MBsz;
            var qs = new byte[32];
            var qh = new byte[16];
            var sc = new ushort[4];
            float maxScale = 0f;
            float* xbl = x + ibl * QK;
            float sumx2 = 0f;
            for (int i = 0; i < QK; i++) sumx2 += xbl[i] * xbl[i];
            float sigma2 = 2f * sumx2 / QK;

            for (int ib = 0; ib < QK / blockSize; ib++)
            {
                float* xb = xbl + blockSize * ib;
                for (int i = 0; i < blockSize; i++) weight[i] = xb[i] * xb[i];
                float max = Math.Abs(xb[0]);
                for (int i = 1; i < blockSize; i++) if (Math.Abs(xb[i]) > max) max = Math.Abs(xb[i]);
                if (max < GroupMaxEpsIq1M)
                {
                    scales[ib] = 0f; shifts[ib] = 0; Array.Fill(L, (sbyte)1); continue;
                }
                for (int j = 0; j < blockSize; j++) order[j] = (xb[j], j);
                Array.Sort(order, (a, b2) => a.v.CompareTo(b2.v));
                int besti1 = -1, besti2 = -1, bestK = -1;
                float bestScore = float.NegativeInfinity, scale = max;
                for (int h = 0; h < 2; h++) { px[h][0] = 0f; pw[h][0] = 0f; }
                for (int j = 0; j < blockSize; j++)
                {
                    int i = order[j].i;
                    int hh = i < blockSize / 2 ? 0 : 1;
                    px[hh][j + 1] = px[hh][j] + weight[i] * xb[i];
                    px[1 - hh][j + 1] = px[1 - hh][j];
                    pw[hh][j + 1] = pw[hh][j] + weight[i];
                    pw[1 - hh][j + 1] = pw[1 - hh][j];
                }
                float txs0 = px[0][blockSize], txs1 = px[1][blockSize];
                float tws0 = pw[0][blockSize], tws1 = pw[1][blockSize];
                float p2 = xP[2], m2 = xM[2];
                float cp1 = xP[0] * xP[0] - xP[1] * xP[1];
                float cp2 = xP[1] * xP[1] - xP[2] * xP[2];
                float cm1 = xM[0] * xM[0] - xM[1] * xM[1];
                float cm2 = xM[1] * xM[1] - xM[2] * xM[2];
                for (int i1 = 0; i1 <= blockSize; i1++)
                    for (int i2 = i1; i2 <= blockSize; i2++)
                    {
                        float sx0 = px[0][i1] + px[0][i2];
                        float sx1 = px[1][i1] + px[1][i2];
                        float qxp0 = txs0 * p2 - sx0, qxm0 = txs0 * m2 - sx0;
                        float qxp1 = txs1 * p2 - sx1, qxm1 = txs1 * m2 - sx1;
                        float q2p0 = tws0 * p2 * p2 + pw[0][i1] * cp1 + pw[0][i2] * cp2;
                        float q2m0 = tws0 * m2 * m2 + pw[0][i1] * cm1 + pw[0][i2] * cm2;
                        float q2p1 = tws1 * p2 * p2 + pw[1][i1] * cp1 + pw[1][i2] * cp2;
                        float q2m1 = tws1 * m2 * m2 + pw[1][i1] * cm1 + pw[1][i2] * cm2;
                        sumqx[0] = qxp0 + qxp1; sumqx[1] = qxp0 + qxm1; sumqx[2] = qxm0 + qxp1; sumqx[3] = qxm0 + qxm1;
                        sumq2[0] = q2p0 + q2p1; sumq2[1] = q2p0 + q2m1; sumq2[2] = q2m0 + q2p1; sumq2[3] = q2m0 + q2m1;
                        for (int kk = 0; kk < 4; kk++)
                            if (sumq2[kk] > 0f && sumqx[kk] * sumqx[kk] > bestScore * sumq2[kk])
                            {
                                scale = sumqx[kk] / sumq2[kk]; bestScore = scale * sumqx[kk];
                                besti1 = i1; besti2 = i2; bestK = kk;
                            }
                    }
                if (besti1 < 0 || besti2 < 0 || bestK < 0)
                {
                    scales[ib] = 0f; shifts[ib] = 0; Array.Fill(L, (sbyte)1); continue;
                }
                for (int j = 0; j < besti1; j++) L[order[j].i] = 0;
                for (int j = besti1; j < besti2; j++) L[order[j].i] = 1;
                for (int j = besti2; j < blockSize; j++) L[order[j].i] = 2;
                if (scale < 0f)
                {
                    for (int j = 0; j < blockSize; j++) L[j] = (sbyte)(2 - L[j]);
                    scale = -scale;
                    bestK = bestK == 0 ? 3 : bestK == 1 ? 2 : bestK == 2 ? 1 : 0;
                }
                bool allOnGrid = true;
                var xorig = new float[blockSize];
                for (int j = 0; j < blockSize; j++) xorig[j] = xb[j];
                for (int kk = 0; kk < blockSize / 8; kk++)
                {
                    float[] xx = kk == 0 ? (bestK < 2 ? xP : xM) : (bestK % 2 == 0 ? xP : xM);
                    uint u = 0;
                    for (int j = 0; j < 8; j++) u |= (uint)L[8 * kk + j] << (2 * j);
                    int mi = g.Map[(int)u];
                    int gridIndex;
                    if (mi >= 0) gridIndex = mi;
                    else { allOnGrid = false; gridIndex = GgmlIqCodebooks.FindNeighbourIq1(g, (int)u, xorig, weight, 8 * kk, scale, xx, L); }
                    index[kk] = (ushort)gridIndex;
                }
                if (!allOnGrid)
                {
                    float sumqxf = 0f, sumq2f = 0f;
                    for (int kk = 0; kk < blockSize / 8; kk++)
                    {
                        float[] xx = kk == 0 ? (bestK < 2 ? xP : xM) : (bestK % 2 == 0 ? xP : xM);
                        for (int j = 0; j < 8; j++)
                        {
                            float w = weight[8 * kk + j];
                            float q = xx[(g.Levels[index[kk] * g.Dim + j] - 1) / 2];
                            sumqxf += w * q * xb[8 * kk + j];
                            sumq2f += w * q * q;
                        }
                    }
                    if (sumqxf > 0f && sumq2f > 0f) scale = sumqxf / sumq2f;
                }
                qs[2 * ib + 0] = (byte)index[0];
                qs[2 * ib + 1] = (byte)index[1];
                qh[ib] = (byte)((index[0] >> 8) | ((index[1] >> 8) << 4));
                scales[ib] = scale;
                shifts[ib] = (sbyte)bestK;
                if (scale > maxScale) maxScale = scale;
            }

            if (maxScale > 0f)
            {
                float d = maxScale / 15f;
                float id = 1f / d;
                float sumqxf = 0f, sumq2f = 0f;
                for (int ib = 0; ib < QK / blockSize; ib++)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1f));
                    l = Math.Max(0, Math.Min(7, l));
                    sc[ib / 4] |= (ushort)(l << (3 * (ib % 4)));
                    qh[ib] |= masks[shifts[ib]];
                    float* xb = xbl + blockSize * ib;
                    for (int i = 0; i < blockSize; i++) weight[i] = xb[i] * xb[i];
                    for (int kk = 0; kk < blockSize / 8; kk++)
                    {
                        float[] xx = kk == 0 ? (shifts[ib] < 2 ? xP : xM) : (shifts[ib] % 2 == 0 ? xP : xM);
                        int idxk = qs[2 * ib + kk] + ((qh[ib] << (8 - 4 * kk)) & 0x700);
                        for (int j = 0; j < 8; j++)
                        {
                            float w = weight[8 * kk + j];
                            float q = xx[(g.Levels[idxk * g.Dim + j] - 1) / 2] * (2 * l + 1);
                            sumqxf += w * q * xb[8 * kk + j];
                            sumq2f += w * q * q;
                        }
                    }
                }
                if (sumq2f > 0f) d = sumqxf / sumq2f;
                ushort s16 = GgmlMath.F32ToF16(d * 1.1125f); // fudge factor
                sc[0] |= (ushort)((s16 & 0x000f) << 12);
                sc[1] |= (ushort)((s16 & 0x00f0) << 8);
                sc[2] |= (ushort)((s16 & 0x0f00) << 4);
                sc[3] |= (ushort)((s16 & 0xf000) << 0);
            }
            for (int j = 0; j < 32; j++) b[j] = qs[j];
            for (int j = 0; j < 16; j++) b[32 + j] = qh[j];
            for (int j = 0; j < 4; j++) *(ushort*)(b + 48 + 2 * j) = sc[j];
        }
    }

    // ---- MXFP4 / NVFP4 ---------------------------------------------------------

    // ggml_e8m0_to_fp32_half (E8M0 scale) and floor(log2) for the E8M0 exponent.
    private static float E8M0Scale(byte e)
    {
        uint bits = e < 2 ? 0x00200000u << e : (uint)(e - 1) << 23;
        return BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);
    }

    private static int FloorLog2(float v)
    {
        uint u = BitConverter.ToUInt32(BitConverter.GetBytes(v));
        int exp = (int)((u >> 23) & 0xFF);
        if (exp != 0) return exp - 127;
        int man = (int)(u & 0x7FFFFF);
        if (man == 0) return -128;
        int m = man, lead = 0;
        while ((m & 0x400000) == 0) { m <<= 1; lead++; }
        return -127 - lead;
    }

    /// <summary>MXFP4: microscaling FP4, block 32, 17 bytes/block.</summary>
    public static void MXFP4(float* x, byte* y, long k)
    {
        const int qk = 32, bsz = 17;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            float amax = 0f;
            for (int j = 0; j < qk; j++) amax = Math.Max(amax, Math.Abs(x[i * qk + j]));
            byte e = amax > 0f ? (byte)(FloorLog2(amax) - 2 + 127) : (byte)0;
            float d = E8M0Scale(e);
            y[b] = e;
            for (int j = 0; j < qk / 2; j++)
            {
                byte x0 = BestIndexMxfp4(x[i * qk + j], d);
                byte x1 = BestIndexMxfp4(x[i * qk + 16 + j], d);
                y[b + 1 + j] = (byte)(x0 | (x1 << 4));
            }
        }
    }

    /// <summary>NVFP4: NVIDIA FP4, block 64, 36 bytes/block.</summary>
    public static void NVFP4(float* x, byte* y, long k)
    {
        const int qk = 64, sub = 16, nsub = 4, bsz = 36;
        int nb = (int)(k / qk);
        for (int i = 0; i < nb; i++)
        {
            int b = i * bsz;
            for (int s = 0; s < nsub; s++)
            {
                int off = i * qk + s * sub;
                float amax = 0f;
                for (int j = 0; j < sub; j++) amax = Math.Max(amax, Math.Abs(x[off + j]));
                byte ue = Fp32ToUe4M3(amax / 6f);
                y[b + s] = ue;
                float d = Ue4M3ToFloat(ue);
                for (int j = 0; j < sub / 2; j++)
                {
                    byte x0 = BestIndexMxfp4(x[off + j], d);
                    byte x1 = BestIndexMxfp4(x[off + 8 + j], d);
                    y[b + 4 + s * 8 + j] = (byte)(x0 | (x1 << 4));
                }
            }
        }
    }
}