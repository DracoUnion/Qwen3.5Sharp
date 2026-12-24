// Runtime-built IQ codebooks, mirroring llama.cpp's iq2xs_init_impl / iq3xs_init_impl.
//
// The dequant path (GgmlDequant) uses the *static* dequant codebooks in
// GgmlDequantTables. The quantize path, however, builds its own codebook from
// the kgrid tables at init time: a packed grid, a "map" from a quant pattern to
// the nearest grid point, and a neighbour list for patterns that fall off the
// grid. We build those lazily, once per family, in managed arrays.
namespace Flygon.Ggml.Kernel;

/// <summary>A lazily-built IQ codebook: packed grid, pattern->grid map and the
/// off-grid neighbour lists that <see cref="GgmlIqCodebooks"/> exposes.</summary>
internal sealed class IqGrid
{
    /// <summary>Odd-byte levels: <c>Levels[gridIndex*Dim + i]</c> = the packed (2*l+1) value.</summary>
    public int[] Levels = new int[0];

    /// <summary><c>Map[pattern]</c> is the grid index for on-grid patterns, or
    /// <c>-(offset+1)</c> pointing into <see cref="Neighbours"/> for off-grid ones.</summary>
    public int[] Map = new int[0];

    /// <summary>Concatenated neighbour lists. For an off-grid pattern <c>u</c> with
    /// <c>offset = -Map[u]-1</c>, <c>Neighbours[offset]</c> is the count and
    /// <c>Neighbours[offset+1..]</c> are the grid indices, sorted by (dist, index).</summary>
    public ushort[] Neighbours = new ushort[0];

    public int Dim;      // 8 for the 2-bit/1-bit families, 4 for the 3-bit family.
    public int GridSize; // number of grid points.
}

internal static class GgmlIqCodebooks
{
    // One lazily-built codebook per family. IQ1_S and IQ1_M share the 1-bit codebook.
    private static IqGrid? _iq2xxs, _iq2xs, _iq2s, _iq1, _iq3xxs, _iq3s;

    public static IqGrid IQ2XXS => _iq2xxs ??= Build2Bit(GgmlQuantTables.Kgid2Bit256,  256,  2);
    public static IqGrid IQ2XS  => _iq2xs  ??= Build2Bit(GgmlQuantTables.Kgid2Bit512,  512,  2);
    public static IqGrid IQ2S   => _iq2s   ??= Build2Bit(GgmlQuantTables.Kgid2Bit1024, 1024, 1);
    public static IqGrid IQ1    => _iq1    ??= Build2Bit(GgmlQuantTables.Kgid1Bit2048,  2048, 3);
    public static IqGrid IQ3XXS => _iq3xxs ??= Build3Bit(GgmlQuantTables.Kgid3Bit256,  256,  2);
    public static IqGrid IQ3S   => _iq3s   ??= Build3Bit(GgmlQuantTables.Kgid3Bit512,  512,  3);

    // 2-bit / 1-bit families: 8 levels of 2 bits each (1-bit uses levels 0/1 only),
    // 16-bit pattern index but only 43692 slots are reachable (the D4-lattice bound).
    private static IqGrid Build2Bit(ushort[] kgrid, int gridSize, int nwant)
        => Build(kgrid, gridSize, dim: 8, bitsPerLevel: 2, kmapSize: 43692, nwant);

    // 3-bit family: 4 levels of 3 bits each, 12-bit pattern index (4096 slots).
    private static IqGrid Build3Bit(ushort[] kgrid, int gridSize, int nwant)
        => Build(kgrid, gridSize, dim: 4, bitsPerLevel: 3, kmapSize: 4096, nwant);

    private static IqGrid Build(ushort[] kgrid, int gridSize, int dim, int bitsPerLevel, int kmapSize, int nwant)
    {
        // 1. Packed grid: the odd-byte level (2*l+1) for every coordinate of every point.
        var levels = new int[gridSize * dim];
        for (int k = 0; k < gridSize; k++)
            for (int i = 0; i < dim; i++)
                levels[k * dim + i] = 2 * ((kgrid[k] >> (bitsPerLevel * i)) & ((1 << bitsPerLevel) - 1)) + 1;

        // 2. Map every on-grid pattern to its point.
        var map = new int[kmapSize];
        Array.Fill(map, -1);
        for (int k = 0; k < gridSize; k++)
        {
            int u = 0;
            for (int i = 0; i < dim; i++) u |= ((levels[k * dim + i] - 1) / 2) << (bitsPerLevel * i);
            map[u] = k;
        }

        // 3. For each off-grid pattern, count how many grid points fall within the
        //    `nwant`-th nearest distinct distance. Two passes, exactly as the C does.
        int[] nPer = new int[kmapSize];
        int[] d2buf = new int[gridSize];
        int numNotInMap = 0, numNeighbours = 0;
        for (int i = 0; i < kmapSize; i++)
        {
            if (map[i] >= 0) { nPer[i] = 0; continue; }
            numNotInMap++;
            int threshold = CountNeighbours(i, levels, dim, bitsPerLevel, gridSize, nwant, d2buf);
            int n = 0;
            for (int j = 0; j < gridSize; j++) if (d2buf[j] <= threshold) n++;
            nPer[i] = n;
            numNeighbours += n;
        }

        // 4. Offsets: each off-grid pattern owns a (1 + n) slice of the neighbour array.
        int[] offsets = new int[kmapSize];
        int counter = 0;
        for (int i = 0; i < kmapSize; i++)
        {
            if (map[i] >= 0) { offsets[i] = -1; continue; }
            offsets[i] = counter;
            counter += 1 + nPer[i];
        }

        // 5. Fill the neighbour lists, recording (grid index) in (dist, index) order so
        //    the exact neighbour search below ties-break exactly like llama.cpp.
        var neighbours = new ushort[numNeighbours + numNotInMap];
        int[] packed = new int[gridSize];
        for (int i = 0; i < kmapSize; i++)
        {
            if (map[i] >= 0) continue;
            int threshold = CountNeighbours(i, levels, dim, bitsPerLevel, gridSize, nwant, d2buf);
            for (int j = 0; j < gridSize; j++) packed[j] = (d2buf[j] << 12) | j;
            Array.Sort(packed);
            int local = offsets[i];
            map[i] = -(local + 1);
            int wp = local + 1;
            int cnt = 0;
            for (int j = 0; j < gridSize; j++)
            {
                int d2 = packed[j] >> 12;
                if (d2 > threshold) break;
                neighbours[wp++] = (ushort)(packed[j] & 0xFFF);
                cnt++;
            }
            neighbours[local] = (ushort)cnt;
        }

        return new IqGrid
        {
            Levels = levels,
            Map = map,
            Neighbours = neighbours,
            Dim = dim,
            GridSize = gridSize,
        };
    }

    // Squared distance of pattern `i` to the nearest `nwant` grid points; fills d2buf and
    // returns the distance threshold (the nwant-th smallest distinct value).
    private static int CountNeighbours(int i, int[] levels, int dim, int bitsPerLevel, int gridSize,
        int nwant, int[] d2buf)
    {
        int lvlMask = (1 << bitsPerLevel) - 1;
        for (int j = 0; j < gridSize; j++)
        {
            int d2 = 0;
            for (int kk = 0; kk < dim; kk++)
            {
                int cand = 2 * ((i >> (bitsPerLevel * kk)) & lvlMask) + 1;
                int diff = cand - levels[j * dim + kk];
                d2 += diff * diff;
            }
            d2buf[j] = d2;
        }
        // The nwant smallest distinct distances (nwant <= 3, so a handful of min-scans).
        int[] distinct = new int[nwant];
        int nd = 0;
        for (int pass = 0; pass < nwant; pass++)
        {
            int floor = pass == 0 ? -1 : distinct[pass - 1];
            int m = int.MaxValue;
            for (int j = 0; j < gridSize; j++) if (d2buf[j] > floor && d2buf[j] < m) m = d2buf[j];
            if (m == int.MaxValue) break;
            distinct[nd++] = m;
        }
        return distinct[nd - 1];
    }

    // ---- exact nearest-neighbour search (the llama.cpp "find best neighbour" fallback) ----

    // 2-bit / 3-bit families: minimise Σ w_i*(scale*q_i - val_i)^2 over the pattern's neighbours,
    // where q_i is the packed (2*l+1) grid level. L receives the winning (0-based) levels.
    public static int FindNeighbour(IqGrid g, int u, float[] val, float[] weight, int off, float scale, sbyte[] L)
    {
        int offset = -g.Map[u] - 1;
        int num = g.Neighbours[offset];
        float best = float.MaxValue;
        int gridIndex = -1;
        for (int j = 1; j <= num; j++)
        {
            int gi = g.Neighbours[offset + j];
            float d2 = 0f;
            for (int i = 0; i < g.Dim; i++)
            {
                float diff = scale * g.Levels[gi * g.Dim + i] - val[off + i];
                d2 += weight[off + i] * diff * diff;
            }
            if (d2 < best) { best = d2; gridIndex = gi; }
        }
        for (int i = 0; i < g.Dim; i++) L[off + i] = (sbyte)((g.Levels[gridIndex * g.Dim + i] - 1) / 2);
        return gridIndex;
    }

    // The 1-bit family scores candidates through the xg quant-value table (xg[level]) instead of
    // the packed level directly.
    public static int FindNeighbourIq1(IqGrid g, int u, float[] val, float[] weight, int off,
        float scale, float[] xg, sbyte[] L)
    {
        int offset = -g.Map[u] - 1;
        int num = g.Neighbours[offset];
        float best = float.MaxValue;
        int gridIndex = -1;
        for (int j = 1; j <= num; j++)
        {
            int gi = g.Neighbours[offset + j];
            float d2 = 0f;
            for (int i = 0; i < g.Dim; i++)
            {
                float q = xg[(g.Levels[gi * g.Dim + i] - 1) / 2];
                float diff = scale * q - val[off + i];
                d2 += weight[off + i] * diff * diff;
            }
            if (d2 < best) { best = d2; gridIndex = gi; }
        }
        for (int i = 0; i < g.Dim; i++) L[off + i] = (sbyte)((g.Levels[gridIndex * g.Dim + i] - 1) / 2);
        return gridIndex;
    }
}
