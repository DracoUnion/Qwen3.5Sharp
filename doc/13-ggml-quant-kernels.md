# 13. GGUF 量化内核清单（`Qwen35Sharp.Ggml` 的 Dequant / Quant 内核）

> **读者导航（大白话）**：第 04/05 章讲的是 `Qwen35Sharp.Kernels`（GEMM/GEMV、panel 重打包那套）。
> 这一章讲的是**另一套**：`Qwen35Sharp.Ggml` 里的「按 GGUF 格式把一行数据在 `f32` 和量化块之间
> 来回转换」的底层内核——**反量化**（`byte → float`，把磁盘上的权重块还原成浮点，喂给前向）和
> **量化**（`float → byte`，把浮点压回量化块，供保存/量化模型用）。每一族格式就是一对同名函数，
> 全部逐位对照 llama.cpp 的 `ggml-quants.c` 移植。

```mermaid
graph LR
    subgraph 磁盘 / 内存
        B["GGUF 量化块<br/>(Q4_K / IQ3_S / NVFP4 …)"]
    end
    subgraph GgmlDequant.cs  反量化 byte→float
        D["GgmlDequant.X(type)"]
    end
    subgraph GgmlQuant.cs  量化 float→byte
        Q["GgmlQuant.X(type)"]
    end
    subgraph GgmlIqCodebooks.cs  运行时码本
        C["kgrid + map + neighbours"]
    end
    B --> D
    D --> F["f32 行 → 前向 / GEMM"]
    Q --> B
    C -. 供 IQ1/IQ2/IQ3 使用 .-> Q
```

---

## 13.1 分发入口：`GgmlTypeTraits`

每个 GGUF 类型到「反量化 / 量化 行内核」的映射集中在
`src/Qwen35Sharp.Ggml/Kernel/GgmlTypeTraits.cs`（对应 llama.cpp 的 `struct ggml_type_traits`）。
两个委托：

- `GgmlToFloat`　`byte* → float*`（反量化）
- `GgmlFromFloat`　`float* → byte*`（量化）

表里每条记录带 `BlckSize`（每块值数）、`TypeSize`（每块字节数）、`IsQuantized`，以及
`ToFloat` / `FromFloatRef` 两个委托。调用方（如 `Ops.Remap`）通过
`GgmlTypeTraits.Get(type).FromFloatRef` 取到对应内核。非量化类型（f32/f16/bf16/i8…）走
`ToF32Row` 等简单拷贝；量化类型逐一挂到 `GgmlDequant.*` 与 `GgmlQuant.*`。

---

## 13.2 内核总清单

26 种量化类型，**量化方向 26/26 全部实装**；**反量化方向 25/26**（仅 `Q8_1` 仍是 stub，见 13.7）。
「值/块」是每块覆盖的元素数（`qk`），「块字节」是磁盘上每块占的字节数（`bsz`）——两者与
`GgmlTypeTraits` 表一致。

| 类型 | 家族 | 值/块 | 块字节 | 反量化 | 量化 | 说明 |
|------|------|:----:|:-----:|:------:|:----:|------|
| `Q1_0`  | 基础 | 128 | 18 | ✓ | ✓ | 仅符号位 + 尺度 |
| `Q4_0`  | 基础 | 32 | 18 | ✓ | ✓ | 4-bit 单尺度 |
| `Q4_1`  | 基础 | 32 | 20 | ✓ | ✓ | 4-bit + min 修正 |
| `Q5_0`  | 基础 | 32 | 22 | ✓ | ✓ | 5-bit 单尺度（`qh` 高 5 位） |
| `Q5_1`  | 基础 | 32 | 24 | ✓ | ✓ | 5-bit + min |
| `Q8_0`  | 基础 | 32 | 34 | ✓ | ✓ | s8 单尺度 |
| `Q8_1`  | 基础 | 32 | 36 | ✗ | ✓ | 8-bit + min（反量化未移植） |
| `Q2_K`  | K | 256 | 84 | ✓ | ✓ | 超块，双尺度 |
| `Q3_K`  | K | 256 | 110 | ✓ | ✓ | |
| `Q4_K`  | K | 256 | 144 | ✓ | ✓ | 最常用 |
| `Q5_K`  | K | 256 | 176 | ✓ | ✓ | |
| `Q6_K`  | K | 256 | 210 | ✓ | ✓ | |
| `Q8_K`  | K | 256 | 292 | ✓ | ✓ | |
| `TQ1_0` | TQ | 256 | 54 | ✓ | ✓ | 三值（ternary）1-bit |
| `TQ2_0` | TQ | 256 | 66 | ✓ | ✓ | 三值 2-bit |
| `IQ1_S` | IQ 网格 | 256 | 50 | ✓ | ✓ | 1.56 bpw，需重要性矩阵 |
| `IQ1_M` | IQ 网格 | 256 | 56 | ✓ | ✓ | 1.75 bpw |
| `IQ2_XXS` | IQ 网格 | 256 | 66 | ✓ | ✓ | 2-bit D4 码本，需重要性矩阵 |
| `IQ2_XS` | IQ 网格 | 256 | 74 | ✓ | ✓ | 2.3 bpw，需重要性矩阵 |
| `IQ2_S` | IQ 网格 | 256 | 82 | ✓ | ✓ | 2.56 bpw |
| `IQ3_XXS` | IQ 网格 | 256 | 98 | ✓ | ✓ | 3-bit D4 码本 |
| `IQ3_S` | IQ 网格 | 256 | 110 | ✓ | ✓ | 3.4 bpw |
| `IQ4_NL` | IQ 网格 | 32 | 18 | ✓ | ✓ | 非线性 4-bit 价目表 |
| `IQ4_XS` | IQ 网格 | 256 | 136 | ✓ | ✓ | 非线性 4-bit，256 超块 |
| `MXFP4` | FP4 | 32 | 17 | ✓ | ✓ | FP4 + E8M0 尺度 |
| `NVFP4` | FP4 | 64 | 36 | ✓ | ✓ | FP4 + FP8 尺度 |

> 位宽（bpw）随块尺寸与码本而定；上表给的是「值/块 × 块字节」的精确事实，bpw 由
> `8·块字节 / 值每块` 折算（含尺度/码本开销）。

---

## 13.3 各内核的作用（逐族）

方向约定：**反量化**读一个量化块、写回 `f32`；**量化**读 `f32`、写出量化块。两者函数同名。

### 基础 Q（`GgmlDequant`/`GgmlQuant` 同名 1:1）
- `Q1_0`：128 值共用一个 fp16 尺度，每个值只存 1 bit 符号。最省、最损。
- `Q4_0 / Q4_1`：32 值一块，`Q4_0` 单尺度，`Q4_1` 多一个 min 修正。
- `Q5_0 / Q5_1`：5-bit；高 5 位散布在 `qh` 字节里（`qh >> (j) << 4` 取低位那 1 位、`qh >> (j+12)` 取高位那 1 位）。
- `Q8_0`：s8 定点，单尺度，近乎 fp8；`Q8_1` 再带 min（反量化暂缺）。

### K 系（`Q2_K`…`Q8_K`，超块 256）
每块一个全局 `d/dmin`（fp16）+ 每 16/32 值一组 `scales/mins`（8-bit 或 fp 混合）。
量化共用助手 `MakeQkx2Quants / MakeQkx3Quants / MakeQxQuants`，反量化共用
`GetScaleMinK4`。质量/体积的最佳权衡，GGUF 权重最常见就是 Q4_K / Q5_K / Q6_K / Q8_K。

### 三值 TQ（`TQ1_0 / TQ2_0`）
每 256 超块，码字取值在 {−1,0,+1} 附近（三值）。`TQ1_0` 最省（~1.5 bpw）。

### 非线性价目表 IQ4（`IQ4_NL / IQ4_XS`）
4-bit 值映射到非均匀价目表 `KValuesIq4nl`（`{ -127,-104,…,113 }`），用 `BestIndexIq4nl`
取最近档；`Iq4NlImpl` 是两个共用体。`IQ4_NL` 32 值一块，`IQ4_XS` 256 超块。

### 网格 IQ（`IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S`）
这些不是均匀定点，而是把子块落到一个 **D4 晶格码本** 上（8 维 2-bit 或 4 维 3-bit 的
`kgrid`）。量化时要「最近点搜索」——见 13.4 码本子系统。反量化则查预生成好的解码码本
（`GgmlDequantTables` 里的 `Iq1sGrid / Iq2sGrid / Iq3sGrid …`，与量化用的运行时码本是
两套不同的表）。

### FP4 微缩（`MXFP4 / NVFP4`）
4-bit 浮点值（`e2m1`）配组尺度：`MXFP4` 用 E8M0 尺度（`E8M0Scale`，32 值一组），
`NVFP4` 用 FP8（UE4M3）尺度（`Fp32ToUe4M3`，64 值 / 4 个 16 子组）。

---

## 13.4 码本子系统（`GgmlIqCodebooks`，本清单的核心难点）

网格 IQ 的量化**不在反量化解码表上做**，而是运行时从 `kgrid` 表构建三样东西
（`GgmlIqCodebooks.cs`，逐值复刻 llama.cpp 的 `iq2xs_init_impl / iq3xs_init_impl`）：

```mermaid
graph TD
    K["kgrid 表<br/>(GgmlQuantTables, 自动抽取)"] --> G["① Levels<br/>打包的码点 (2·l+1)"]
    K --> M["② Map<br/>量化模式 → 码点索引<br/>(+idx 或 -(offset+1))"]
    K --> N["③ Neighbours<br/>离格点的邻域表<br/>(qsort 距离排序)"]
    M --> F["FindNeighbour / FindNeighbourIq1<br/>离格时最近点搜索"]
```

- **6 份码本**，惰性构建（首次用到才建，之后缓存）：`IQ2XXS`(256) / `IQ2XS`(512) /
  `IQ2S`(1024) / `IQ1`(2048, 1-bit，**IQ1_S 与 IQ1_M 共用**) / `IQ3XXS`(256, 3-bit) /
  `IQ3S`(512, 3-bit)。
- **构建步骤**：① 从 `kgrid` 解出每个码点的 8（或 4）个 level（存成 `Levels` 打包字节）；
  ② 把「码点自身的量化模式」写进 `Map`；③ 对每个**不在格上**的量化模式，qsort 出最近的
  `nwant` 个码点，计数存 `nPer`，前缀和定 `offset`，再写 `Neighbours`。`nwant` 依类型取
  1（IQ2_S）/ 2（IQ2_XXS、IQ2_XS、IQ3_XXS）/ 3（IQ1_S、IQ1_M、IQ3_S）。
- **最近点搜索**：`FindNeighbour`（2/3-bit，直接对打包 level 求加权和最小）与
  `FindNeighbourIq1`（1-bit，经 `xg` 量化值表打分）。都按「距离、再索引」排序遍历，
  与 C 参考的 tie-break 完全一致。

> 说明：C 里 `iq2_*` 用的是「缓存版」最近点（`iq2_find_best_neighbour_cached`）。它要么
> 回退到精确搜索、要么返回精确 argmin，二者结果相同，故这里直接实现**精确搜索**即可复现
> 完全一致的量化结果（省掉缓存层，行为不变）。

---

## 13.5 重要性矩阵（`quant_weights`）

`IQ2_XXS / IQ2_XS / IQ1_S` 在 C 参考里**必须**传入重要性矩阵（`--imatrix`）。对应 C#
提供两组重载：

| 形式 | 行为 |
|------|------|
| `GgmlQuant.IQ2_XXS(x, y, k)`（无权重） | 缺省用**全 1 均匀权重**，保证任何场景都能调用 |
| `GgmlQuant.IQ2_XXS(x, y, k, float* quantWeights)` | 传入真实重要性矩阵（`float[]` 与 `x` 同长） |

`IQ2_S / IQ3_XXS / IQ3_S / IQ1_M` 没有这个必填项——它们走 C 参考的「无权重」回退路径
（权重取 `x²`，或 IQ2_S 的 `0.25·σ² + x²`），无参版本即与之逐位一致。

---

## 13.6 底层原语（`GgmlMath`）

这些内核共用的数值工具（`GgmlMath.cs`）：

- `F32ToF16 / F16ToF32`、`Bf16ToF32 / F32ToBf16`：尺度/最小值的 fp16 打包还原。
- `NearestInt`：ggml 的「加 12582912 后截断」最近取整技巧（与 C 逐位一致）。
- `Fp32ToUe4M3 / Ue4M3ToFloat`：NVFP4 的 UE4M3 组尺度。
- `E8M0Scale / FloorLog2`：MXFP4 的 E8M0 尺度。

---

## 13.7 验证与已知差距

- **Golden 对照**（`tests/Qwen35Sharp.Tests/GgmlQuantTests.cs`）：对 19 种类型，用确定性
  向量 `x[i] = ((i % 13) − 6)/6` 做「C# 量化 → C# 反量化」，前 8 个值与 llama.cpp
  `quantize_row_*` + `dequantize_row_*` 的 C 参考逐值比对（容差 1e-3）。7 个网格 IQ 的
  C 参考由 `GgmlIqCodebooks` 的同款码本初始化 + `quantize_iq*` 生成；其中 3 个
  需权重的类型两侧都用全 1 权重，保证可比。当前 **19/19 通过**。
- **已知差距**：`GgmlDequant.Q8_1` 仍是 `throw new NotImplementedException`（反量化方向
  缺一个）。量化方向 `GgmlQuant.Q8_1` 已实装。`GgmlTypeTraits` 里已把 `Q8_1` 挂上，
  用到 8_1 反量化会触发该 stub——需要时按 `Q8_0` 补 min 修正即可补齐。
- **弃用枚举位**：`Q4_2 / Q4_3 / Q4_0_4_4 / …` 等在 `GgmlTypeTraits` 里标记为
  `DEPRECATED/REMOVED`，只为对齐 GGML 枚举序号，不提供内核。

---

## 13.8 文件清单

| 文件（`src/Qwen35Sharp.Ggml/Kernel/`） | 内容 |
|------|------|
| `GgmlDequant.cs` | 26 种类型的 `byte → float` 反量化（`Q8_1` 除外为 stub） |
| `GgmlDequantTables.cs` | 反量化用的静态解码码本（`KValuesIq4nl`、`Iq*sGrid`、`KSignsIq2xs` 等） |
| `GgmlQuant.cs` | 26 种类型的 `float → byte` 量化（含 7 个网格 IQ） |
| `GgmlQuantTables.cs` | 量化用的 `kgrid` 码本表（自动抽取自 llama.cpp） |
| `GgmlIqCodebooks.cs` | 6 份运行时码本（`Levels`/`Map`/`Neighbours`）+ 最近点搜索 |
| `GgmlTypeTraits.cs` | 类型 → 反量化/量化 内核的分发表（`BlckSize`/`TypeSize`） |
| `GgmlMath.cs` | fp16/bf16/UE4M3/E8M0/`NearestInt` 等数值原语 |
| `GgmlType.cs` / `GgmlGluOp.cs` / `GgmlOp.cs` … | 类型枚举与其余逐元素算子（非量化） |
