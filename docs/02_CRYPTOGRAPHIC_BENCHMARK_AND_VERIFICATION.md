# 02 — Cryptographic Benchmark, Anti-Bias Verification & Final S-Box Tables (`DCGWO-Logistic`)

## 1. Validity & 11+4 Metric Evaluation Framework

The proposed **`DCGWO-Logistic`** S-Box is evaluated against **2 mandatory validity checks**, **all 11 AES-128 primary benchmark metrics** from [`PROJECT_INSTRUCTIONS.md`](../PROJECT_INSTRUCTIONS.md), and **4 structural dispersion diagnostics** that prevent metric-gaming illusions.

### 1.1 Mandatory Validity Criteria
1. **Balanced (*Seimbang*):** Each of the 8 Boolean coordinate functions $f_0(x), \dots, f_7(x)$ contains exactly `128` zeros and `128` ones.
2. **Bijective (*Bijektif*):** All `256` integers in $[0, 255]$ appear exactly once (`unique_count == 256`), guaranteeing a unique inverse $S^{-1}$ such that $S^{-1}[S[x]] = x$.

### 1.2 Five Anti-Bias & Realism Safeguards
1. **Unbiased Multi-Seed Protocol ($M = 5$):** Evaluates 5 independent irrational chaotic seeds (`mean ± std`), and defines `Raw-Logistic` strictly as the **first single unoptimized permutation `W[1]`** (never best-of-$N$).
2. **Uniform 255-Mask Optimization (`CompNL_min` Transparency):** Reports both 8-coordinate `NL` and worst-case 255-component `CompNL_min` ($128 - 256\cdot\text{LAP}$) so coordinate `NL` is never inflated at the expense of linear cryptanalysis resistance.
3. **Full-Matrix `SAC_RMSE` & `BIC-SAC_RMSE` Reporting:** Scalar `|mean(SAC) - 0.5|` can artificially hit `0.00000` when $+0.10$ and $-0.10$ cells cancel out. We optimize and report full 64-cell `SAC_RMSE` and 28-pair `BIC-SAC_RMSE` around `0.5` (where an ideal random 8-bit function has $\sigma = \frac{0.5}{\sqrt{256}} = 0.03125$).
4. **Full 255-Mask Algebraic Degree (`CompAD_min`):** Verifies minimum ANF algebraic degree across **all 255 nonzero linear combinations**, not only the 8 coordinate bits.
5. **Fixed-Reference-Bound Non-Redundant TOPSIS (9 Independent Properties):** Maps the 9 non-redundant cryptographic properties (`NL`, `SAC_RMSE`, `BIC-NL`, `BIC-SAC_RMSE`, `LAP`, `DAP`, `CompAD_min`, `FP+OFP`, `TO`) against fixed cryptographic reference bounds `[worst_ref, ideal_ref]`, preventing tiny statistical noise from stretching to `0.0` vs. `1.0` and avoiding double-counting of `DU = 256 × DAP` and composite `SV`.

---

## 2. Unbiased 5-Seed Statistical Summary (`Mean ± Std`, $M = 5$)

| Metric | `Raw-Logistic` *(1-Draw Baseline)* | **`DCGWO-Logistic`** *(Proposed 5-Seed)* | **`AES-128 S-Box`** *(Primary Benchmark)* |
|---|---:|---:|---:|
| **NL** *(8 coords)* | `102.80 ± 0.48` | **`105.90 ± 0.86`** *(best `106.75`)* | `112.00` |
| **CompNL_min** *(255 masks)* | `90.00 ± 4.20` | **`104.00 ± 0.00`** *(5/5 seeds = `104`!)* | `112` |
| **SAC** *(mean)* | `0.49976 ± 0.00600` | **`0.50371 ± 0.00197`** | `0.50488` |
| **SAC_RMSE** *(64 cells)* | `0.04901 ± 0.00141` | **`0.03996 ± 0.00516`** *(best `0.03125`)* | `0.03173` |
| **BIC-NL** | `103.44 ± 0.36` | **`106.19 ± 0.27`** *(best `106.50`)* | `112.00` |
| **BIC-SAC** *(mean)* | `0.50278 ± 0.00178` | **`0.50233 ± 0.00373`** | `0.50460` |
| **BIC-SAC_RMSE** *(28 pairs)* | `0.01611 ± 0.00097` | **`0.01523 ± 0.00133`** | `0.01217` |
| **LAP** | `0.14844 ± 0.01639` | **`0.09375 ± 0.00000`** *(5/5 seeds!)* | `0.06250` |
| **DAP** | `0.04531 ± 0.00312` | **`0.03281 ± 0.00312`** *(4/5 hit `0.03125`)* | `0.01563` |
| **SV** *(lower = better)* | `33.76 ± 0.68` | **`27.92 ± 1.04`** *(best `26.76`)* | `16.01` |
| **DU** | `11.60 ± 0.80` | **`8.40 ± 0.80`** *(4/5 seeds hit `8`!)* | `4` |
| **AD** *(8 coords)* | `7.00 ± 0.00` | **`7.00 ± 0.00`** *(5/5 seeds!)* | `7` |
| **CompAD_min** *(255 masks)* | `6.20 ± 0.40` | **`6.80 ± 0.40`** *(4/5 seeds hit `7`!)* | `7` |
| **FP / OFP** | `1.80` / `1.20` | **`0.00` / `0.20`** *(4/5 hit `0/0`)* | `0` / `0` |
| **TO** *(Prouff 2005)* | `7.79931 ± 0.00920` | **`7.81446 ± 0.00630`** | `7.86005` |
| **Ref-TOPSIS ($C_i$)** | `0.5114 ± 0.0287` | **`0.6754 ± 0.0214`** *(best `0.7104`)* | **`0.7645`** |

---

## 3. Final Selected S-Box (`DCGWO-Logistic`, Seed `0.414213562`) vs. Standard AES-128

| # | Metric | `Raw-Logistic` *(Baseline)* | **Proposed `DCGWO-Logistic`** *(Final S-Box)* | **`AES-128 S-Box`** *(Benchmark)* | Honest Assessment vs. AES-128 |
|---|---|---:|---:|---:|---|
| — | **Balanced (`128/128`)** | `True` | **PASS (`True`)** | **PASS (`True`)** | **Equal (Valid)** |
| — | **Bijective (`256/256`)** | `True` | **PASS (`True`)** | **PASS (`True`)** | **Equal (Valid)** |
| **1** | **NL** *(8 coords mean)* | `102.25` | **`106.75`** *(`[108,106,106,108,108,106,104,108]`)* | `112.00` | **Close** *(high non-algebraic tier)* |
| *1b* | *CompNL_min (255 masks)* | `90` | **`104`** | `112` | **Close** *(published CPU ceiling)* |
| **2** | **SAC** *(mean)* | `0.50098` | **`0.50537`** | `0.50488` | **Comparable** *(within $1\sigma$ noise)* |
| *2b* | *SAC_RMSE (64 cells)* | `0.04933` | **`0.03125`** *(exact $\frac{0.5}{\sqrt{256}}$ floor!)* | `0.03173` | **Better / Ideal Binomial Floor** |
| **3** | **BIC-NL** *(28 pairs)* | `103.14` | **`106.50`** | `112.00` | **Close** |
| **4** | **BIC-SAC** *(mean)* | `0.50370` | **`0.50216`** | `0.50460` | **Comparable** *(within $1\sigma$ noise)* |
| *4b* | *BIC-SAC_RMSE (28 pairs)* | `0.01701` | **`0.01529`** | `0.01217` | **Close** |
| **5** | **LAP** | `0.14844` | **`0.09375`** *(`48 / 512`)* | `0.06250` *(`32 / 512`)* | **Close** |
| **6** | **DAP** | `0.04688` | **`0.03125`** *(`8 / 256`)* | `0.01563` *(`4 / 256`)* | **Close** |
| **7** | **SV** *(lower = better)* | `34.61182` | **`26.75753`** | `16.00949` | **Close** |
| **8** | **DU** | `12` | **`8`** | `4` | **Close** *(non-algebraic Pareto wall)* |
| **9** | **AD** *(8 coords)* | `7` | **`7`** *(all 8 bits = `7`)* | `7` | **Equal** |
| *9b* | *CompAD_min (255 masks)* | `6` | **`7`** *(all 255 masks = `7`!)* | `7` | **Equal** |
| **10** | **FP & OFP** | `3` FP, `1` OFP | **`0` FP, `0` OFP** | `0` FP, `0` OFP | **Equal** |
| **11** | **TO** *(Prouff 2005)* | `7.78676` | **`7.81912`** | `7.86005` | **Better** *(lower DPA leakage)* |
| — | **Ref-TOPSIS ($C_i$)** | `0.48266` | **`0.71041`** *(Mean Norm `0.7390`)* | **`0.76450`** *(Mean Norm `0.8481`)* | **Realistic (`#1 AES > #2 DCGWO >> Raw`)** |

---

## 4. Finalized `16 × 16` Proposed S-Box (`DCGWO-Logistic`, Seed `0.414213562`)

### 4.1 Forward S-Box $S$ — Hexadecimal (`results/best_sbox.csv`)
```text
      00 01 02 03 04 05 06 07 08 09 0A 0B 0C 0D 0E 0F
0x0_: C8 89 6C 4F 9C 54 71 6B 5A F4 3C F1 92 4C FA EE
0x1_: 19 50 38 0F 48 C3 DD A1 62 26 A9 09 2A 95 07 1E
0x2_: 6D B5 13 49 28 1B E2 B3 D6 E4 DB B9 7F CB 27 57
0x3_: F2 15 33 46 6F E1 E0 17 0D 94 D3 06 39 87 78 43
0x4_: 0A 25 CE FF 7C 21 EC 1F 65 8D 3F D7 24 63 73 AF
0x5_: AB 4D 7D 1A 86 2D 8E 8C B4 BD C4 F0 2B 66 32 AE
0x6_: 7E 0C E5 77 EB 16 9A 52 C0 79 C1 41 18 A2 BF 3B
0x7_: D4 93 55 FB 36 31 68 7B FC FE 5C 3A AA 56 BA D5
0x8_: 8B 4E 0E F3 59 47 30 03 E7 91 AD 2C B7 A6 0B C5
0x9_: 22 A0 11 D0 3E 42 7A 44 53 CF D2 10 F5 88 5E A5
0xA_: C2 58 D8 83 BB A4 67 2F 4B EF 34 45 5F 90 8A 1D
0xB_: CC F7 BC 40 E6 75 82 8F 9D 02 05 76 DF 29 DC 4A
0xC_: C7 D9 AC 85 98 F8 CA EA CD 61 FD ED 60 6A 99 5B
0xD_: BE B8 B6 F6 35 2E D1 69 B1 B2 64 74 1C 23 A7 6E
0xE_: 84 70 01 9B E9 C6 80 E8 9F DA 97 96 12 81 51 37
0xF_: 04 08 A3 72 3D A8 C9 14 20 5D F9 DE 9E 00 B0 E3
```

### 4.2 Forward S-Box $S$ — Decimal
```text
200, 137, 108,  79, 156,  84, 113, 107,  90, 244,  60, 241, 146,  76, 250, 238
 25,  80,  56,  15,  72, 195, 221, 161,  98,  38, 169,   9,  42, 149,   7,  30
109, 181,  19,  73,  40,  27, 226, 179, 214, 228, 219, 185, 127, 203,  39,  87
242,  21,  51,  70, 111, 225, 224,  23,  13, 148, 211,   6,  57, 135, 120,  67
 10,  37, 206, 255, 124,  33, 236,  31, 101, 141,  63, 215,  36,  99, 115, 175
171,  77, 125,  26, 134,  45, 142, 140, 180, 189, 196, 240,  43, 102,  50, 174
126,  12, 229, 119, 235,  22, 154,  82, 192, 121, 193,  65,  24, 162, 191,  59
212, 147,  85, 251,  54,  49, 104, 123, 252, 254,  92,  58, 170,  86, 186, 213
139,  78,  14, 243,  89,  71,  48,   3, 231, 145, 173,  44, 183, 166,  11, 197
 34, 160,  17, 208,  62,  66, 122,  68,  83, 207, 210,  16, 245, 136,  94, 165
194,  88, 216, 131, 187, 164, 103,  47,  75, 239,  52,  69,  95, 144, 138,  29
204, 247, 188,  64, 230, 117, 130, 143, 157,   2,   5, 118, 223,  41, 220,  74
199, 217, 172, 133, 152, 248, 202, 234, 205,  97, 253, 237,  96, 106, 153,  91
190, 184, 182, 246,  53,  46, 209, 105, 177, 178, 100, 116,  28,  35, 167, 110
132, 112,   1, 155, 233, 198, 128, 232, 159, 218, 151, 150,  18, 129,  81,  55
  4,   8, 163, 114,  61, 168, 201,  20,  32,  93, 249, 222, 158,   0, 176, 227
```

### 4.3 Inverse S-Box $S^{-1}$ — Hexadecimal (`results/best_inv_sbox.csv`)
```text
      00 01 02 03 04 05 06 07 08 09 0A 0B 0C 0D 0E 0F
0x0_: FD E2 B9 87 F0 BA 3B 1E F1 1B 40 8E 61 38 82 13
0x1_: 9B 92 EC 22 F7 31 65 37 6C 10 53 25 DC AF 1F 47
0x2_: F8 45 90 DD 4C 41 19 2E 24 BD 1C 5C 8B 55 D5 A7
0x3_: 86 75 5E 32 AA D4 74 EF 12 3C 7B 6F 0A F4 94 4A
0x4_: B3 6B 95 3F 97 AB 33 85 14 23 BF A8 0D 51 81 03
0x5_: 11 EE 67 98 05 72 7D 2F A1 84 08 CF 7A F9 9E AC
0x6_: CC C9 18 4D DA 48 5D A6 76 D7 CD 07 02 20 DF 34
0x7_: E1 06 F3 4E DB B5 BB 63 3E 69 96 77 44 52 60 2C
0x8_: E6 ED B6 A3 E0 C3 54 3D 9D 01 AE 80 57 49 56 B7
0x9_: AD 89 0C 71 39 1D EB EA C4 CE 66 E3 04 B8 FC E8
0xA_: 91 17 6D F2 A5 9F 8D DE F5 1A 7C 50 C2 8A 5F 4F
0xB_: FE D8 D9 27 58 21 D2 8C D1 2B 7E A4 B2 59 D0 6E
0xC_: 68 6A A0 15 5A 8F E5 C0 00 F6 C6 2D B0 C8 42 99
0xD_: 93 D6 9A 3A 70 7F 28 4B A2 C1 E9 2A BE 16 FB BC
0xE_: 36 35 26 FF 29 62 B4 88 E7 E4 C7 64 46 CB 0F A9
0xF_: 5B 0B 30 83 09 9C D3 B1 C5 FA 0E 73 78 CA 79 43
```
