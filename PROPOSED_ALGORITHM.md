# Proposed Algorithm Specification: Discrete Logistic-Chaotic Grey Wolf Optimizer v2 (DCGWO-Logistic)

> **Finalized Detailed Documentation Index (`docs/`):**
> - **[`docs/01_DCGWO_V2_MATHEMATICAL_FORMULATION.md`](docs/01_DCGWO_V2_MATHEMATICAL_FORMULATION.md):** Complete mathematical derivations (1D Logistic Map + modular phase whitening, Freyre-Echevarría `WCF`, $O(128^2)$ incremental WHT, $O(254)$ incremental telescoping DDT, 5-stage `@njit` architecture, pseudocode, and hyperparameters).
> - **[`docs/02_CRYPTOGRAPHIC_BENCHMARK_AND_VERIFICATION.md`](docs/02_CRYPTOGRAPHIC_BENCHMARK_AND_VERIFICATION.md):** Five anti-bias safeguards, 5-seed (`mean ± std`) unbiased statistical summary, Reference-Bounded 9-Property TOPSIS rankings, and finalized `16 × 16` Hex/Decimal S-Box & Inverse S-Box tables.
> - **[`docs/03_AES128_CBC_IMAGE_ENCRYPTION_SPEC.md`](docs/03_AES128_CBC_IMAGE_ENCRYPTION_SPEC.md):** Modified AES-128 (CBC mode) 32-bit T-table engine, FIPS-197 verification, position-transparent NPCR/UACI protocol, and lossless encryption/decryption benchmarks on `samples/`.

---

## 1. Overview and Constraint Compliance

This document specifies the finalized non-algebraic S-Box construction algorithm: **Discrete Logistic-Chaotic Grey Wolf Optimizer v2 (`DCGWO-Logistic`)**, integrated into **AES-128 (CBC mode)** for image encryption and decryption.

- **Non-Algebraic ML / AI Optimization:** Combines swarm intelligence (**Grey Wolf Optimizer**) with the **1D Logistic Chaotic Map**, **parameter-free Freyre-Echevarría Walsh Cost Function (`WCF`)**, and **collision-targeted incremental DDT Simulated Annealing**.
- **No Algebraic Construction:** Uses **zero** $GF(2^8)$ irreducible polynomials, **zero** multiplicative inverses, **zero** affine transformation matrices, **zero** Möbius transformations, **zero** elliptic curves, and **zero** algebraic seeding.
- **No Brute Force:** Guides a pack of $N = 10$ wolves along spectral and differential gradients rather than enumerating $256!$ permutations.
- **Validity by Construction:** Every candidate is strictly a permutation of $\{0, 1, \dots, 255\}$, guaranteeing **Balance** (`128` zeros / `128` ones per bit) and **Bijectivity** (`256` unique values) at every step, with explicit verification after optimization.

---

## 2. Primary Benchmark: Standard AES-128 S-Box

The **Standard AES-128 S-Box** is the primary benchmark across all **11 cryptographic strength metrics**:

| # | Metric | Target Direction | Standard AES-128 S-Box Benchmark |
|---|---|---|---|
| **1** | **Nonlinearity (NL)** | Higher is better | **`112`** *(min `112`, max `112`, mean `112`)* |
| **2** | **Strict Avalanche Criterion (SAC)** | Closest to `0.5` (`RMSE` closest to `0.03125`) | **`0.50488`** *(`SAC_RMSE = 0.03173`)* |
| **3** | **BIC-NL** | Higher is better | **`112`** *(all 28 pairs = `112`)* |
| **4** | **BIC-SAC** | Closest to `0.5` (`RMSE` closest to `0`) | **`0.50460`** *(`BIC-SAC_RMSE = 0.01217`)* |
| **5** | **LAP** (Linear Approximation Probability) | Lower is better | **`0.06250`** *(`32 / 512`)* |
| **6** | **DAP** (Differential Approximation Probability) | Lower is better | **`0.01563`** *(exact: `4 / 256 = 0.015625`)* |
| **7** | **Strength Value (SV)** | Lower is better | **`16.00949`** |
| **8** | **Differential Uniformity (DU)** | Lower is better | **`4`** |
| **9** | **Algebraic Degree (AD)** | Higher is better (max `7`) | **`7`** *(all 255 nonzero masks = `7`)* |
| **10** | **Fixed Points (FP) & Opposite Fixed Points (OFP)** | Lower is better (ideal `0`) | **`0` FP, `0` OFP** |
| **11** | **Transparency Order (TO)** *(Prouff 2005)* | Lower is better (range `0`–`8`) | **`7.860`** *(exact: `7.86005`)* |

---

## 3. Pipeline Summary (`DCGWO-Logistic`)

```mermaid
flowchart TD
    A["1D Logistic Map (mu = 3.9999, Burn-In N0 = 500)"] --> B["Stage 1: Pack Initialization W[1..10] via argsort(); Save W[1] as Raw-Logistic Baseline"]
    B --> C["Stage 2: Compute Full WHT & Rank Pack (alpha, beta, delta, omega) by Uniform WCF"]
    C --> D{"Generation t < 12?"}
    D -- Yes --> E["Stage 3: Discrete Encircling Swaps + 1,500-Step Memetic WCF Burst (@njit)"]
    E --> F["Stage 4: In-Place Continuous Leader Attacking (22,000-Step Cooling -> Plateau-Walking WCF @njit)"]
    F --> C
    D -- No --> G["Stage 5a: Exact FP/OFP=0 Repair + 300,000-Step Collision-Targeted DDT Simulated Annealing (@njit)"]
    G --> H["Stage 5b: 200,000-Step Matrix SAC_RMSE, BIC-SAC_RMSE & 255-Mask CompAD_min=7 Polish (@njit)"]
    H --> I["Verify Balance & Bijectivity + Benchmark All 11+4 Metrics vs. AES-128 + AES-128 CBC on samples/"]
```

---

## 4. Experimental Comparison Matrix ([`dcgwo_sbox_aes128.ipynb`](dcgwo_sbox_aes128.ipynb))

The Jupyter Notebook executes across **$M = 5$ independent irrational chaotic seeds** and benchmarks three S-Boxes side by side:

| # | S-Box | Role | Verified Ref-TOPSIS ($C_i$) |
|---|---|---|---:|
| 1 | `Raw-Logistic` | Unoptimized Chaotic Ablation Baseline (single first draw `W[1]`) | `0.5114 ± 0.0287` *(selected: `0.48266`)* |
| 2 | **`DCGWO-Logistic`** | **Finalized Proposed Non-Algebraic Algorithm** | **`0.6754 ± 0.0214`** *(selected: **`0.71041`**)* |
| 3 | **`AES-128 S-Box`** | Primary Benchmark (Standard Algebraic Rijndael S-Box) | **`0.76450`** |

See [`docs/01_DCGWO_V2_MATHEMATICAL_FORMULATION.md`](docs/01_DCGWO_V2_MATHEMATICAL_FORMULATION.md), [`docs/02_CRYPTOGRAPHIC_BENCHMARK_AND_VERIFICATION.md`](docs/02_CRYPTOGRAPHIC_BENCHMARK_AND_VERIFICATION.md), and [`docs/03_AES128_CBC_IMAGE_ENCRYPTION_SPEC.md`](docs/03_AES128_CBC_IMAGE_ENCRYPTION_SPEC.md) for the complete mathematical derivations, finalized S-Box tables, and verified image encryption benchmarks.
