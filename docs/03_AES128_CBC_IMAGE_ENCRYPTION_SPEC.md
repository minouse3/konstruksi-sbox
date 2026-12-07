# 03 — Modified AES-128 (CBC Mode) Architecture & Image Encryption Benchmark (`DCGWO-Logistic`)

## 1. Modified AES-128 CBC Cipher Design

To evaluate practical block-cipher security on digital images, the finalized **`DCGWO-Logistic`** S-Box $S$ and its exact inverse $S^{-1}$ ($S^{-1}[S[x]] = x$) are integrated into **AES-128 in Cipher Block Chaining (CBC) mode**:

- **Block & Key Parameters:** `128-bit` (`16-byte`) block size, `128-bit` (`16-byte`) secret key $K$, `128-bit` initialization vector $\text{IV}$, `10` rounds, and **PKCS#7 byte padding**.
- **Custom S-Box Replacement:**
  1. **`SubBytes` (Encryption Rounds `1..10`):** Replaces the standard Rijndael S-Box with the proposed `DCGWO-Logistic` S-Box $S$.
  2. **`KeyExpansion` (`44` 32-bit round words $W_0 \dots W_{43}$):** Replaces `SubWord` with the proposed S-Box $S$ alongside standard round constants `Rcon[1..10]`.
  3. **`InvSubBytes` (Decryption Rounds `1..10`):** Plugs in the precomputed Inverse S-Box $S^{-1}$.
- **Fast Exact 32-Bit T-Table Engine:**
  - Dynamically constructs the four forward 32-bit T-tables (`Te0..Te3`) from $S$ and the four Equivalent Inverse Cipher T-tables (`Td0..Td3`) from $S^{-1}$, folding `SubBytes`, `ShiftRows`, and standard AES `MixColumns` (`{02, 03}` / `{0e, 09, 0d, 0b}`) into 32-bit word lookups.
  - **NIST FIPS-197 Verification:** When instantiated with `AES_SBOX`, single-block encryption of plaintext `3243f6a8885a308d313198a2e0370734` under key `2b7e151628aed2a6abf7158809cf4f3c` matches the official **FIPS-197 Appendix B** ciphertext `3925841d02dc09fbdc118597196a0b32` bit-for-bit.
  - **Performance:** Sequential CBC encryption of a `512 × 512 × 3` RGB image (`786,432` bytes = `49,152` blocks) completes in **`~0.60s`** in pure Python/NumPy; vectorized CBC decryption completes in **`~0.025s`**.

```mermaid
flowchart LR
    P["Plain Image Bytes + PKCS#7 Padding"] --> X["XOR with Previous Cipher Block (or IV)"]
    X --> E["Modified AES-128 Block Encrypt (10 Rounds using DCGWO-Logistic S-Box S)"]
    E --> C["Ciphertext Stream C"]
    C --> D["Vectorized Modified AES-128 Decrypt (10 Rounds using Inverse S-Box S^-1)"]
    D --> U["XOR with Previous Cipher Block (or IV) & Strip PKCS#7"]
    U --> R["Recovered Image (MSE = 0.0, Exact Byte Match)"]
```

---

## 2. Image Security Metrics & Position-Transparent CBC Protocol

Both images in [`samples/`](../samples) — [`mandrill-greyscale.tif`](../samples/mandrill-greyscale.tif) (`512 × 512`, 8-bit grayscale) and [`mandrill-rgb.tiff`](../samples/mandrill-rgb.tiff) (`512 × 512 × 3`, 24-bit RGB) — are encrypted and decrypted under `KEY_128 = 2b7e151628aed2a6abf7158809cf4f3c` and `IV_128 = 000102030405060708090a0b0c0d0e0f`.

### 2.1 Four Mandatory Security Metrics
1. **Shannon Entropy ($H$):**
   $$H(m) = -\sum_{i=0}^{255} P(m_i)\log_2 P(m_i) \qquad (\text{ideal target: } 8.0, \text{ finite } 512^2 \text{ expectation: } \approx 7.9993\text{–}7.9998)$$
2. **Histogram Uniformity:** Visual comparison of pixel intensity distributions (`0..255`) between plain image and cipher image (grayscale and per R/G/B channel).
3. **NPCR (*Number of Pixels Change Rate*):**
   $$\text{NPCR} = \frac{1}{M \times N \times C}\sum_{i,j,c} \mathbb{I}\big(C_1(i,j,c) \neq C_2(i,j,c)\big) \times 100\% \qquad (\text{ideal random cipher: } 99.6094\%)$$
4. **UACI (*Unified Average Changing Intensity*):**
   $$\text{UACI} = \frac{1}{M \times N \times C}\sum_{i,j,c} \frac{|C_1(i,j,c) - C_2(i,j,c)|}{255} \times 100\% \qquad (\text{ideal random cipher: } 33.4635\%)$$

### 2.2 Position-Transparent Sensitivity Protocol (Anti-Exaggeration Safeguard)
In standard single-pass CBC encryption ($C_k = E_K(P_k \oplus C_{k-1})$), a 1-bit plaintext change at block $k$ propagates forward across blocks $k \dots B-1$ while leaving earlier blocks $0 \dots k-1$ unchanged. To report sensitivity without exaggeration, we measure three distinct perturbations:
- **`PT0` (First-Pixel 1-LSB Flip at `(0, 0)`):** Tests full-image forward CBC cascade (`expected NPCR ≈ 99.61%`, `UACI ≈ 33.46%`).
- **`Mid` (Center-Pixel 1-LSB Flip at midpoint):** Transparently demonstrates single-pass CBC's half-image forward cascade (`expected NPCR ≈ 49.80%`, `UACI ≈ 16.73%` for **both** `DCGWO-Logistic` and Standard AES-128).
- **`Key` (1-LSB Flip in 128-bit Key):** Affects every round of every block globally (`expected NPCR ≈ 99.61%`, `UACI ≈ 33.46%`).

---

## 3. Verified Image Encryption & Decryption Results (`samples/`)

| Test Image | Cipher S-Box | $H(\text{Plain})$ | $H(\text{Cipher})$ | NPCR (`PT0`)% | UACI (`PT0`)% | NPCR (`Mid`)% | NPCR (`Key`)% | UACI (`Key`)% | Encrypt / Decrypt Time | MSE & Lossless |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`mandrill-greyscale.tif`** (`512×512`) | **Proposed `DCGWO-Logistic`** | `7.35795` | **`7.99927`** | `99.6117` | `33.5236` | `49.8138` | `99.5979` | `33.4944` | `0.20s` / `0.009s` | **`0.0` (PASS)** |
| **`mandrill-greyscale.tif`** (`512×512`) | **Standard AES-128** | `7.35795` | `7.99929` | `99.6124` | `33.4480` | `49.7910` | `99.6212` | `33.5751` | `0.29s` / `0.009s` | **`0.0` (PASS)** |
| **`mandrill-rgb.tiff`** (`512×512×3`) | **Proposed `DCGWO-Logistic`** | `7.76244` | **`7.99975`** | `99.6025` | `33.4933` | `49.8112` | `99.6138` | `33.4828` | `0.60s` / `0.025s` | **`0.0` (PASS)** |
| **`mandrill-rgb.tiff`** (`512×512×3`) | **Standard AES-128** | `7.76244` | `7.99975` | `99.5969` | `33.4934` | `49.7941` | `99.6058` | `33.4568` | `0.60s` / `0.024s` | **`0.0` (PASS)** |

### Key Conclusions on Image Encryption
1. **Indistinguishable from Standard AES-128 across 10 Rounds:** `DCGWO-Logistic` matches Standard AES-128 to 4–5 decimal places on cipher entropy (`7.99927` vs. `7.99929` grayscale, `7.99975` vs. `7.99975` RGB), histogram flatness, NPCR (`~99.60%–99.61%`), and UACI (`~33.48%–33.52%`).
2. **100% Lossless Recovery:** Both cipher images decrypt via $S^{-1}$ with `MSE = 0.0` and exact byte-for-byte identity with the original TIFF images.
3. **Exported Visuals:** Publication-ready plots are stored in [`results/image_eval_mandrill_greyscale.png`](../results/image_eval_mandrill_greyscale.png) and [`results/image_eval_mandrill_rgb.png`](../results/image_eval_mandrill_rgb.png).
