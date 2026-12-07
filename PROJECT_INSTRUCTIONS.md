# Final Cryptography Project — Project Instructions

## 1. Project Overview

This project is a group assignment (*berkelompok*).

Your team must do these tasks:
- Make a custom 8-bit Substitution Box (S-Box) with a non-algebraic Machine Learning (ML) or AI Optimization method.
- Format the S-Box as a `16 × 16` table that contains the integers `0` through `255`.
- Check the validity and cryptographic strength of the S-Box against the standard AES-128 S-Box.
- Replace the standard AES S-Box in AES-128 with your custom S-Box.
- Encrypt and decrypt images with the changed AES-128 cipher.
- Measure the quality of the encrypted images.
- Submit a deployed Streamlit web application and a PDF project report.

### Project Milestones
- **Draft Review:** Make an initial working draft to check your selected method and pipeline.
- **Final Submission:** Submit the deployed Streamlit link and the PDF report through the Google Form at UAS.

---

## 2. Rules and Limits

### Mandatory Method
- You must use a **non-algebraic ML or AI Optimization method**.
- Approved examples include Genetic Algorithm, KNN, Particle Swarm Optimization, Artificial Bee Colony, Grey Wolf Optimizer, Chaotic Map with ML or Swarm, Random Forest, Bayesian Optimization, and Q-Learning.

### Prohibited Methods
1. **Do not use algebraic S-Box methods.** Do not use $GF(2^8)$ irreducible polynomials, multiplicative inverses, affine transformation matrices, Möbius transformations, linear fractional transformations, elliptic curves, or group theory.
2. **Do not use brute force.** A full search of $256!$ permutations is not practical, and the course rules forbid it.

### Primary Benchmark Rule
- The **standard AES-128 S-Box** is the primary benchmark for all 11 S-Box cryptographic strength metrics.
- Your proposed S-Box algorithm must get metric values that are **equal to, close to, or better than** the standard AES-128 S-Box.

---

## 3. Technical Procedure

### Step 1 — Make the S-Box (Non-Algebraic ML or AI Method)
1. Generate a `16 × 16` lookup table with `256` integers from `0` to `255`.
2. Make sure the new S-Box is different from the standard AES-128 S-Box.
3. Select one of these recommended non-algebraic design patterns:
   - **Evolutionary or Swarm Permutation Optimization:** Use Genetic Algorithm (GA), Memetic GA, Discrete PSO, Artificial Bee Colony (ABC), Grey Wolf Optimizer (GWO), or Firefly Algorithm (FA). Change permutations of `0` to `255` with swaps or crossover. Increase Nonlinearity (NL) and move SAC close to `0.5`.
   - **Chaotic Map with Swarm or ML Hybrid:** Use a chaotic map (Logistic, Tent, Henon, or Lorenz) with `np.argsort()` to make initial valid S-Boxes. Then improve them with PSO, ABC, GWO, or GA swaps, or guide parameter search with KNN, Random Forest, or Bayesian Optimization (`Optuna`).
   - **Supervised, Unsupervised, or Reinforcement ML:** Use KNN or a Random Forest surrogate with chaotic generators. You can also use a Self-Organizing Map (SOM) on a `16 × 16` grid or a Q-Learning swap agent.
4. Optimize your algorithm so the resulting S-Box matches, comes close to, or beats the standard AES-128 S-Box benchmark in Step 3.

---

### Step 2 — Check S-Box Validity (2 Mandatory Criteria)
Before you test cryptographic strength, check that the `16 × 16` matrix is a valid S-Box.

1. **Check Balance (*Seimbang*):**
   - Write all `256` outputs in 8-bit binary form as 8 Boolean coordinate functions $f_0(x), f_1(x), \dots, f_7(x)$.
   - Make sure each output bit position has `128` zeros and `128` ones:
     $$\#\{x \mid f_j(x) = 0\} = \#\{x \mid f_j(x) = 1\} = 128 \quad \forall j \in \{0, \dots, 7\}$$
2. **Check Bijectivity (*Bijektif*):**
   - Make sure each integer from `0` to `255` appears one time only.
   - Make sure the table has no duplicate values and no missing values.
   - This property makes the S-Box invertible so AES decryption recovers the original image with no data loss.

*Note:* Any permutation of `0` through `255` meets both criteria automatically. However, you must still calculate and show both checks in the app and in the report.

---

### Step 3 — Test S-Box Cryptographic Strength (AES-128 Primary Benchmark)
Test your S-Box with all **11 cryptographic strength metrics** listed below. Metrics **1 through 6** are the minimum course requirements. Metrics **1 through 11** form the full primary benchmark against the standard AES-128 S-Box.

Your proposed S-Box must get values that are **equal to, close to, or better than** the AES-128 S-Box values in this table:

| # | Metric | Definition or Formula | Target Direction | Standard AES-128 S-Box Benchmark |
|---|---|---|---|---|
| **1** | **Nonlinearity (NL)** | $\text{NL}(f_j) = 128 - \frac{1}{2}\max_{a \in \mathbb{F}_2^8} |W_{f_j}(a)|$, where $W_{f_j}(a) = \sum_{x=0}^{255} (-1)^{f_j(x) \oplus \langle a, x \rangle}$ | Higher is better (max `112` for AES-class, equal, close, or better) | **`112`** *(min `112`, max `112`, mean `112`)* |
| **2** | **Strict Avalanche Criterion (SAC)** | Mean of the $8 \times 8$ matrix: $\text{SAC}(i, j) = \frac{1}{256}\sum_{x=0}^{255} [f_j(x) \oplus f_j(x \oplus e_i)]$, where $e_i$ flips input bit $i$ | Closest to `0.5` | **`0.50488`** *(exact: `0.5048828125`)* |
| **3** | **BIC-NL** | Mean NL of $f_j \oplus f_k$ across all $\binom{8}{2} = 28$ different output bit pairs $(j < k)$ | Higher is better | **`112`** *(all 28 pairs = `112`)* |
| **4** | **BIC-SAC** | Mean SAC of avalanche pairs $\Delta_j^{(i)}(x) \oplus \Delta_k^{(i)}(x)$ across all 28 output pairs and 8 input bits | Closest to `0.5` | **`0.50460`** *(exact: `0.50460379`)* |
| **5** | **LAP** (Linear Approximation Probability) | $\text{LAP} = \max_{\Gamma_x, \Gamma_y \neq 0} \left\| \frac{\#\{x \in X \mid x \cdot \Gamma_x = S(x) \cdot \Gamma_y\}}{256} - \frac{1}{2} \right\|$ | Lower is better (closer to `0`) | **`0.06250`** *(`32 / 512`)* |
| **6** | **DAP** (Differential Approximation Probability) | $\text{DAP} = \max_{\Delta x \neq 0, \Delta y} \frac{\#\{x \in X \mid S(x) \oplus S(x \oplus \Delta x) = \Delta y\}}{256}$ | Lower is better (closer to `0`) | **`0.01563`** *(exact: `4 / 256 = 0.015625`)* |
| **7** | **Strength Value (SV)** | $\text{SV} = (120 - \text{NL}) + |0.5 - \text{SAC}| + (120 - \text{BIC-NL}) + |0.5 - \text{BIC-SAC}|$ | Lower is better (closer to `0`) | **`16.00949`** *(exact: `16.00948661`)* |
| **8** | **Differential Uniformity (DU)** | $\text{DU} = \max_{\Delta x \neq 0, \Delta y} \#\{x \mid S(x) \oplus S(x \oplus \Delta x) = \Delta y\} = 256 \times \text{DAP}$ | Lower is better | **`4`** |
| **9** | **Algebraic Degree (AD)** | Maximum Algebraic Normal Form (ANF) degree across the 8 coordinate functions | Higher is better (maximum `7`) | **`7`** *(all 8 coordinate functions = `7`)* |
| **10** | **Fixed Points (FP) and Opposite Fixed Points (OFP)** | Count of $x$ where $S(x) = x$ (FP) and count of $x$ where $S(x) = \bar{x}$ (OFP) | Lower is better (ideal `0`) | **`0` FP, `0` OFP** |
| **11** | **Transparency Order (TO)** *(Prouff 2005)* | $\text{TO}(S) = \max_{\beta \in \mathbb{F}_2^8} \left( |8 - 2w_H(\beta)| - \frac{1}{2^{16}-2^8}\sum_{a \neq 0} \left|\sum_{j=0}^{7} (-1)^{\beta_j} \sum_{x=0}^{255} (-1)^{S_j(x) \oplus S_j(x \oplus a)}\right| \right)$ | Lower is better (stronger DPA resistance; range `0` to `8`) | **`7.860`** *(exact: `7.86005`)* |

---

### Step 4 — Encrypt, Measure, and Decrypt Images with AES-128

#### 1. Change AES-128
1. Implement AES-128 with 10 rounds, a 128-bit block size, a 128-bit key, and PKCS#7 padding.
2. Replace the standard AES S-Box in `SubBytes` with your custom S-Box. You can also replace it in `KeyExpansion`.
3. Calculate the Inverse S-Box with `inv_sbox[sbox[i]] = i`.
4. Put the Inverse S-Box into `InvSubBytes` for decryption.
5. Use CBC, CFB, OFB, or CTR mode rather than ECB mode alone. This spreads a 1-bit plaintext change across the cipher image for NPCR and UACI tests and hides flat areas.

#### 2. Select Test Images
1. Encrypt standard grayscale or RGB benchmark images. Examples include `lena_color_512`, `cameraman`, `mandril_color`, `peppers_color`, `livingroom`, `pirate`, `woman_blonde`, and `woman_darkhair`.
2. Let users upload custom images in the Streamlit app.

#### 3. Measure Encrypted Images (4 Mandatory Metrics)

| # | Metric | Formula or Method | Target |
|---|---|---|---|
| **1** | **Entropy** (*Entropi*) | $H(m) = \sum_{i=0}^{255} P(m_i)\log_2\frac{1}{P(m_i)}$ | Closest to `8.0` (good cipher image: about `7.999`) |
| **2** | **Histogram Analysis** | Plot pixel intensity counts (`0` to `255`) for the plain image and cipher image per channel | Flat and uniform across all `256` bins |
| **3** | **NPCR** (Number of Pixels Change Rate) | $\text{NPCR} = \frac{1}{M \times N}\sum_{i,j} D(i,j) \times 100\%$, where $D(i,j)=0$ if $C_1(i,j)=C_2(i,j)$, else $1$ | Closest to `100%` (good cipher image: about `99.6%`) |
| **4** | **UACI** (Unified Average Changing Intensity) | $\text{UACI} = \frac{1}{M \times N}\sum_{i,j} \frac{|C_1(i,j) - C_2(i,j)|}{255} \times 100\%$ | Closest to `33%` (ideal: about `33.46%`) |

To measure NPCR and UACI sensitivity, flip 1 bit in the key or flip 1 bit in the plaintext image. Then compare cipher images $C_1$ and $C_2$.

#### 4. Check Decryption
1. Decrypt the cipher image with the changed AES-128 and your Inverse S-Box.
2. Make sure the decrypted image matches the original image with zero loss (`MSE = 0` and exact byte equality).

---

## 4. Final Deliverables

### Deliverable 1 — Deployed Streamlit Web Application (Live Link)
Include these recommended pages or tabs:

1. **S-Box Construction:**
   - Load your best pre-made S-Box immediately.
   - Give a live configurable generation demo with a fitness convergence plot.
   - Show the `16 × 16` S-Box in decimal and hexadecimal formats, and show the Inverse S-Box.
   - Give CSV and JSON export options.
2. **S-Box Validity and Cryptographic Benchmark:**
   - Show Balance (`128` zeros and `128` ones for each bit $f_0 \dots f_7$) and Bijective (`256` unique values) pass results.
   - Show all **11 cryptographic strength metrics** (`NL`, `SAC`, `BIC-NL`, `BIC-SAC`, `LAP`, `DAP`, `SV`, `DU`, `AD`, `FP` and `OFP`, and `TO`).
   - Show the $8 \times 8$ SAC matrix and the $8 \times 8$ BIC-SAC matrix.
   - Show a side-by-side comparison table against the **standard AES-128 S-Box benchmark**, and state whether each metric is equal to, close to, or better than AES-128.
3. **AES-128 Image Encryption and Decryption:**
   - Let the user upload an image or pick a standard test image.
   - Let the user enter a 128-bit key and pick CBC or ECB mode.
   - Show the original image, the encrypted image, and the decrypted image with a lossless match check.
   - Show plain and cipher histograms, Entropy, NPCR, and UACI.
   - Compare encrypted image metrics against standard AES-128.

### Deliverable 2 — Project Report (PDF)
Follow this recommended outline:

1. **Cover Page and Group Members:** Put the title, course, class (*rombel*), member names, and NIMs.
2. **BAB I — Introduction:** Explain the AES S-Box background, why you use non-algebraic ML or AI methods instead of brute force ($256!$), and the project objectives.
3. **BAB II — Theoretical Basis:** Give definitions and formulas for Balance, Bijective, all 11 S-Box strength metrics (`NL`, `SAC`, `BIC-NL`, `BIC-SAC`, `LAP`, `DAP`, `SV`, `DU`, `AD`, `FP` and `OFP`, and `TO`), your selected ML or AI algorithm, AES-128, and the image metrics (Entropy, Histogram, NPCR, and UACI).
4. **BAB III — Methodology:** Show the S-Box construction flowchart, the fitness function, the AES-128 S-Box and Inverse S-Box replacement, the test images, and the Streamlit architecture.
5. **BAB IV — Results and Analysis:**
   - Show the `16 × 16` S-Box with Balance and Bijective check results.
   - Show all 11 strength metrics in a comparison table against the standard AES-128 S-Box benchmark.
   - Show encrypted and decrypted images, plain and cipher histograms, and Entropy, NPCR, and UACI results.
   - Include screenshots and the live URL of the deployed Streamlit app.
6. **BAB V — Conclusion:** Summarize the results, compare them with AES-128, and state limits and future work.
7. **References:** Cite literature on AES, S-Box testing, image encryption, and ML or optimization methods.
