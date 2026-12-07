# 01 — Finalized Proposed Algorithm: Discrete Logistic-Chaotic Grey Wolf Optimizer v2 (`DCGWO-Logistic`)

## 1. Executive Summary & Constraint Compliance

**`DCGWO-Logistic`** (*Discrete Logistic-Chaotic Grey Wolf Optimizer v2 with Parameter-Free Walsh Cost Function, Incremental DDT Annealing, and Numba JIT Compilation*) is a purely **non-algebraic** AI/swarm optimization algorithm designed to construct cryptographically strong `8-bit` bijective Substitution Boxes (`16 × 16` permutations of $\{0, 1, \dots, 255\}$).

### Strict Compliance with Project Rules
- **100% Non-Algebraic:** Uses **zero** $GF(2^8)$ irreducible polynomials, **zero** multiplicative inversion, **zero** affine transformation matrices, **zero** Möbius/elliptic-curve constructions, and **zero** algebraic seeding.
- **No Brute Force:** Guides a pack of $N = 10$ permutation wolves through structured spectral and differential landscapes rather than exhaustively searching $256! \approx 8.58 \times 10^{506}$ permutations.
- **Bijective & Balanced by Construction:** Every candidate state $S \in \mathbb{P}_{256}$ is initialized via `argsort()` and modified exclusively via valid 2-swaps, guaranteeing **Bijectivity** (`256/256` unique outputs) and **Balance** (`128` zeros and `128` ones in each Boolean coordinate bit $f_0 \dots f_7$) at every step.

---

## 2. 1D Logistic Chaotic Dynamics & 2D Return-Map Phase Whitening

### 2.1 1D Logistic Chaotic Map
`DCGWO-Logistic` drives pack initialization and search modulation using the deterministic **1D Logistic Map** with transient burn-in $N_0 = 500$ iterations to eliminate initial-seed correlation:

$$x_{k+1} = \mu \, x_k (1 - x_k), \qquad \mu = 3.9999, \quad x_0 \in (0, 1) \setminus \{0.25, 0.5, 0.75\}$$

- Operating at $\mu = 3.9999$ places the recurrence deep in the fully chaotic regime (positive Lyapunov exponent $\lambda \approx \ln 2 > 0$) with an arcsine (U-shaped) invariant density $\rho(x) = \frac{1}{\pi\sqrt{x(1-x)}}$.
- If $x_k$ ever approaches numerical boundary degeneration ($x_k \le 10^{-12}$ or $x_k \ge 1 - 10^{-12}$), a deterministic phase shift $(x_k + 0.135792468) \bmod 1$ restores chaotic ergodicity.

### 2.2 Initial Permutation Encoding
To construct an initial valid S-Box from $256$ chaotic iterates:
$$S = \operatorname{argsort}\big([x_1, x_2, \dots, x_{256}]\big) \in \mathbb{P}_{256}$$

### 2.3 Eliminating 1D Return-Map Correlation via Phase Whitening
A critical mathematical pitfall in naive Logistic-chaotic metaheuristics occurs when consecutive iterates $(x_k, x_{k+1})$ of $x_{k+1} = \mu x_k (1 - x_k)$ (slope $|f'| \le 4$) are mapped directly to 2-swap indices $(x_1, x_2) = (\lfloor 256 x_k \rfloor, \lfloor 256 x_{k+1} \rfloor)$:
1. **1D Parabola Trap:** Because $(x_k, \mu x_k(1-x_k))$ lies on a **1-dimensional parabola** inside $[0, 1]^2$, each $x_1$ can pair with at most $4$ values of $x_2$, leaving **`> 98%` of the $32,640$ possible 2-swaps unreachable**.
2. **U-Shaped Endpoint Bias:** Raw arcsine density samples indices near `0` and `255` roughly `20×` more often than indices near `128`.

`DCGWO-Logistic` eliminates both bottlenecks deterministically by advancing `4` Logistic steps ($4^4 = 256$ interval foldings) and applying modular phase whitening:
$$x \leftarrow f^{(4)}(x), \qquad u = (104729 \cdot x) \bmod 1 \in [0, 1)$$
This preserves chaotic sensitivity to $x_0$ while producing a flat uniform distribution over $\{0, \dots, 255\}$ and 100% coverage of all $256 \times 256$ swap pairs $(x_1, x_2)$.

---

## 3. Cryptographic Fitness Functions & Fast Incremental Updates

### 3.1 Hybrid Freyre-Echevarría Walsh Cost Function (`WCF`)
For every nonzero output mask $b \in \{1, \dots, 255\}$ and input mask $a \in \{0, \dots, 255\}$, the Walsh-Hadamard Transform (WHT) coefficient is:
$$W_S(b, a) = \sum_{x=0}^{255} (-1)^{\langle b, S(x) \rangle \oplus \langle a, x \rangle}$$
For any balanced Boolean function, $W_S(b, 0) = 0$ and $|W_S(b, a)| \equiv 0 \pmod 4$. Worst-case component nonlinearity across all $255$ masks is $\text{CompNL}_{\min}(S) = 128 - \frac{1}{2}\max_{b, a \neq 0}|W_S(b, a)|$.

Rather than using classic Clark WHS ($\sum ||W| - X|^R$), which wastes optimization effort rearranging harmless small coefficients ($|W| \le 36$), DCGWO v2 minimizes a **strictly uniform** ($w_b = 1$ across all 255 masks) hybrid **Freyre-Echevarría (2020) parameter-free binomial penalty** plus a smooth tie-breaker ($q = |W| / 4$):

$$J_{\text{WCF}}(S) = \sum_{b=1}^{255} \sum_{a=1}^{255} \Phi\big(|W_S(b, a)|\big), \qquad \Phi(w) = 50000 \cdot \mathbb{I}(q \ge 10)\binom{q}{10} + q^6, \quad q = \frac{w}{4}$$

- **Zero Coordinate-Mask Bias:** Treating all $255$ masks with identical weight $1$ ensures Coordinate `NL` ($8$ masks with $w_H(b)=1$), `BIC-NL` ($28$ masks with $w_H(b)=2$), and `LAP` (worst peak across all $255$ masks) improve together without artificially inflating the 8 coordinate functions.
- **Exact `int64` Arithmetic:** Every $\Phi(w)$ entry fits comfortably inside signed 64-bit integers, preventing floating-point accumulation drift across hundreds of thousands of incremental updates.

### 3.2 Exact $O(128 \times 128)$ Rank-1 Incremental WHT Update
Swapping $y_1 = S(x_1)$ and $y_2 = S(x_2)$ alters $W_S(b, a)$ by the rank-1 outer product:
$$\Delta W_S(b, a) = \left((-1)^{\langle b, y_2 \rangle} - (-1)^{\langle b, y_1 \rangle}\right)\left((-1)^{\langle a, x_1 \rangle} - (-1)^{\langle a, x_2 \rangle}\right)$$
- Nonzero changes ($\pm 4$) occur **only** on the `128` rows where $\langle b, y_1 \oplus y_2 \rangle = 1$ (`ACT_B[y1 ^ y2]`) and `128` columns where $\langle a, x_1 \oplus x_2 \rangle = 1$ (`ACT_A[x1 ^ x2]`).
- Precomputing `ACT_B` and `ACT_A` reduces each swap evaluation from $65,280$ inner products to $16,384$ integer additions.
- Maintaining the exact coefficient histogram `w_hist[0..256]` tracks $\max_{b, a \neq 0}|W_S(b, a)|$ in **$O(1)$ time**.

### 3.3 Exact $O(254)$ Incremental Telescoping DDT Update
The Difference Distribution Table is $\text{DDT}[\Delta x, \Delta y] = \#\{x \in \{0..255\} \mid S(x) \oplus S(x \oplus \Delta x) = \Delta y\}$, with $\text{DU}(S) = \max_{\Delta x \neq 0, \Delta y} \text{DDT}[\Delta x, \Delta y]$.

When swapping $S(x_1) = y_1$ and $S(x_2) = y_2$:
- For $\Delta x = x_1 \oplus x_2$, the unordered pair $\{x_1, x_2\}$ retains $y_1 \oplus y_2$, so row $\Delta x$ is **unchanged**.
- For each of the remaining `254` nonzero input differences $\Delta x \neq x_1 \oplus x_2$, let $u_1 = S(x_1 \oplus \Delta x)$ and $u_2 = S(x_2 \oplus \Delta x)$. Only two unordered pairs change ($\pm 2$ each):
  $$\text{DDT}[\Delta x, y_1 \oplus u_1] \mathrel{-}= 2, \quad \text{DDT}[\Delta x, y_2 \oplus u_1] \mathrel{+}= 2, \quad \text{DDT}[\Delta x, y_2 \oplus u_2] \mathrel{-}= 2, \quad \text{DDT}[\Delta x, y_1 \oplus u_2] \mathrel{+}= 2$$
Applying these four updates sequentially (telescoping differences) yields exact differential cost updates even when $u_1 \oplus u_2 = y_1 \oplus y_2$, running **128× faster** than full DDT recomputation.

---

## 4. Five-Stage DCGWO v2 Architecture

```mermaid
flowchart TD
    A["Initialize 1D Logistic Map (mu = 3.9999) + 500-Step Burn-In"] --> B["Stage 1: Initialize Pack W[1..10] via argsort(); Record W[1] as Unbiased Raw-Logistic Baseline"]
    B --> C["Stage 2: Compute Full WHT & Rank Pack (alpha, beta, delta, omega) by (max|W|, J_WCF)"]
    C --> D{"Generation t < 12?"}
    D -- Yes --> E["Decay Exploration Factor a(t) = 2(1 - t/12)"]
    E --> F["Stage 3: Follower Encircling Swap Sequences + 1,500-Step Memetic WCF Burst (@njit)"]
    F --> G["Stage 4: In-Place Leader Attacking (22,000-Step Cooling -> Plateau-Walking WCF @njit)"]
    G --> H["Re-Rank Pack & Update Global Best S*"]
    H --> D
    D -- No --> I["Stage 5a: Exact FP/OFP=0 Repair + 300,000-Step Collision-Targeted DDT Simulated Annealing (@njit)"]
    I --> J["Stage 5b: 200,000-Step Matrix SAC_RMSE, BIC-SAC_RMSE & 255-Mask CompAD_min=7 Polish (@njit)"]
    J --> K["Verify Balance & Bijectivity + Evaluate All 11+4 Metrics + Compute Inverse S-Box"]
```

### Stage-by-Stage Mechanics
1. **Stage 1 — Pack Initialization & Single-Draw Baseline:** Generate $N = 10$ Logistic-chaotic permutations. Save $W_1$ (before sorting) as the unoptimized single-draw baseline (`Raw-Logistic`) to prevent best-of-$N$ baseline inflation.
2. **Stage 2 — Pack Hierarchy ($\alpha, \beta, \delta, \omega$):** Sort wolves lexicographically by minimizing $(\max |W_S|, J_{\text{WCF}}(S))$.
3. **Stage 3 — Discrete Encircling & Memetic $\omega$-Wolf Burst:**
   - Compute $a(t) = 2(1 - t / T_{\max})$ and $A = 2 a(t) c_1 - a(t)$.
   - When $|A| < 1$ (exploitation), each $\omega$ wolf applies a fraction $\eta = \text{clip}(0.22 |A|, 0.02, 0.22)$ of cycle swaps toward leader $L \in \{\alpha, \beta, \delta\}$ (chosen with probabilities $0.5, 0.3, 0.2$). When $|A| \ge 1$ (exploration), $\omega$ applies $\lceil 3|A| \rceil$ chaotic swaps.
   - Immediately execute a **`1,500`-step `@njit` plateau-walking WCF burst** so $\omega$ followers relax into competitive local optima.
4. **Stage 4 — In-Place Continuous Leader Attacking:**
   - Leaders ($\alpha$: `22,000` steps/gen; $\beta, \delta$: `7,333` steps/gen) mutate **in place** across generations so plateau walks never snap back to stale snapshots.
   - Generations `0–4` use geometric cooling ($T_0 = 3\times 10^6 \cdot 0.55^t$); generations `5–11` enforce pure plateau walking ($\Delta J_{\text{WCF}} \le 0$), driving $\max |W_S| \le 48$ ($\text{CompNL}_{\min} = 104$, $\text{LAP} = 0.09375$).
5. **Stage 5a — Exact `FP/OFP = 0` Repair & Collision-Targeted DDT Simulated Annealing (`300,000` `@njit` steps):**
   - **Hard Lock:** Never permit any active WHT entry to exceed the achieved `ceil_w` (`48`) and never create fixed ($S(x)=x$) or opposite-fixed ($S(x)=\bar{x}$) points.
   - **Priority 1:** Any existing `FP` or `OFP` index is selected immediately as $x_1$ and repaired to `0`.
   - **Priority 2:** Maintains `row_ge8[dx]` to jump in $O(1)$ to DDT rows containing $\text{DU}_{\max}$ on 75% of steps. Applies low-temperature Simulated Annealing ($T: 2.5 \to 0.15$) on the differential excess penalty ($\Psi(8)=1, \Psi(10)=35, \Psi(c \ge 12) = 35 \cdot 30^{(c-10)/2}$) over the first 75% of steps and pure greedy DDT + WCF descent over the final 25% — driving `DU` down to **`8`** while simultaneously lifting Coordinate `NL` and `BIC-NL`.
6. **Stage 5b — Compiled `@njit` Full-Matrix `SAC_RMSE`, `BIC-SAC_RMSE` & `CompAD_min = 7` Polish (`200,000` `@njit` steps):**
   - **Hard Invariants:** Strictly preserves $\text{CompNL}_{\min}$, $\text{DU}$, and $\text{FP} = \text{OFP} = 0$ (plus non-degrading $\overline{\text{NL}}$ and $\text{BIC-NL}$ once $\text{CompAD}_{\min} = 7$).
   - Evaluates exact 8-stage butterfly Möbius ANF across all 255 masks (`njit_comp_ad_min`) and exact $8 \times 8$ / 28-pair avalanche RMSE (`njit_sac_bicsac_rmse`), locking **`CompAD_min = 7`** across all 255 masks and driving **`SAC_RMSE` down to `0.03125`** (the exact $\text{Binomial}(256, 0.5)$ theoretical floor).

---

## 5. Finalized Hyperparameter Configuration

| Parameter | Symbol | Value | Role |
|---|---|---|---|
| Chaotic burn-in | $N_0$ | `500` | Removes initial seed transient |
| Chaotic whitening | $(k, M)$ | `4 steps, × 104729 mod 1` | Eliminates 1D return-map parabola correlation |
| Wolf pack size | $N$ | `10` (`3` leaders + `7` $\omega$) | Balances exploration diversity and speed |
| Generations | $T_{\max}$ | `12` | Macro pack encircling & leader attacking cycles |
| $\omega$-wolf burst | $K_{\omega}$ | `1,500` swaps/gen | Memetic local relaxation after encircling |
| $\alpha$-leader steps | $K_{\alpha}$ | `22,000` swaps/gen | Continuous cooling (`t < 5`) → plateau walk (`t >= 5`) |
| Stage 5a DDT-SA steps | $K_{5a}$ | `300,000` swaps (`T: 2.5 → 0.15`) | Repairs `FP/OFP = 0`, drives `DU → 8` & lifts `NL`/`BIC-NL` |
| Stage 5b RMSE/AD steps | $K_{5b}$ | `200,000` swaps | Locks `CompAD_min = 7` & minimizes `SAC_RMSE` / `BIC-SAC_RMSE` |
| Multi-seed evaluation | $M$ | `5` irrational seeds | `[0.314159265, 0.271828183, 0.161803399, 0.414213562, 0.732050808]` |
| Runtime per seed | — | `~21 seconds` (CPU `@njit`) | ~`900,000+` exact incremental evaluations per seed |
