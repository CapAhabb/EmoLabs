# Emo-AI Mathematical Specification

**Status:** Reference mathematical formalization for reproducible experimentation (`Directive 001`).  
**Primary Canonical Model:** Six independent directional coordinates in $[0,1]^6$ with six adaptive baselines in $[0,1]^6$.

---

## 1. Coordinate & State Definitions (Established Core)

Let the canonical directional coordinate index set be:
$$\mathcal{I} = \{+X,\; -X,\; +Y,\; -Y,\; +Z,\; -Z\}, \qquad |\mathcal{I}| = 6$$
arranged conceptually as three paired axes $\mathcal{A} = \{X, Y, Z\}$ where axis $X = (+X, -X)$, $Y = (+Y, -Y)$, $Z = (+Z, -Z)$.

### 1.1 Primary State & Baseline
* **Primary Activation Vector:** $\mathbf{E}(t) \in [0, 1]^6$
* **Adaptive Baseline Vector:** $\mathbf{B}(t) \in [0, 1]^6$

**Non-Cancellation Invariant:** Opposing coordinates $(E_{+k}, E_{-k})$ are independent coordinates in $[0,1]^2$. Subtraction $S_k = E_{+k} - E_{-k}$ may only exist as an explicit, non-destructive read-only diagnostic summary; it never replaces $(E_{+k}, E_{-k})$ and never feeds back into state dynamics.

### 1.2 Relative Expression & Boundary Handling (`UNRESOLVED-01`)
For each coordinate $i \in \mathcal{I}$:
$$D_i(t) = E_i(t) - B_i(t) \in [-1, 1]$$

Documented directional headroom ratios (`PDF §3.1`):
$$R_i^+(t) = \begin{cases} \dfrac{E_i(t) - B_i(t)}{1 - B_i(t)} & \text{if } E_i(t) > B_i(t) \text{ and } B_i(t) < 1 \\ 0 & \text{otherwise} \end{cases}$$
$$R_i^-(t) = \begin{cases} \dfrac{B_i(t) - E_i(t)}{B_i(t)} & \text{if } E_i(t) < B_i(t) \text{ and } B_i(t) > 0 \\ 0 & \text{otherwise} \end{cases}$$

**Boundary Analysis & Policies Exposed:**
* At $B_i = 1.0$, upward headroom $(1 - B_i) = 0$. Since $E_i \in [0,1]$, $E_i > B_i$ is impossible; $R_i^+$ is defined as **0.0** (zero upward excursion possible), **never** `NaN` or `inf`, and an explicit flag `zero_positive_headroom = True` is emitted.
* At $B_i = 0.0$, downward headroom $B_i = 0$. Since $E_i \in [0,1]$, $E_i < B_i$ is impossible; $R_i^-$ is defined as **0.0**, with `zero_negative_headroom = True`.
* **Sensitivity Pathology Tested (`UNRESOLVED-01`):** For $B_i \in (1-\delta, 1)$ (e.g., $B_i = 0.99$), a tiny perturbation $\Delta E_i = +0.005$ yields $R_i^+ = 0.50$ while $\Delta E_i = -0.005$ yields $R_i^- = 0.00505$ ($99\times$ gain asymmetry). The engine isolates three selectable policies so fuzzers can quantify this effect:
  1. `STRICT_EXACT` (exact PDF formula with safe $0/0 \to 0.0$ endpoint definition when $E_i = B_i$).
  2. `CLAMPED_BASELINE` (baselines constrained to $[b_{\min}, b_{\max}] \subset (0,1)$, e.g. $[0.05, 0.95]$).
  3. `EPSILON_REGULARIZED` (denominator $\max(1 - B_i, \varepsilon)$ with $\varepsilon$ explicitly logged, noting this breaks strict `[0,1]` scaling near endpoints).

Derived non-destructive excursion summaries per coordinate:
* Active upward excursion: $R_i^+ \in [0, 1]$
* Active downward excursion: $R_i^- \in [0, 1]$
* Signed relative excursion (per single coordinate, NOT cross-pole): $r_i = R_i^+ - R_i^- \in [-1, 1]$
* Axis conflict / ambivalence metric: $C_k = \min(E_{+k}, E_{-k}) \in [0, 1]$ for $k \in \{X, Y, Z\}$

---

## 2. Provenance & Evidence Gating (`UNRESOLVED-04`)

Each incoming event $e$ carries explicit metadata:
* `timestamp`: $t \in \mathbb{R}_{\ge 0}$
* `source_type`: $\in \{\text{EXTERNAL\_OBSERVED}, \text{SUBJECT\_REPORTED}, \text{MODEL\_GENERATED}\}$
* `evidence_type`: $\in \{\text{SENSOR}, \text{TOOL\_LOG}, \text{HUMAN\_CORROBORATED}, \text{SELF\_APPRAISAL}, \text{SYNTHETIC}\}$
* `raw_appraisal`: $\mathbf{a} \in [0, 1]^6$ (directional impulse magnitudes)
* `quality`: $q \in [0, 1]$
* `confidence`: $c \in [0, 1]$
* `uncertainty`: $\sigma \in [0, 1]$
* `corroborated`: $\text{bool}$

**Core Anti-Feedback Law:**
Under `STRICT_PROVENANCE` (default):
$$g_{\text{perm}}(e) = \begin{cases} 0 & \text{if } \text{source\_type} = \text{MODEL\_GENERATED} \text{ and not } \text{corroborated} \\ 1 & \text{otherwise} \end{cases}$$
Effective validated impulse on coordinate $i$:
$$u_i(e) = g_{\text{perm}}(e) \cdot q \cdot c \cdot (1 - \sigma) \cdot a_i$$
*(An ablation mode `UNFILTERED_BASELINE_ABUSE` sets $g_{\text{perm}} = 1$ explicitly to verify how unguarded self-interpretation manufactures runaway state/escalation.)*

---

## 3. Primary Coordinate Dynamics (`Architecture A`, Baseline Core)

To guarantee exact $\Delta t$-invariance across irregular timestamps while preserving boundedness in $[0,1]^6$ (`UNRESOLVED-03`), the reference primary engine models each coordinate $i \in \mathcal{I}$ via a bounded continuous-time leaky integrator:
$$\frac{dE_i}{dt} = -\lambda_{i,0}\,\big(E_i(t) - B_i(t)\big) + \kappa_{i,0}\,u_i(t)\,\big(1 - E_i(t)\big) + \sum_{j \ne i} \beta_{ij}\,E_j(t)\,\big(1 - E_i(t)\big)$$
* **Established Parameters:** $\lambda_{i,0} > 0$ (recovery rate back to baseline $B_i$), $\kappa_{i,0} > 0$ (input sensitivity), $\beta_{ij}$ (cross-coordinate coupling, **default `0.0`** per `UNRESOLVED-05`).
* **Domain Invariance Proof:**
  * At $E_i = 0$ (with $B_i \ge 0, u_i \ge 0, \beta_{ij} \ge 0$): $\dot{E}_i \ge \lambda_{i,0} B_i \ge 0$.
  * At $E_i = 1$: $(1 - E_i) = 0 \implies \dot{E}_i = -\lambda_{i,0}(1 - B_i) \le 0$.
  * Therefore $E_i(t) \in [0, 1]$ is positively invariant for all $t \ge 0$ when $\beta_{ij} \ge 0$ (and if negative inhibitory coupling $\beta_{ij} < 0$ is enabled experimentally, we multiply by $E_i$ to guarantee $\dot{E}_i \ge 0$ at $E_i=0$).
* **Exact Analytical Update (for piecewise-constant $u_i, B_i$ over step $\Delta t$, when $\beta_{ij} = 0$):**
  Let $k_{\text{eff}} = \lambda_{i,0} + \kappa_{i,0} u_i$ and equilibrium $E_i^* = \frac{\lambda_{i,0} B_i + \kappa_{i,0} u_i}{k_{\text{eff}}}$. Then:
  $$E_i(t + \Delta t) = E_i^* + \big(E_i(t) - E_i^*\big)\,e^{-k_{\text{eff}}\Delta t}$$
  This gives an **exact reference benchmark** against Fixed-Step Euler and RK45.

---

## 4. Adaptive Baseline Dynamics (`UNRESOLVED-02`)

Because the primary specification does not freeze a baseline ODE (`UNRESOLVED-02`), baseline migration is strictly separated from both immediate activation and escalation pressure, and gated by corroboration/duration/uncertainty:
$$\frac{dB_i}{dt} = g_{\text{base}}(t)\,\frac{1}{\tau_{B,i}}\,\big(E_i(t) - B_i(t)\big) - \frac{1}{\tau_{\text{anchor},i}}\,\big(B_i(t) - B_{i,0}\big)$$
where:
* $\tau_{B,i} \gg 1/\lambda_{i,0}$ (slow timescale, e.g., $20\times$–$100\times$ slower than $E_i$).
* $g_{\text{base}}(t) \in \{0, 1\}$ requires: corroborated/trusted evidence only, minimum sustained duration above hysteresis threshold, confidence $\ge c_{\min}$, and uncertainty $\le \sigma_{\max}$.
* Optional weak anchor $\tau_{\text{anchor},i}$ (`inf` disables anchor; finite value prevents permanent extreme saturation).
* Baseline $B_i(t)$ is **never** directly driven by escalation state $P(t)$ (`Directive §3.3`).

---

## 5. Experimental Escalation Architectures (Stage 4 Hypotheses)

All escalation variables are bounded in $[0, 1]$ and strictly separated from $B(t)$.

### 5.1 Escalation Driving Signal $F(t)$ (Ablatable Components)
For any coordinate subset $S \subseteq \mathcal{I}$ (global $S = \mathcal{I}$; axis $S = \{+k, -k\}$; single coordinate $S = \{i\}$):
$$F_S(t) = \sum_{i \in S} w_i \cdot \max\!\big(0,\, R_i^\uparrow(t) - \theta_i\big)^p + \eta \sum_{i \in S} u_i^{\text{esc}}(t) + \gamma_{\text{co}} \sum_{\substack{j, k \in S \\ j < k}} R_j^\uparrow(t)\,R_k^\uparrow(t)$$
Ablation flags allow turning off relative threshold ($p=1, \theta=0$), direct shock ($\eta=0$), or coincidence ($\gamma_{\text{co}}=0$) independently. Define the interval-local escalation permission gate:

$$g_{\text{esc}}(t) = \begin{cases}1 & \text{if at least one active event covers the current step midpoint and its provenance decision permits escalation}\\0 & \text{otherwise.}\end{cases}$$

Under standard provenance policies, an event must be independently corroborated and pass quality/confidence/uncertainty checks to set $g_{\text{esc}}(t)=1$. Primary input is aggregated separately as $u^{\text{primary}}(t)=\sum_{e\in\mathcal{A}(t),\,\mathrm{permitted\_for\_primary}(e)} w_e a_e$; rejected or quarantined events contribute exactly zero and are never included in this sum. An uncorroborated external or subject-reported event may still be accepted for primary activation where its provenance decision permits, but it cannot drive escalation or baseline migration. The shock term uses a separate $u_i^{\text{esc}}(t)$ formed only from active events whose provenance decision permits escalation; primary activation uses its own accepted $u_i^{\text{primary}}(t)$. `UNFILTERED_CONTROL` deliberately bypasses this rule as a negative control only. The gate is evaluated for each integration interval; it does not persist after the active event interval ends.

**Baseline permission aggregation (current implementation; P7 follow-up):** `perm_base` is still aggregated with step-wide Boolean OR across active events. A single baseline-permitted event therefore opens the baseline gate for the whole integration step; coordinate/event-specific aggregation and dwell semantics remain deferred to P7. This is intentionally recorded as an unresolved policy detail, not represented as a coordinate-local gate.

**No autonomous R-feedback tail in v0.1:** $R_i^\uparrow$ and $\theta_{\text{rel}}$ can contribute to $F_S(t)$ only while $g_{\text{esc}}(t)=1$. High residual displacement without an active permitted event cannot replenish $P$. When $g_{\text{esc}}(t)=0$, the escalation equation reduces to pure decay, $\dot P=-\alpha_{\text{down}}P$ (or $-\alpha_{\text{down,mode1}}P$ in Architecture C mode 1); under a frozen decay rate, $P(t+\Delta t)=P(t)e^{-\alpha_{\text{down}}\Delta t}$. An optional research-only `allow_unforced_r_feedback` switch is not implemented and remains disabled by design in v0.1.

### 5.2 Architecture B1 — One Global Continuous Escalation State $P(t) \in [0, 1]$
$$\frac{dP}{dt} = \alpha_{\text{up}}\,g_{\text{esc}}(t)\,F_{\mathcal{I}}(t)\,\big(1 - P(t)\big) - \alpha_{\text{down}}\,P(t)$$
Modulates primary coordinates via coordinate-specific coupling weights $(m_{\lambda,i}, m_{\kappa,i}) \ge 0$:
$$\lambda_i(P) = \frac{\lambda_{i,0}}{1 + m_{\lambda,i}\,P(t)}, \qquad \kappa_i(P) = \kappa_{i,0}\,\big(1 + m_{\kappa,i}\,P(t)\big)$$

### 5.3 Architecture B2 — Three Axis-Level Escalation States $\mathbf{P}(t) = [P_X, P_Y, P_Z] \in [0, 1]^3$
For each axis $k \in \{X, Y, Z\}$ with coordinate pair $S_k = \{+k, -k\}$:
$$\frac{dP_k}{dt} = \alpha_{\text{up},k}\,g_{\text{esc}}(t)\,F_{S_k}(t)\,\big(1 - P_k(t)\big) - \alpha_{\text{down},k}\,P_k(t)$$
Both $+k$ and $-k$ on axis $k$ are modulated by $P_k(t)$ via $(\lambda_{\pm k}(P_k), \kappa_{\pm k}(P_k))$, without cross-contaminating unrelated axes.

### 5.4 Architecture B3 — Six Directional Escalation States $\mathbf{P}(t) \in [0, 1]^6$
For each individual coordinate $i \in \mathcal{I}$:
$$\frac{dP_i}{dt} = \alpha_{\text{up},i}\,g_{\text{esc}}(t)\,F_{\{i\}}(t)\,\big(1 - P_i(t)\big) - \alpha_{\text{down},i}\,P_i(t)$$
Modulates only coordinate $i$ via $(\lambda_i(P_i), \kappa_i(P_i))$.

### 5.5 Architecture C — Hybrid Operating-Mode System ($P(t) + m(t) \in \{0, 1\}$)
Retains global continuous pressure $P(t) \in [0, 1]$ plus discrete mode $m(t) \in \{0, 1\}$ and dwell timer $\tau_{\text{dwell}}$. Its continuous pressure equation uses the B1 form and the same interval-local $g_{\text{esc}}(t)$ gate, with $\alpha_{\text{down,mode1}}$ when $m=1$:
* **Transition $0 \to 1$:** $P(t) \ge \theta_{\text{on}}$ sustained for $\tau_{\text{dwell}} \ge T_{\text{enter}}$ (or $P(t) \ge \theta_{\text{crit}}$ immediate shock).
* **Transition $1 \to 0$:** $P(t) \le \theta_{\text{off}}$ ($\theta_{\text{off}} < \theta_{\text{on}}$) sustained for $\tau_{\text{cool}} \ge T_{\text{exit}}$.
* **Mode-Dependent Dynamics:**
  $$\lambda_i^{(m)}(P) = \frac{\lambda_{i,0}^{(m)}}{1 + m_{\lambda,i} P}, \qquad \kappa_i^{(m)}(P) = \kappa_{i,0}^{(m)}(1 + m_{\kappa,i} P)$$
  plus optional mode-1 temporary attractor offset $B_{\text{eff},i}^{(1)} = \min(1, B_i + \Delta B_i^{(1)})$ (without modifying $B_i$ itself) and mode-1 cross-coordinate suppression $W_{ij}^{(1)}$.


## P5-P7 implementation clarifications

- Baseline dwell is a six-coordinate vector. Each coordinate accumulates dwell only while that coordinate independently has baseline permission and exceeds the configured displacement threshold; loss of either condition resets only that coordinate's timer.
- Escalation state shape is architecture-specific and strict at the simulation boundary: A/B1/C (1,), B2 (3,), B3 (6,). Cross-architecture conversion is never implicit; use convert_state_for_arch() with an explicit policy.
- run_simulation(..., resume=False) is a fresh-episode contract. A state with nonzero time or sequence requires resume=True; resumed event/custom times are absolute simulation times and the returned clock remains continuous.
- Event impulses remain additive and non-negative; u_step is not capped to one. The primary state update's (1-E) factor and final domain enforcement keep E in [0,1]^6; input magnitude is not itself a state coordinate.
- Non-empty event IDs are unique within a run. Zero-duration and out-of-horizon events are counted in IntegrationDiagnostics.dropped_events and named in diagnostic notes.
- Baseline permission is coordinate-local and requires positive effective impulse on that coordinate; permission on one coordinate cannot authorize baseline migration on another.
- EvidenceType and significance remain validated metadata reserved for future calibrated policy. They do not currently alter event weighting or provenance permission.