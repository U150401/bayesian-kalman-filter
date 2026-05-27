---
marp: true
theme: default
paginate: true
header: 'Kalman Filter: A Bayesian Perspective'
footer: 'Bayesian and Statistical Programming — Final Project'
math: katex
---

<!-- _class: lead -->

# The Kalman Filter: A Bayesian Perspective

### From the Gaussian–Gaussian conjugate update to MCMC and back

**Bayesian and Statistical Programming — Final Project**

---

# Why this talk

The Kalman filter is usually taught as a set of matrix equations.

That hides what it actually is:

> The **exact closed-form posterior** of recursive Bayesian estimation
> for the linear Gaussian state-space model.

This talk:

1. Derives the filter from **Bayes' theorem** — not from algebra.
2. Positions it inside the wider **Bayesian / MCMC toolkit**.
3. Applies the whole pipeline to **2-D GPS tracking** — synthetic and real.

---

# Outline

| # | Section |
|---|---------|
| 1 | The Bayesian filtering recursion |
| 2 | Kalman filter = Gaussian–Gaussian conjugate update |
| 3 | MCMC: Metropolis–Hastings for parameter estimation |
| 4 | Particle filter: when Kalman breaks |
| 5 | GPS application — synthetic, real, MH on noise params |
| 6 | Take-aways |

---

# 1. The Bayesian filtering problem

State-space model:

$$\mathbf{x}_t = f(\mathbf{x}_{t-1}) + \boldsymbol\varepsilon_t \qquad \text{(transition)}$$

$$\mathbf{y}_t = h(\mathbf{x}_t) + \boldsymbol\eta_t \qquad \text{(observation)}$$

**Goal:** the filtering posterior $p(\mathbf{x}_t \mid \mathbf{y}_{1:t})$.

Recursion — two steps:

- **Predict** (Chapman–Kolmogorov): $p(\mathbf{x}_t\mid\mathbf{y}_{1:t-1}) = \int p(\mathbf{x}_t\mid\mathbf{x}_{t-1})\,p(\mathbf{x}_{t-1}\mid\mathbf{y}_{1:t-1})\,d\mathbf{x}_{t-1}$
- **Update** (Bayes): $p(\mathbf{x}_t\mid\mathbf{y}_{1:t}) \propto p(\mathbf{y}_t\mid\mathbf{x}_t)\,p(\mathbf{x}_t\mid\mathbf{y}_{1:t-1})$

Exact — but the integral is generally intractable.

---

# 2. Linear Gaussian special case → Kalman

Assume $f, h$ linear; noise Gaussian. Two facts:

1. Affine transforms of Gaussians are Gaussian.
2. Product of two Gaussians (in the same variable) is Gaussian.

⟹ if $p(\mathbf{x}_0)$ is Gaussian, **every** distribution in the recursion stays Gaussian.

The whole posterior is summarised by mean $\hat{\mathbf{x}}$ and covariance $\mathbf{P}$.

---

# Scalar derivation in two lines

Posterior at $t-1$ Gaussian. **Update step:**

$$p(x_t\mid y_{1:t}) \propto \mathcal{N}(y_t;\,cx_t,r)\;\mathcal{N}(x_t;\,\mu_{t\mid t-1},\sigma^2_{t\mid t-1})$$

Take log → quadratic in $x_t$ → posterior Gaussian. **Complete the square:**

$$\boxed{\;\frac{1}{\sigma^2_{t\mid t}} = \frac{1}{\sigma^2_{t\mid t-1}} + \frac{c^2}{r}, \qquad
\frac{\mu_{t\mid t}}{\sigma^2_{t\mid t}} = \frac{\mu_{t\mid t-1}}{\sigma^2_{t\mid t-1}} + \frac{c\,y_t}{r}\;}$$

That **is** the Kalman update — precisions add, natural parameters add.

The Kalman gain form is the same equation rearranged for interpretability.

---

# The multivariate filter

**Predict:**

$$\hat{\mathbf{x}}_{t|t-1} = \mathbf{F}\,\hat{\mathbf{x}}_{t-1|t-1}, \quad \mathbf{P}_{t|t-1} = \mathbf{F}\,\mathbf{P}_{t-1|t-1}\,\mathbf{F}^\top + \mathbf{Q}$$

**Update:** innovation $\boldsymbol\nu_t = \mathbf{y}_t - \mathbf{H}\hat{\mathbf{x}}_{t|t-1}$, innovation covariance $\mathbf{S}_t = \mathbf{H}\,\mathbf{P}_{t|t-1}\,\mathbf{H}^\top + \mathbf{R}$, gain $\mathbf{K}_t = \mathbf{P}_{t|t-1}\,\mathbf{H}^\top\,\mathbf{S}_t^{-1}$

$$\hat{\mathbf{x}}_{t|t} = \hat{\mathbf{x}}_{t|t-1} + \mathbf{K}_t\,\boldsymbol\nu_t, \qquad \mathbf{P}_{t|t} = (\mathbf{I} - \mathbf{K}_t\mathbf{H})\,\mathbf{P}_{t|t-1}$$

- $\hat{\mathbf{x}}_{t|t}$ is *simultaneously* posterior mean, MAP, and MVUE — coincide only because of Gaussianity.
- Cost is $\mathcal{O}(n^3)$ per step, **independent of $t$**.

---

# Free side product: marginal likelihood

Prediction-error decomposition (Harvey, 1989):

$$\log p(\mathbf{y}_{1:T}\mid\boldsymbol\theta) = -\tfrac{1}{2}\sum_{t=1}^T \bigl[\log|\mathbf{S}_t| + \boldsymbol\nu_t^\top \mathbf{S}_t^{-1} \boldsymbol\nu_t + m\log 2\pi\bigr]$$

- No extra computation — innovations and $\mathbf{S}_t$ are already produced by the filter.
- Makes the Kalman filter the natural **likelihood evaluator inside MCMC**.
- $\boldsymbol\nu_t^\top \mathbf{S}_t^{-1} \boldsymbol\nu_t$ is the **NIS diagnostic** for free.

This is the bridge to Section 3.

---

# 3. Parameter estimation: MH on Kalman

Treat $\boldsymbol\theta = (\sigma_a, \sigma_\text{GPS}, \dots)$ as Bayesian unknowns.

**Random-walk Metropolis–Hastings:**

1. Propose $\boldsymbol\theta^* \sim q(\cdot\mid\boldsymbol\theta_i)$ (symmetric Gaussian on log-scale).
2. Run KF at $\boldsymbol\theta_i$ and $\boldsymbol\theta^*$ → marginal log-likelihoods.
3. Accept with $\alpha = \min\!\bigl(1,\,p(\mathbf y\mid\boldsymbol\theta^*)\,p(\boldsymbol\theta^*) / p(\mathbf y\mid\boldsymbol\theta_i)\,p(\boldsymbol\theta_i)\bigr)$.

**Diagnostics — non-negotiable:**

| Diagnostic | What it catches | Target |
|------------|-----------------|--------|
| Acceptance rate | Proposal too wide/narrow | 0.2–0.5 |
| Trace plots | Failure to mix | Visual stability |
| ESS | Highly autocorrelated chain | $\gtrsim 10^3$ |
| Gelman–Rubin $\hat R$ | Chains stuck in different modes | $\leq 1.01$ |

---

# 4. When Kalman breaks: bootstrap particle filter

Non-linear $h$ ⟹ posterior no longer Gaussian, integral has no closed form.

**Particle approximation:**

$$p(\mathbf x_t\mid\mathbf y_{1:t}) \approx \sum_{i=1}^N w_t^{(i)}\,\delta(\mathbf x_t - \mathbf x_t^{(i)})$$

Cycle: propagate → reweight by likelihood → resample if $N_\text{eff} < N/2$.

| | Kalman | Particle filter |
|---|---|---|
| Model class | Linear-Gaussian | Arbitrary |
| Solution | **Exact** | Approximate; consistent as $N\to\infty$ |
| Cost | $\mathcal O(n^3)$/step | $\mathcal O(Nm)$/step, parallelisable |
| Multi-modal posterior | ✗ | ✓ |

---

# 5. GPS tracking — the full pipeline

State $\mathbf x = [p_x, p_y, v_x, v_y]^\top$. Constant-velocity transition. Position-only observation.

$$\mathbf Q = \sigma_a^2\,Q_0(\Delta t), \qquad \mathbf R = \sigma_\text{GPS}^2\,\mathbf I_2$$

Pipeline:

1. **Synthetic trajectory** (ground truth) → validate filter behaviour.
2. **2σ credible ellipses** → Bayesian visualisation of posterior.
3. **NIS diagnostic** → filter sanity check without ground truth.
4. **Real public GPX trace** (Slovenia 2010 hike) → tune via NIS only.
5. **2-D MH** on $(\sigma_a, \sigma_\text{GPS})$ with full diagnostics.

---

# 5.1  Synthetic results

| Metric | Raw GPS | Kalman |
|---|---:|---:|
| Mean position error | 3.57 m | 2.11 m |
| Steady-state $1\sigma$ position uncertainty | 3.00 m | 1.36 m |
| Velocity RMSE (never measured!) | — | 0.57 m/s |
| Reduction | — | **~41%** |

- The filter exploits smooth-velocity dynamics to suppress GPS noise.
- Velocity emerges from position differences — no extra sensor needed.
- Posterior covariance gives calibrated uncertainty *for free*.

---

# 5.2  Covariance shrinks to its Riccati fixed point

![w:900](figures/covariance_evolution.gif)

Left: 2σ position credible ellipse evolving step-by-step from the diffuse prior $\mathbf{P}_0 = 100\,\mathbf{I}$.  Right: $\log_{10}\det\mathbf{P}^{(\text{pos})}_{t|t}$ — the covariance "volume" — converging to the discrete algebraic Riccati equation's fixed point.

---

# 5.3  Credible ellipses + NIS diagnostic

**Left:** $2\sigma$ posterior credible ellipses every 10 steps — the Bayesian visualisation.

**Right:** NIS $\epsilon_t = \boldsymbol\nu_t^\top\mathbf S_t^{-1}\boldsymbol\nu_t \sim \chi^2_2$ under correct specification.

- Mean NIS ≈ 2.1 (target 2.0)
- 93.7% of values inside 95% $\chi^2_2$ band (target 95%)

⟹ Filter is consistent with its assumed noise model — **without needing ground truth**.

This is the only valid sanity check on real data.

---

# 5.3  Real GPX trace

`cerknicko-jezero.gpx` — 173 trackpoints, 41 min, Slovenian hiking log (open-source).

- Parse XML, project lat/lon → local east/north (equirectangular).
- Tune $\sigma_a$ by **bisection on mean NIS = 2** (closed-loop, ground-truth-free).
- Best $\sigma_a$ ≈ 0.015 m/s² gives mean NIS 2.09.

Filtered trajectory + 2σ ellipses: posterior widens on sharp turns where the constant-velocity model is least adequate. Exactly the diagnostic behaviour expected.

---

# 5.4  MH on the GPS noise parameters

4 chains × 4500 post-burn samples on $(\log\sigma_a, \log\sigma_\text{GPS})$ — synthetic data.

| Diagnostic | $\log\sigma_a$ | $\log\sigma_\text{GPS}$ |
|---|---:|---:|
| $\hat R$ | 1.0002 | 1.0017 |
| ESS | 1677 | 2615 |
| Acceptance rate | 0.27–0.28 (all 4 chains) | |

- Marginals contain true values inside 95% credible intervals.
- Joint posterior near-circular (correlation ≈ 0) ⟹ data informative enough to separate process from measurement noise.
- In short or weakly informative datasets the same machinery would reveal a posterior ridge — invisible to a point estimate.

---

# 6. Take-aways

1. **Kalman filter = exact Bayesian posterior** of a linear-Gaussian SSM, derived from the Gaussian–Gaussian conjugate update applied recursively. No heuristic.
2. **Three faces of one problem.** Kalman (states, linear-Gaussian) • MH-on-Kalman (parameters, any model) • Particle filter (states, any model). Not competitors — complementary.
3. **Diagnostics are not optional.** NIS for the filter, ESS + $\hat R$ for MCMC. Without them, no inference is trustworthy.
4. **The filter's calibrated uncertainty is its real value.** $\mathbf P_{t|t}$ gives credible regions for free; MH gives the full posterior over parameters — both are invisible to a point estimate.

---

<!-- _class: lead -->

# Thank you

## Questions?

**Code & paper:** `notebooks/kalman_filter_bayesian.ipynb`, `paper/paper.md`

**Key references:** Kalman (1960) • Bishop (2006) §2.3.3 • Särkkä (2013) §4.3 • Gordon *et al.* (1993) • Gelman *et al.* (2013) §11
