# Sound Field Reconstruction with Gaussian Processes – Exercise Guide

This README accompanies the student exercise notebook `SF_GPs_Exercise.ipynb` and the kernel skeleton `kernel_fncs.py` in the `exercise/` directory. Use it as a roadmap while implementing TODOs.

---

## 1. Learning Objectives

By completing the exercise you will:

- Simulate 2D acoustic sound fields (plane waves, superpositions, diffuse ensembles).
- Understand the role of Gaussian Process (GP) kernels in encoding spatial priors.
- Implement custom kernels (RBF, rotational anisotropic, Bessel) and use provided plane wave kernels.
- Train GPs via marginal log-likelihood (MLL) optimisation and interpret learned hyperparameters.
- Reconstruct a complex acoustic field from sparse samples and evaluate accuracy + uncertainty.
- Explore extensions: complex-valued joint models, active learning, multi-frequency reconstruction.

---

## 2. Folder Structure

```text
exercise/
  SF_GPs_Exercise.ipynb    # Student notebook with tasks & TODOs
  kernel_fncs.py           # Kernel skeleton (fill in RBF, anisotropic, Bessel)
  README_exercise.md       # This guide
utils.py                   # Helper functions (grid creation, plotting, etc.) at repo root
```

Make sure Python can import `exercise.kernel_fncs` (working directory usually repo root when launching VS Code).

---

## 3. Prerequisites & Setup

Dependencies (minimum): `torch`, `gpytorch`, `numpy`, `matplotlib`.
Optional: `seaborn`, `plotly` for richer visualisations.

Install (uncomment inside notebook or run in shell):

```bash
pip install torch gpytorch numpy matplotlib
```

GPU acceleration helps but is not required (data sizes are modest).

Set a reproducible seed early:

```python
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
```

---

## 4. Conceptual Physics Link

Time-harmonic pressure fields (with implicit factor $e^{-j \omega t}$) satisfy the Helmholtz equation:

\[(\nabla^2 + k^2) p = 0\]

Kernels like plane-wave expansions and Bessel $J_0$ approximate solution spaces of this PDE. This is why they capture oscillatory spatial structure better than a purely smooth RBF.

---

## 5. Section Overview & Deliverables

| Section | Focus | Key Deliverable |
|---------|-------|-----------------|
| 1 | Field simulation | Arrays for `pf_single`, `pf_super`, `pf_diffuse` (+ noisy versions) |
| 2 | Sparse measurements | `meas_pts`, `meas_vals_complex` (split real/imag) |
| 3 | Kernel instantiation & priors | Working implementations or instantiated objects; prior sample heatmaps |
| 4 | Basic GP regression | Trained isotropic model + mean/std plots + RMSE |
| 5 | Hyperparameter interpretation | Printed noise variance, outputscale, lengthscale; optional MLL decomposition |
| 6 | Kernel comparison | Table: RMSE, correlation, avg stddev per kernel + visual panels |
| 7 | Stretch goals | At least one extension (e.g., complex joint model) |
| 8 | Discussion | Short written answers / bullet reflections |

---

## 6. Implementing Kernels (`kernel_fncs.py`)

The file contains TODO placeholders raising `NotImplementedError`. Implement these in order:

1. Isotropic RBF:
   - Formula: $k(x,x') = \alpha^2 \exp(-\tfrac{1}{2}\|x-x'\|^2/\rho^2)$
   - Use `self.lengthscale` provided by base class; ensure broadcasting works.
2. Rotational Anisotropic RBF:
   - Rotate inputs: `x_rot = x @ Q.T` then apply ARD lengthscales elementwise.
   - Distance term: $(x_{rot}-x'_{rot})^T \Lambda^{-2} (x_{rot}-x'_{rot})$ with $\Lambda = diag(\rho_1, \rho_2)$.
3. Bessel Kernel (Physics-inspired):
   - $ k(x,x') = \sigma^2 J_0(k\|x-x'\|) $
   - Use `torch.cdist`; add small jitter when used in models for numerical stability.
   - Use `torch.special.bessel_j0` to compute the Bessel function of the first kind of order zero.

Plane wave kernels are provided; examine them to understand directional superposition modelling.

### Tips

- Always guard diagonals: if `diag=True`, return a vector of variances (output scale or sum of weights).
- Add minimal jitter before forming an MVN: `K = K + 1e-3*I` to avoid Cholesky failures.
- Keep parameter magnitudes moderate initially (e.g., outputscale ≈ 1, lengthscales ≈ 1–3 relative to domain span).

---

## 7. Training Strategy

- Use `gpytorch.likelihoods.GaussianLikelihood()` for real part first.
- Optimiser: `Adam` with learning rate 0.01–0.1 for small problems.
- Iterations: 150–300 (isotropic baseline), 100–200 (comparisons).
- Monitor negative MLL; early plateau may indicate kernel mismatch or too large LR.
- Print key hyperparameters periodically to see convergence trends.

---

## 8. Evaluation Metrics

Beyond real-part RMSE:

- Complex RMSE: `sqrt(mean(abs(p_hat - p_true)**2))`
- Phase error: mean absolute difference of `angle(p_hat) - angle(p_true)`.
- Pearson correlation: `torch.corrcoef` on flattened fields.
- Optional structural similarity: apply SSIM on magnitude maps (requires extra libs).

Choose the correct noiseless reference (`pf_single`, `pf_super`, or `pf_diffuse`) corresponding to your selected noisy field.

---

## 9. Choosing Plane-Wave Basis Size

Angular spacing $\Delta\theta \approx 2\pi/L$. For region diameter $D$ and wavelength $\lambda$, aim for $\Delta\theta \lesssim \lambda/D$ to avoid underrepresenting interference patterns. Increase `L` for diffuse fields.

---

## 10. Interpreting Uncertainty

Posterior variance is conditional on the chosen kernel. Low variance can be misleading if the kernel family cannot represent the true oscillatory structure. Inspect residual maps or difference fields.

---

## 11. Active Learning (Stretch)

Candidate criteria for next measurement point:

- Max predictive variance.
- Max expected information gain (largest decrease in log-determinant of covariance).
- Integrated variance reduction (approximate global impact).
- Hybrid utility combining variance and spatial coverage.

Implement by evaluating variance on a candidate grid and picking argmax; update training set and retrain or incrementally update.

---

## 12. Multi-Frequency Extension (Stretch)

Loop over a set of frequencies $f_i$ → wavenumbers $k_i$. Either:

- Fit independent GPs per frequency (simplest), or
- Share directional basis directions and allow frequency-dependent weights, or
- Use spectral mixture kernel capturing multiple peaks in spatial frequency domain.

Track how lengthscale or plane-wave weights evolve with $k$.

---

## 13. Common Pitfalls & Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| Cholesky failure | Ill-conditioned K | Add/raise jitter (1e-6 → 1e-3), scale inputs |
| Flat MLL | LR too low/high or poor init | Adjust LR; reinitialise lengthscale/outputscale |
| High noise variance | Kernel underfitting oscillations | Use oscillatory kernel (Bessel / plane wave / periodic) |
| Overfitting noise | Lengthscale too small | Increase lengthscale or add prior constraints |
| Directional artefacts | Too few plane-wave directions | Increase L; refine angular spacing rule |

---

## 14. Suggested Order of Work

1. Section 1 simulation + visual checks.
2. Section 2 measurements.
3. Implement RBF kernel; run Section 4 basic regression.
4. Implement rotational and Bessel; sample priors (Section 3).
5. Hyperparameter interpretation (Section 5).
6. Kernel comparison (Section 6).
7. Pick at least one stretch goal (Section 7).
8. Write reflections (Section 8).

---

## 15. Optional Enhancements

- Add a spectral mixture kernel (sum of Gaussians in spatial frequency) for multi-wavelength fields.
- Implement boundary-aware kernel by combining Bessel with low-rank corrections learned from wall-proximal samples. This probably needs RIR simulations or empirical data near boundaries.
- Introduce ARD on plane-wave weights with sparsity-inducing penalty (L1) for automatic directional selection.

---

## 17. License / Usage

Educational scaffold only.

---

## 18. Quick Checklist Before Submission

- [ ] All TODOs implemented or reasoned about.
- [ ] Kernel implementations tested (prior sampling + regression).
- [ ] Comparison table generated.
- [ ] At least one stretch goal attempted.
- [ ] Reflections written with physics + statistical insight.

Good luck and explore creatively! If you hit a roadblock, examine simpler kernels first, then add complexity.
