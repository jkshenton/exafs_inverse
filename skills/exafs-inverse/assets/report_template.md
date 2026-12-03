---
title: "{{TITLE}}"
subtitle: "{{SUBTITLE}}"
date: "{{DATE}}"
format:
  html:
    theme: cosmo
    css: custom.css
    toc: true
    toc-depth: 3
    toc-location: left
    number-sections: true
    embed-resources: true
    smooth-scroll: true
    fig-cap-location: bottom
    code-fold: true
    code-tools: false
    title-block-banner: "#1b365d"
    title-block-banner-color: "#ffffff"
    html-math-method: mathjax
---

<!--
Template usage:
- Replace every {{PLACEHOLDER}} token. Remove any <!-- ... --> guidance comments when done.
- Figures are expected next to this file in figures/ with the seven names below.
- Omit "Training" details and Test Case A if you are running inference-only on a
  pre-trained checkpoint. Omit Test Case B if there is no experimental spectrum.
- Keep the Quarto YAML above unchanged so the house style (custom.css) applies.
-->

## What This Code Does

Once a smooth GNN surrogate is trained on MD + FEFF8 snapshots, **neither MD simulations nor FEFF8 need to be run again at inference time**. The trained checkpoint (`{{CHECKPOINT_PATH}}`) unlocks two fast, purely JAX post-training workflows on {{HARDWARE_SHORT}}:

1. **Differentiable forward prediction:** Map any 3D local cluster or harmonic crystal parameter set $({{PARAMS_FORWARD}})$ directly to thermally averaged $k^2\chi(k)$ and complex $\tilde{\chi}(R)$ in milliseconds.
2. **Gradient-based inverse design from spectra:** Given any target experimental or simulated spectrum $\chi_{\text{target}}(k)$, backpropagate complex $R$-space R-factor gradients $\nabla_\theta \mathcal{R}_R$ through the FFT, the frozen GNN, and the correlated harmonic covariance to recover {{FITTED_PARAMS}} in seconds via L-BFGS-B or Adam.

![End-to-end workflow: one-time offline GNN training from MD + FEFF8 snapshots (top) enables fast post-training inference and gradient-based inverse fitting directly from experimental or simulated EXAFS spectra (bottom).](figures/fig0_workflow_diagram.png){#fig-workflow width="100%"}

## Summary

This case study implements and validates that differentiable EXAFS pipeline on {{MATERIAL_DESCRIPTION}}. The code combines three differentiable modules:

1. A **Fourier-transform layer** that reproduces Larch's `xftf` and returns finite gradients with respect to $\Delta E_0$.
2. A **smooth E(3)-invariant graph neural network** (GNN) that maps a local atomic cluster to $k^2\chi(k)$, trained once on FEFF8 spectra computed for molecular-dynamics (MD) snapshots.
3. A **correlated harmonic spring ensemble** on a periodic {{LATTICE}} supercell, whose covariance is differentiable in {{COVARIANCE_PARAMS}} and gives exact analytical MSRDs.

Gradients flow end-to-end from a complex $R$-space misfit through the frozen GNN and the covariance square root back to the physical parameters, so L-BFGS-B converges in a handful of iterations.

| Result | Value |
|:--|:--|
| Held-out ensemble R-factor, $R\in[{{R_LO}}, {{R_HI}}]$ Å (target $<0.02$) | **{{TEST_ENSEMBLE_RFACTOR_1_6}}** |
| Test Case A (held-out MD), $\Delta a$ vs. MD | {{CASE_A_DELTA_A}} |
| Test Case A, $\sigma^2_1$ relative error vs. MD (absorbers {{ABSORBERS}}) | {{CASE_A_SIG1_ERR}} |
| Test Case A, $\sigma^2_2$ relative error vs. MD (absorbers {{ABSORBERS}} / all {{N_ATOMS}} atoms) | {{CASE_A_SIG2_ERR_ABS}} / {{CASE_A_SIG2_ERR_ALL}} |
| Test Case B (experimental {{MATERIAL}}), $[{{CASE_B_WINDOW_SHORT}}]$ Å: $a$, $R_{\text{eval}}$ | {{CASE_B_DEFAULT_A}} Å, {{CASE_B_DEFAULT_R_EVAL}} |
| Automated tests | {{TESTS_SUMMARY}} |

: Headline results. {#tbl-summary}

::: {.callout-note}
## Scope
All numbers below come from {{HARDWARE_FULL}} runs with {{SOFTWARE_VERSIONS}}. The forward model is trained on {{TRAINING_SCOPE}} ({{TEMPERATURE_DESCRIPTION}}, {{VOLUME_DESCRIPTION}}). The limits this places on the inverse problem are discussed in @sec-discussion.
:::

## Data

### Simulated spectra

The training data pair an MD trajectory of {{MATERIAL_DESCRIPTION}} with FEFF8 {{EDGE}}-edge calculations:

- **Trajectory:** `{{TRAJECTORY_FILE}}`, {{N_FRAMES}} frames of {{N_ATOMS}} {{ELEMENT}} atoms in a {{SUPERCELL_DESCRIPTION}} cell with $a_{\text{cell}} = {{A_CELL}}$ Å, i.e. $a = {{A_LATTICE}}$ Å, at {{TEMPERATURE_K}} K.
- **Spectra:** `{{RESULTS_FILE}}` holds one FEFF8 spectrum per (frame, absorber) pair. We use {{N_TRAIN_FRAMES_USED}} frames (slice `{{FRAME_SLICE}}`) and {{N_SITES}} absorbing sites per frame, giving {{N_SNAPSHOTS}} snapshots. Each spectrum covers $k\in[{{K_MIN}}, {{K_MAX}}]$ Å$^{-1}$ with $\Delta k = {{DK}}$ Å$^{-1}$ ({{N_K}} grid points).
- **Data guards:** {{DATA_GUARDS}}

<!-- Optional: remove this subsection if there is no experimental spectrum. -->
### Experimental spectrum

`{{EXP_FILE}}` is an experimental {{MATERIAL}} {{EDGE}}-edge $\chi(k)$ with {{EXP_N_POINTS}} points over $k\in[{{EXP_K_MIN}}, {{EXP_K_MAX}}]$ Å$^{-1}$. It is used only in Test Case B and was never seen in training.

### Splits

Splitting is by MD frame, not by snapshot, so no frame leaks between sets (@tbl-splits).

| Set | MD frames | Snapshots |
|:--|--:|--:|
| Train | {{N_FRAMES_TRAIN}} | {{N_SNAP_TRAIN}} |
| Validation | {{N_FRAMES_VAL}} | {{N_SNAP_VAL}} |
| Test | {{N_FRAMES_TEST}} | {{N_SNAP_TEST}} |

: Frame-level data split. {#tbl-splits}

## Differentiable Forward Model

### Fourier-transform layer (`exafs_inverse/fft.py`)

The layer applies the $k^2$-weighted, windowed Fourier transform in JAX. It matches Larch's `xftf` applied to `aggregates/overall_average` in `{{RESULTS_FILE}}`:

- $r$ grid spacing $dr = {{DR}}$ Å; the $|\chi(R)|$ peak is at index {{PEAK_INDEX}}, $R = {{PEAK_R}}$ Å, with `chir_mag = {{PEAK_MAG}}`.
- Correlation with Larch {{LARCH_CORR}}; agreement is {{FFT_PRECISION_F64}} in float64 and {{FFT_PRECISION_F32}} relative in float32.

The edge-energy shift enters through the photoelectron wavenumber,

$$
k' = \sqrt{\max\!\left(k^2 - {{HBAR_FACTOR}}\,\Delta E_0,\; 0\right)}.
$$

A naive `jnp.sqrt(jnp.maximum(...))` returns `NaN` gradients where the argument reaches zero, because the derivative of $\sqrt{x}$ diverges there. We use the double-`where` pattern: the argument is first replaced by a safe positive value on the clipped branch, and the square root is taken of that value. The gradient with respect to $\Delta E_0$ is then finite and zero for $k^2 \le {{HBAR_FACTOR}}\,\Delta E_0$.

### Smooth E(3)-invariant GNN (`exafs_inverse/model.py`)

The GNN predicts $k^2\chi(k)$ from a cluster centred on the absorber. Inverse design needs a function that is smooth in atomic positions, so every discrete choice in the architecture is replaced by a $C^1$ gate.

- **Graph:** dense and masked, `max_nodes = {{MAX_NODES}}`, with about {{N_CLUSTER_ATOMS}} valid {{ELEMENT}} atoms inside $R_{\text{cluster}} = {{R_CLUSTER}}$ Å.
- **Features:** element embeddings (`num_elements = {{NUM_ELEMENTS}}`, `emb_dim = {{EMB_DIM}}`) and {{N_RBF}} Gaussian radial basis functions on $[{{RBF_MIN}}, {{RBF_MAX}}]$ Å. Only interatomic distances enter, so the model is E(3)-invariant.
- **Cutoffs:** $C^1$ cosine envelopes, `r_cut_abs = {{R_CUT_ABS}}` Å for absorber–scatterer edges and `r_cut_ss = {{R_CUT_SS}}` Å for scatterer–scatterer edges.
- **Boundary decoupling:** the envelope $f_{\text{cut}}(r_{0j}, {{R_CUT_ABS}})$ gates the scatterer–scatterer messages and the readout pooling (`abs_env`). An atom that crosses the {{R_CUT_ABS}} Å cluster boundary therefore leaves the prediction with zero value and zero derivative. The prediction has no jump when the cluster membership changes.
- **Body:** {{NUM_LAYERS}} gated SiLU message-passing layers (`hidden_dim = {{HIDDEN_DIM}}`) with `LayerNorm`.

### Correlated periodic harmonic spring network (`exafs_inverse/ensemble.py`)

Thermal disorder is generated from a harmonic model on a {{SUPERCELL_N}} supercell ($N={{N_SUPERCELL_ATOMS}}$ atoms). Each atom has {{N_NN1}} first-neighbour springs ($k_1$) and {{N_NN2}} second-neighbour springs ($k_2$). The ${{HESSIAN_DIM}}\times{{HESSIAN_DIM}}$ Hessian is linear in the two force constants,

$$
H(k_1, k_2) = k_1 H_1 + k_2 H_2 ,
$$

where $H_1, H_2$ are constant precomputed matrices built from the {{LATTICE}} unit bond directions (independent of $a$; the lattice parameter enters solely through the equilibrium positions $a\,\mathbf{r}_0^{\text{unit}}$). Displacements are Gaussian with covariance $\Sigma = k_B T\,H^{+}$, sampled as $\mathbf{u} = S\boldsymbol{\xi}$ with the symmetric square root

$$
S = \sqrt{k_B T}\,H^{+1/2} = V\,\operatorname{diag}\!\big(f(\lambda)\big)\,V^{T},
\qquad f(\lambda)=\begin{cases}\lambda^{-1/2} & \lambda>\epsilon\\ 0 & \text{otherwise.}\end{cases}
$$

Three implementation points matter for the gradients:

- **Custom VJP (`symmetric_pinv_sqrt`).** Perfect {{LATTICE}} has degenerate eigenvalues, and the stock `eigh` reverse-mode rule divides by differences $\lambda_i-\lambda_j$, which gives `NaN`. We implement the Daleckii–Krein formula, which replaces the singular divided difference by $f'(\lambda_i)$ when $\lambda_i=\lambda_j$.
- **Zero modes.** The three translational modes are removed with a dtype-aware threshold $\epsilon$.
- **Exact MSRD.** For a pair $(0,j)$ with unit bond vector $\hat{\mathbf u}_{0j}$,
  $$
  \sigma^2_{0j} = \hat{\mathbf u}_{0j}^{T}\big(\Sigma_{00}+\Sigma_{jj}-2\Sigma_{0j}\big)\hat{\mathbf u}_{0j},
  $$
  where $\Sigma_{ab}$ is the $3\times3$ block of $\Sigma$. We check this against Monte Carlo sampling and against Euler homogeneity: since $\Sigma\propto H^{+}$ is homogeneous of degree $-1$ in $(k_1,k_2)$, $k_1\,\partial\sigma^2/\partial k_1 + k_2\,\partial\sigma^2/\partial k_2 = -\sigma^2$.

Configurations are drawn with **Common Random Numbers** (CRN): the same $\boldsymbol\xi$ bank is reused at every optimiser step, so the objective is a deterministic, smooth function of $({{PARAMS_FORWARD}}, S_0^2,\Delta E_0)$. Optimisation uses $S={{N_SAMPLES_OPT}}$ samples. Every reported fit is re-scored on an independent bank of $S_{\text{eval}}={{N_SAMPLES_EVAL}}$ samples, which tests whether the optimiser overfit its own noise.

### Verification

{{TESTS_SUMMARY_LONG}} (@tbl-tests).

| File | Tests |
|:--|--:|
| `test_data.py` | {{T_DATA}} |
| `test_fft.py` | {{T_FFT}} |
| `test_model.py` | {{T_MODEL}} |
| `test_ensemble.py` | {{T_ENSEMBLE}} |
| `test_inverse.py` | {{T_INVERSE}} |
| **Total** | **{{T_TOTAL}}** |

: Unit-test inventory. {#tbl-tests}

![Differentiable physics verification: (a) JAX `exafs_fft` versus Larch `xftf` from `{{RESULTS_FILE}}` (`max |err| = {{FFT_ERR_F64}}` in float64, `{{FFT_ERR_F32}}` in float32); (b) correlated harmonic {{LATTICE}} shell MSRDs (analytical vs. Monte Carlo, held-out MD ground truth, and flat uncorrelated Einstein reference $2\sigma_{\text{atom}}^2$).](figures/fig3_fft_and_msrd_physics.png){#fig-physics width="100%"}

## Forward-Model Training and Validation

<!-- Optional: if running inference-only on a pre-trained checkpoint, replace this
section with a short note on the checkpoint's provenance and keep the held-out
accuracy table if test data are available. -->

The GNN was trained for {{EPOCHS}} epochs on the {{N_SNAP_TRAIN}} training snapshots (`hidden_dim = {{HIDDEN_DIM}}`, `num_layers = {{NUM_LAYERS}}`, `batch_size = {{BATCH_SIZE}}`). The learning rate was ${{LR}}$ with cosine decay to ${{LR_MIN}}$. Each epoch took about {{SEC_PER_EPOCH}} s on the {{HARDWARE_SHORT}}. The best validation epoch was {{BEST_EPOCH}}, with `val_loss = {{BEST_VAL_LOSS}}`. The checkpoint is `{{CHECKPOINT_PATH}}`.

![Training and validation loss over {{EPOCHS}} epochs (left) and component MSEs with validation ensemble R-factor `[{{R_LO}}, {{R_HI}}]` Å relative to the 0.02 specification target (right); the best validation epoch is {{BEST_EPOCH}}.](figures/fig1_training_curves.png){#fig-training width="100%"}

### Held-out accuracy

Metrics on the {{N_SNAP_TEST}} test snapshots ({{N_FRAMES_TEST}} frames never seen in training) are in @tbl-forward. The ensemble R-factor compares the snapshot-averaged $\chi(R)$ with the averaged prediction, which is the quantity relevant to a measured bulk spectrum. The per-snapshot R-factor compares individual absorber environments and is much larger, because single-site spectra carry thermal-disorder detail that no averaged measurement resolves.

| Metric | R window | Value |
|:--|:--|--:|
| Ensemble R-factor | $[{{R_WIN_1}}]$ Å | **{{ENS_R_WIN_1}}** |
| Ensemble R-factor | $[{{R_WIN_2}}]$ Å | **{{ENS_R_WIN_2}}** |
| Ensemble R-factor | $[{{R_WIN_3}}]$ Å | **{{ENS_R_WIN_3}}** |
| Ensemble $k$-space R-factor | $[{{K_WIN}}]$ Å$^{-1}$ | **{{ENS_K_R}}** |
| Per-snapshot R-factor | $[{{R_WIN_1}}]$ Å | {{SNAP_R_WIN_1}} |
| Per-snapshot R-factor | $[{{R_LO}}, {{R_HI}}]$ Å | {{SNAP_R_FULL}} |

: Held-out test metrics. The specification target is an ensemble R-factor $<0.02$. {#tbl-forward}

![Forward-model validation on the {{N_SNAP_TEST}} held-out test snapshots: (a) ensemble-averaged $k^2\chi(k)$ and residual, (b) ensemble-averaged $|\tilde{\chi}(R)|$ and $\operatorname{Re}[\tilde{\chi}(R)]$, and (c–d) representative 25th- and 75th-percentile individual snapshots.](figures/fig2_forward_model_validation.png){#fig-forward width="100%"}

All ensemble R-factors are at least {{MARGIN_FACTOR}} below the 0.02 target. The per-snapshot errors are the more honest measure of single-site fidelity, and the GNN is not a substitute for FEFF on individual configurations. Both facts shape the inverse problem. The fit sees an ensemble average, so the ensemble R-factor is the relevant accuracy limit.

## Inverse Design

The fitted parameters are $\theta=({{PARAMS_FORWARD}})$, plus $(S_0^2,\Delta E_0)$ when the target is experimental. For each $\theta$ the pipeline does the following.

1. Build $H(k_1,k_2)$ on the {{SUPERCELL_N}} supercell and form $S$.
2. Draw $S$ CRN configurations and extract clusters around the absorber.
3. Predict $k^2\chi(k)$ with the GNN and average over configurations.
4. Apply $S_0^2$ and the $\Delta E_0$ shift, Fourier transform, and compute the R-space misfit over the chosen window.

The misfit is minimised with L-BFGS-B. The loss uses $S={{N_SAMPLES_OPT}}$ samples and reports $R_{\text{opt}}$; the same optimum is re-scored on $S_{\text{eval}}={{N_SAMPLES_EVAL}}$ independent samples and reported as $R_{\text{eval}}$.

### Stage 1: Einstein smoke test

Before the full network, a two-parameter Einstein-model test checks that the gradient chain works. The target is generated with $a={{STAGE1_A_TRUE}}$ Å and $\sigma={{STAGE1_SIG_TRUE}}$ Å. The optimiser starts from $a={{STAGE1_A_INIT}}$ Å, $\sigma={{STAGE1_SIG_INIT}}$ Å.

| | $a$ (Å) | $\sigma$ (Å) | $R_{\text{opt}}$ | $R_{\text{eval}}$ ($S={{N_SAMPLES_EVAL}}$) |
|:--|--:|--:|--:|--:|
| Truth | {{STAGE1_A_TRUE}} | {{STAGE1_SIG_TRUE}} | | |
| Initial | {{STAGE1_A_INIT}} | {{STAGE1_SIG_INIT}} | | |
| Recovered | {{STAGE1_A_REC}} | {{STAGE1_SIG_REC}} | {{STAGE1_ROPT}} | {{STAGE1_REVAL}} |

: Einstein smoke test. {#tbl-stage1}

The lattice parameter is recovered to {{STAGE1_A_ERR}} Å and $\sigma$ to {{STAGE1_SIG_ERR}} Å from a start that was off by {{STAGE1_A_OFF}} Å and nearly a factor of {{STAGE1_SIG_FACTOR}}, respectively.

<!-- Optional: remove Test Case A if there is no held-out MD reference. -->
### Test Case A: held-out MD recovery

Test Case A asks whether the full spring-network model recovers the structural parameters of MD configurations that the GNN has never seen. The target is the averaged spectrum of the {{N_FRAMES_TEST}} test frames (`[{{TEST_FRAMES}}]`) at absorbers {{ABSORBERS}}. The fit window is $R\in[{{CASE_A_WINDOW}}]$ Å, with $S_0^2={{S02_FIXED}}$ and $\Delta E_0={{DE0_FIXED}}$ held fixed. The initial guess is $a={{CASE_A_A_INIT}}$ Å (a ${{CASE_A_PERTURB}}$ Å perturbation), {{CASE_A_K_INIT}}.

![Test Case A (held-out MD recovery): (a) complex $R$-space fit comparing the perturbed initial guess ($R={{CASE_A_R_INIT}}$), converged harmonic ensemble ($S_{\text{eval}}={{N_SAMPLES_EVAL}}$, $R={{CASE_A_R_CONV}}$), and held-out MD target; (b) L-BFGS-B optimization trajectory; (c) recovered $a$, $\sigma^2_1$, and $\sigma^2_2$ normalized to held-out MD ground truth.](figures/fig4_case_a_md_recovery.png){#fig-casea width="100%"}

The recovered parameters and MSRDs are compared with MD in @tbl-casea. Two MD references are given. Absorbers {{ABSORBERS}} are the actual fit target. The all-{{N_ATOMS}}-atom value uses every atom in the same test frames and is a lower-variance estimate of the true crystal average.

| Quantity | Fit | MD, absorbers {{ABSORBERS}} | MD, all {{N_ATOMS}} atoms |
|:--|--:|--:|--:|
| $a$ (Å) | {{CASE_A_A_FIT}} | {{CASE_A_A_MD_SUB}} | {{CASE_A_A_MD_ALL}} |
| $\langle r_1\rangle$ (Å) | | {{CASE_A_R1_MD_SUB}} | {{CASE_A_R1_MD_ALL}} |
| $\langle r_2\rangle$ (Å) | | {{CASE_A_R2_MD_SUB}} | {{CASE_A_R2_MD_ALL}} |
| $\sigma^2_1$ (Å$^2$) | {{CASE_A_S1_FIT}} | {{CASE_A_S1_MD_SUB}} | {{CASE_A_S1_MD_ALL}} |
| $\sigma^2_2$ (Å$^2$) | {{CASE_A_S2_FIT}} | {{CASE_A_S2_MD_SUB}} | {{CASE_A_S2_MD_ALL}} |
| $k_1$ (eV/Å$^2$) | {{CASE_A_K1_FIT}} | | |
| $k_2$ (eV/Å$^2$) | {{CASE_A_K2_FIT}} | | |
| $\sigma^2_3$ (Å$^2$) | {{CASE_A_S3_FIT}} | | |
| $\sigma^2_4$ (Å$^2$) | {{CASE_A_S4_FIT}} | | |
| $R_{\text{opt}}$ / $R_{\text{eval}}$ | {{CASE_A_ROPT}} / {{CASE_A_REVAL}} | | |

: Test Case A: recovered parameters versus held-out MD. {#tbl-casea}

Errors against the absorbers {{ABSORBERS}} target:

- $\Delta a={{CASE_A_DELTA_A}}$ Å ({{CASE_A_DELTA_A_PCT}})
- $\sigma^2_1$: {{CASE_A_SIG1_ERR}}
- $\sigma^2_2$: {{CASE_A_SIG2_ERR_ABS}} against absorbers {{ABSORBERS}} and {{CASE_A_SIG2_ERR_ALL}} against all {{N_ATOMS}} atoms

The first-shell MSRD is recovered {{CASE_A_SIG1_COMMENT}}. The second-shell MSRD is {{CASE_A_SIG2_COMMENT}}, and the size of the error depends on which MD reference is used. {{CASE_A_REF_SPREAD_COMMENT}}

::: {.callout-note}
## Why $\Delta a={{CASE_A_DELTA_A}}$ Å?
<!-- Replace the bullets below with the mechanisms actually identified for this system,
or delete the callout if the lattice bias is negligible. Do not claim a cause
that was not tested. -->
Two effects act together.

1. **{{BIAS_CAUSE_1_TITLE}}.** {{BIAS_CAUSE_1_TEXT}}
2. **{{BIAS_CAUSE_2_TITLE}}.** {{BIAS_CAUSE_2_TEXT}}

The fit started {{CASE_A_PERTURB}} Å above the MD value and ends {{CASE_A_DELTA_A_ABS}} Å {{CASE_A_DIRECTION}} it. The residual is {{CASE_A_DELTA_A_PCT_ABS}} of the lattice parameter. It is systematic and should be read as a bias, not as noise. We have not isolated the two contributions with a controlled experiment.
:::

<!-- Optional: remove Test Case B if there is no experimental spectrum. -->
### Test Case B: experimental {{MATERIAL}} {{EDGE}}-edge

Test Case B fits `{{EXP_FILE}}` with five free parameters $({{PARAMS_FORWARD}}, S_0^2, \Delta E_0)$ using the same GNN and spring ensemble. We fit two $R$ windows and compare against two baseline fits from `{{ANALYSIS_JSON}}`: `fit_a` ({{FIT_A_DESCRIPTION}}) and `fit_b` ({{FIT_B_DESCRIPTION}}).

![Test Case B: experimental {{MATERIAL}} {{EDGE}}-edge fits in $k$ and $R$ space for the $[{{CASE_B_WINDOW_SHORT}}]$ Å and $[{{CASE_B_WINDOW_LONG}}]$ Å windows.](figures/fig5_case_b_experimental.png){#fig-caseb width="100%"}

| Parameter | This work, $[{{CASE_B_WINDOW_SHORT}}]$ Å | This work, $[{{CASE_B_WINDOW_LONG}}]$ Å |
|:--|--:|--:|
| $a$ (Å) | {{CASE_B_A_SHORT}} | {{CASE_B_A_LONG}} |
| $k_1$ (eV/Å$^2$) | {{CASE_B_K1_SHORT}} | {{CASE_B_K1_LONG}} |
| $k_2$ (eV/Å$^2$) | {{CASE_B_K2_SHORT}} | {{CASE_B_K2_LONG}} |
| $\sigma^2_1$ (Å$^2$) | {{CASE_B_S1_SHORT}} | {{CASE_B_S1_LONG}} |
| $\sigma^2_2$ (Å$^2$) | {{CASE_B_S2_SHORT}} | {{CASE_B_S2_LONG}} |
| $S_0^2$ | {{CASE_B_S02_SHORT}} | {{CASE_B_S02_LONG}} |
| $\Delta E_0$ (eV) | {{CASE_B_DE0_SHORT}} | {{CASE_B_DE0_LONG}} |
| $R_{\text{opt}}$ | {{CASE_B_ROPT_SHORT}} | {{CASE_B_ROPT_LONG}} |
| $R_{\text{eval}}$ ($S_{\text{eval}}={{N_SAMPLES_EVAL}}$) | {{CASE_B_REVAL_SHORT}} | {{CASE_B_REVAL_LONG}} |

: Test Case B: recovered parameters. {#tbl-caseb}

| Reference fit | Window (Å) | $S_0^2$ | $\Delta E_0$ (eV) | $\alpha$ | R |
|:--|:--|--:|--:|--:|--:|
| `fit_a` | $[{{CASE_B_WINDOW_SHORT}}]$ | {{REF_A_S02_SHORT}} | {{REF_A_DE0_SHORT}} | | {{REF_A_R_SHORT}} |
| `fit_b` | $[{{CASE_B_WINDOW_SHORT}}]$ | {{REF_B_S02_SHORT}} | {{REF_B_DE0_SHORT}} | {{REF_B_ALPHA_SHORT}} | {{REF_B_R_SHORT}} |
| `fit_a` | $[{{CASE_B_WINDOW_LONG}}]$ | {{REF_A_S02_LONG}} | {{REF_A_DE0_LONG}} | | {{REF_A_R_LONG}} |
| `fit_b` | $[{{CASE_B_WINDOW_LONG}}]$ | {{REF_B_S02_LONG}} | {{REF_B_DE0_LONG}} | {{REF_B_ALPHA_LONG}} | {{REF_B_R_LONG}} |

: Reference fits on the same data. {#tbl-ref}

On the default $[{{CASE_B_WINDOW_SHORT}}]$ Å window the fit reaches $R_{\text{eval}}={{CASE_B_DEFAULT_R_EVAL}}$, {{CASE_B_VS_REF_SHORT}} the reference fits. On the extended $[{{CASE_B_WINDOW_LONG}}]$ Å window, which {{CASE_B_LONG_DESCRIPTION}}, the fit gives $R_{\text{eval}}={{CASE_B_R_EVAL_LONG_TEXT}}$, against {{REF_A_R_LONG}} and {{REF_B_R_LONG}} for the references. The $R_{\text{opt}}$ to $R_{\text{eval}}$ gap is the sampling noise of $S={{N_SAMPLES_OPT}}$ and is why we report the independent-bank value.

The fitted $S_0^2$ values ({{CASE_B_S02_SHORT}} and {{CASE_B_S02_LONG}}) are {{CASE_B_S02_COMMENT}} the reference values ({{REF_S02_RANGE}}), and the fitted $a$ is {{CASE_B_A_SHORT}} Å and {{CASE_B_A_LONG}} Å. $S_0^2$ and $\sigma^2$ are correlated in EXAFS amplitude, and the GNN's disorder model differs from the reference path expansions, so these amplitudes should not be compared directly across methods.

<!-- Optional: keep this warning only if the extended-window k2 (or another parameter) is
degenerate or implausible. Otherwise delete the callout. -->
::: {.callout-warning}
## {{WARNING_TITLE}}
{{WARNING_TEXT}}
:::

### Summary of benchmark results

![Benchmark summary: (a) experimental $R$-space R-factors comparing `fit_a`, `fit_b`, and this work ($S_{\text{eval}}={{N_SAMPLES_EVAL}}$) on both windows; (b) recovered physical parameters ($a$, $\sigma^2_1$, $\sigma^2_2$) across Test Case A and Test Case B against MD and literature {{TEMPERATURE_K}} K {{MATERIAL}} references.](figures/fig6_benchmark_summary.png){#fig-summary width="100%"}

## Discussion and Limitations {#sec-discussion}

**What works.** Gradients propagate through the whole chain without `NaN`s: {{WHAT_WORKS_LIST}}. The first-shell MSRD is recovered to {{CASE_A_SIG1_ERR_ABS}} against held-out MD, and the experimental fit reaches $R_{\text{eval}}={{CASE_B_DEFAULT_R_EVAL}}$ on the short window.

**What does not yet work as well.**

- *Lattice parameter bias.* $\Delta a={{CASE_A_DELTA_A}}$ Å on held-out MD, and {{CASE_B_A_RANGE}} on experiment. {{LATTICE_BIAS_COMMENT}}
- *Second-shell disorder.* $\sigma^2_2$ is {{SIG2_BIAS_COMMENT}}. The Gaussian harmonic ensemble cannot represent the anharmonic, asymmetric pair distributions present in MD at {{TEMPERATURE_K}} K.
- *Single-temperature, single-volume training.* The GNN has not seen volume or temperature variation, so extrapolating to a different $a$ relies on the local-geometry sampling alone. {{MULTI_T_COMMENT}}
- *Few CRN samples.* $S={{N_SAMPLES_OPT}}$ leaves a visible $R_{\text{opt}}$–$R_{\text{eval}}$ gap; $S_{\text{eval}}={{N_SAMPLES_EVAL}}$ is therefore the number to trust.
- *Experimental limits.* {{EXP_LIMITS_COMMENT}}

## Reproducibility

| Item | Value |
|:--|:--|
| Hardware | {{HARDWARE_FULL}} |
| Software | {{SOFTWARE_VERSIONS}} |
| Tests | `pytest`: {{TESTS_SUMMARY_SHORT}} |
| Checkpoint | `{{CHECKPOINT_PATH}}` |
| Training | {{EPOCHS}} epochs, ~{{SEC_PER_EPOCH}} s/epoch, best epoch {{BEST_EPOCH}} |
| Inverse optimiser | L-BFGS-B, $S={{N_SAMPLES_OPT}}$, $S_{\text{eval}}={{N_SAMPLES_EVAL}}$ |

: Environment and artefacts. {#tbl-repro}

Module map: `exafs_inverse/data.py` (HDF5/extxyz/experimental loaders & PBC clusters), `exafs_inverse/fft.py` (differentiable FFT), `exafs_inverse/model.py` (smooth Equinox GNN), `exafs_inverse/ensemble.py` (spring network and analytical MSRDs), `exafs_inverse/train.py` (training pipeline), and `exafs_inverse/inverse.py` (inverse-design optimizers and benchmarks), with unit tests in `tests/`.

```bash
# 1. Run full unit-test suite
uv run pytest -v

# 2. Train the smooth Equinox GNN on {{MATERIAL}} MD snapshots
#    (datasets: see assets/datasets_template.yaml; omit --config to use built-in defaults)
uv run python -m exafs_inverse.train \
  --config {{DATASETS_YAML}} \
  --epochs {{EPOCHS}} --hidden-dim {{HIDDEN_DIM}} --num-layers {{NUM_LAYERS}} --batch-size {{BATCH_SIZE}} \
  --lr {{LR}} --lr-min {{LR_MIN}} --checkpoint {{CHECKPOINT_PATH}}

# 3. Run Stage 1 (Einstein), Test Case A (MD), and Test Case B (Exp {{MATERIAL}})
uv run python -m exafs_inverse.inverse \
  --checkpoint {{CHECKPOINT_PATH}} --case all --n-cells {{N_CELLS}} \
  --optimizer lbfgs --n-samples {{N_SAMPLES_OPT}} --n-eval-samples {{N_SAMPLES_EVAL}} \
  --output-json {{INVERSE_JSON}}

# 4. Regenerate figures and render this Quarto web page
uv run python {{FIGURE_SCRIPT}}
quarto render {{REPORT_PATH}}
```
