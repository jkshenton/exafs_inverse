# Report guide

Read this when generating the figures, filling the template, or debugging the Quarto render. The look to match is `assets/report_template.md`.

## Quarto setup

The template's YAML header already carries these settings, so leave it unchanged:

```yaml
format:
  html:
    theme: cosmo
    css: custom.css            # a plain stylesheet path
    toc: true
    toc-depth: 3
    toc-location: left
    number-sections: true
    embed-resources: true      # one standalone HTML file
    smooth-scroll: true
    fig-cap-location: bottom
    code-fold: true
    code-tools: false
    title-block-banner: "#1b365d"
    title-block-banner-color: "#ffffff"
    html-math-method: mathjax
```

- Write `theme: cosmo` and `css: custom.css` as two separate keys. `theme: [cosmo, custom.css]` makes Quarto treat the CSS file as SCSS and the render fails or the styling is lost.
- `custom.css` must be in the same directory as the `.md`. `embed-resources` inlines it.
- Figures use relative paths such as `figures/fig1_training_curves.png` with `{#fig-… width="100%"}`, so keep `figures/` beside the report.
- Math is MathJax, so write `$…$` and `$$…$$`.

## Figure inventory

File names must match the references in `assets/report_template.md`. The template uses `fig5_case_b_experimental.png`.

| File | Content | Needs |
|---|---|---|
| `fig0_workflow_diagram.png` | Train-once / infer-many workflow schematic | nothing (always available) |
| `fig1_training_curves.png` | Train/val loss, k-MSE, R-factor vs epoch | checkpoint JSON with `metadata.history` (a trained run) |
| `fig2_forward_model_validation.png` | GNN vs FEFF8 on held-out spectra (k and R space) | checkpoint plus the dataset YAML so the test split can be rebuilt |
| `fig3_fft_and_msrd_physics.png` | JAX FFT vs Larch, and analytical/MC/MD MSRD shells | `results.h5` aggregates for the FFT panel, inverse JSON for the MSRD panel |
| `fig4_case_a_md_recovery.png` | Recovery of (a, k1, k2) from held-out MD ensemble | inverse JSON containing `case_a` |
| `fig5_case_b_experimental.png` | Fits of an experimental spectrum, both R windows | inverse JSON containing `case_b` |
| `fig6_benchmark_summary.png` | Summary of A and B errors and R-factors | inverse JSON containing both `case_a` and `case_b` |

How the figures map to run modes:
- **Inference-only** (pre-trained checkpoint, no dataset): generate fig0 plus whichever of fig3 (MSRD panel), fig4, fig5, fig6 the inverse JSON supports. Skip fig1 and fig2, and delete their sections from the Markdown.
- **Full** (train, evaluate, invert): generate fig0–fig6.
- Case A and Case B are optional. Drop fig4/fig6 if there is no `case_a`, and fig5/fig6 if there is no experimental spectrum. Delete the matching text sections.

The flag names for each of these modes, and for the dataset YAML, experimental spectrum and output directory, come from `uv run python skills/exafs-inverse/scripts/render_report_plots.py --help`. The script is the source of truth. If it reports a missing input for a figure, supply the input or drop the figure. Do not edit the PNG or substitute a figure from another run.

## Matplotlib style constants

Keep these constants when adding or adjusting plots:

| Constant | Value | Use |
|---|---|---|
| `NAVY` | `#1b365d` | primary curves, target/reference, banner colour |
| `ORANGE` | `#d95f02` | fits, model predictions |
| `TEAL` | `#1b9e77` | second window, ground truth |
| `PURPLE` | `#7570b3` | third series, references |
| `GRAY` | `#666666` | neutral guides |
| `DPI` | 240 | `savefig` resolution |

Other style choices: DejaVu Sans with `mathtext.fontset = dejavusans`; `axes.spines.top/right = False`; dashed grid at alpha 0.25 below the data; `legend.frameon = False`; white `savefig.facecolor`; `layout="constrained"` on every figure. Axis labels use `$k$ (Å$^{-1}$)`, `$R$ (Å)`, `$k^2\chi(k)$ (Å$^{-2}$)` and `$|\tilde{\chi}(R)|$ (Å$^{-3}$)`.

## Verification checklist

Work through this list before you call the report done.

1. **Open every PNG** (use the `read` tool on each) and look for overlapping tick or axis labels, legends covering data, clipped titles or axes, empty panels, and unreadable text. Fix by regenerating, never by cropping.
2. **No leftover placeholders.** `grep -c '{{' <report>.md` prints 0, and the HTML comment block with template guidance is removed.
3. **Numbers match the JSON.** Spot-check at least: `best_epoch`, `test_metrics.ensemble_rfactor_1_6`, `snapshot_rfactor_1_6`, and for each fit `a`, `k1`, `k2`, `s02`, `de0`, `msrds`, `rfactor_opt` and `rfactor_eval`. Quote the held-out `rfactor_eval`, not `rfactor_opt`, as the fit quality.
4. **Prose matches the run.** Check the element, temperature, lattice parameter, dataset size (frames × sites), hardware line, and epochs. Check that the FEFF version named in the text (FEFF8) is the one the user's pipeline used. If you cannot confirm it, ask.
5. **Section pruning.** Sections for steps that were not run (training, Case A, Case B) are deleted along with their figure references, and the cross-references (`@fig-…`) still resolve.
6. **Render.** `quarto render <report>.md` exits 0 with no warnings (such as unresolved cross-references or missing images).
7. **Standalone check.** The count of embedded images in the HTML equals the count of images in the Markdown:
   ```bash
   grep -c '^!\[' <report>.md
   grep -o 'src="data:image/png;base64' <report>.html | wc -l
   ```
   The two numbers must match (a count can differ only if one image is referenced twice). The HTML must have no `src="figures/` links and no external CSS link.
8. Open the HTML (for example `open <report>.html`) or inspect it for the banner colour, left TOC, numbered sections and rendered math.
