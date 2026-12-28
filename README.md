# Mechanical Biomarker Extraction from Pathological Red Blood Cells

Three-dimensional cell-resolved haemodynamic simulations (**HemoCell**, D3Q19 LBM + Immersed Boundary Method) of red blood cell (RBC) transport in a cylindrical microvessel ($R = 12.5\ \mu\text{m}$, $Re = 0.5$, $\Delta x = 0.5\ \mu\text{m}$, $\Delta t = 10^{-7}\ \text{s}$) across six literature-parameterised haematological conditions (**138,189** cell-state observations across **594** trajectories).

- **Full Technical Report (PDF):** [`report/rbc_biomechanics_report.pdf`](report/rbc_biomechanics_report.pdf) ([LaTeX source](report/rbc_biomechanics_report.tex))
- **Reproducible Analysis Pipeline:** [`src/analyze_rbc.py`](src/analyze_rbc.py)
- **Machine-Readable Statistics:** [`results/summary_tables.json`](results/summary_tables.json)

---

## Key Findings

### 1. Cross-Slot Stagnation-Point Creep & Two-Axis Diagnostic Landscape
Using the analytical cross-slot extensional flow toolkit (`cross_slot_toolkit/physics_engine.py`, $W = 290\ \mu\text{m}$, plasma $\mu = 1.2\ \text{mPa}\cdot\text{s}$, $\Omega = 35\ \text{s}^{-1}$), combining **stagnation-point equilibrium strain $\varepsilon_{\text{ss}}$** ($6.32\% \to 1.11\%$) and **rise time $t_{90}$** ($0.18 \to 0.96\ \text{ms}$) with **resting microcytic SA:V** separates all six haematological states into non-overlapping regions.

![Cross-Slot Extensional Flow and Two-Axis Diagnostic Landscape](results/figures/fig0_cross_slot_device.png)

### 2. 3D HemoCell Microvessel Rheology & Solver Stability Audit
Auditing the raw trajectories across time revealed two confounders missed by naive summary metrics:
- **Explicit-IBM viscous/stiff instability ($\eta_m > 0$):** Healthy, $\alpha$-Thalassaemia, and $\beta$-Thalassaemia ($\eta_m = 0$) ran stably to **100,000 steps (10.00 ms)** with $\le 0.06\%$ volume drift. Diabetes, Sickle Cell, and *P. falciparum* Malaria ($\eta_m \ge 10^{-4}$) underwent progressive membrane area inflation (**+56.8% to +80.7%**) and near-wall cell attrition under `stepMaterialEvery = 20`, terminating at **3.19–3.69 ms**.
- **Horizon bias in lateral migration:** Unmatched horizon comparisons inflate the apparent Cell-Free Layer (CFL) migration deficit from **2.1–2.4×** to ~5×. Controlling for horizon ($t \le 3.19\ \text{ms}$) and normalising by trajectory duration confirms a genuine **2.1–2.4× reduction in lateral migration rate** (Kruskal–Wallis $H = 51.0$, $p = 8.67 \times 10^{-10}$).

![Numerical Stability and Cell Attrition Audit](results/figures/fig1_stability_and_attrition.png)

### 2. Artifact-Free Microcytic Separation (100,000-Step Stable Trio)
Across the three fully converged 100k-step runs ($n = 425$ cells: Healthy, Thal-$\alpha$, Thal-$\beta$):
- **Surface-area-to-volume ratio (SA:V)** separates all three states cleanly ($1.679 \to 1.850 \to 1.893\ \mu\text{m}^{-1}$; Cliff's $\delta = -0.955$ to $-0.997$, $p_{\text{Holm}} < 10^{-41}$).
- **Equilibrium deformability index ($\text{DI} = \sigma_A / \bar{A}$)** decreases monotonically with spectrin stiffening ($0.0179 \to 0.0135 \to 0.0118$; $p_{\text{Holm}} \le 9.6 \times 10^{-3}$).
- **5-fold cross-validated Random Forest** achieves **99.8% accuracy (macro-F1 0.998)** with full features, dropping to **24.9%** when geometric features (volume, SA:V) are ablated — showing that gentle Poiseuille shear ($Re = 0.5$) separates thalassaemias primarily via geometry, whereas isolating elastic modulus independently requires higher-strain extensional flow.

![PCA and 5-Fold Cross-Validation](results/figures/fig4_pca_and_classification.png)

---

## Repository Structure

```text
.
├── master_rbc_dataset.csv          # 138,189 3D cell-state observations across 6 conditions
├── rbc_cell_features.csv           # Original per-cell trajectory summaries (594 cells)
├── cross_slot_toolkit/             # Analytical cross-slot stagnation-point creep & diagnostic GUI (Mamaghani & Dahl 2024)
│   ├── physics_engine.py           # Extensional flow field, Kelvin-Voigt / SLS membrane solver & parameter sweep
│   ├── main_gui.py                 # 6-tab interactive PySide6/PyQt5 research GUI
│   └── README.txt                  # Usage & calibration notes (agarose vs. RBC plasma)
├── src/
│   └── analyze_rbc.py              # Full stability audit, non-parametric stats, PCA/CV & figure generator
├── results/
│   ├── summary_tables.json         # Exact Kruskal-Wallis, Holm-adjusted Mann-Whitney U, Cliff's delta & CV scores
│   └── figures/                    # Vector PDF and 300-DPI PNG figures
└── report/
    ├── rbc_biomechanics_report.tex # LaTeX technical report
    └── rbc_biomechanics_report.pdf # Compiled PDF report
```

## Reproduce

```bash
pip install -r requirements.txt
python src/analyze_rbc.py
```

## Authors

- **Vasig A G** (`MD25B047`)
- **Swapnil Swain** (`MD25B029`)
- **Selvin Palejkar** (`MD25B037`)

*Biofluid Mechanics coursework project, Dept. of Medical Sciences and Technology, IIT Madras (Instructor: Prof. Srikanth Vedantam).*
