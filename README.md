# Light After Harvest: Postharvest Fruit Optogenetics Roadmap

Companion code, bibliometric dataset, and 300-DPI figures for:
**"Light After Harvest: Engineering Optogenetic Gene Circuits for Programmable Fruit Quality"**

## Repository Structure
- `src/03_opto_fruit_calculator.py`: Zero-dependency Python 3 feasibility calculator implementing:
  1. PULSE ambient-light relative leakage (`33.1%` vs. `0.40%`, ~83-fold reduction)
  2. Diffused-boundary optical penetration `I(x, z)` and Hill activation `A(x, z)`
  3. Four-clock expression (`dM/dt`, `dP/dt`) and positive-feedback persistence ODEs
  4. Genotype-by-light causal contrast `Delta`
  5. **OPTO-FRUIT-12** Go/No-Go reporting checklist scorer
- `src/generate_framework_figures.py`: Reproduces Figures 1-4 (300 DPI) from the 107-article corpus.
- `data/manuscript_refs.md`: The 107 verified DOI/PMID-indexed references used for bibliometric mapping.
- `figures/`: Standalone 300-DPI PNG figures (`Figure_1` through `Figure_4`).
- `supplementary/`: `02_Supplementary_Package_Gene_Reports.docx` containing S1-S4 and the 1-page fillable **OPTO-FRUIT-12** rubric.

## Quick Start
Requires Python 3.9+ (standard library only for the calculator; `numpy` and `matplotlib` for figure generation).

```bash
python3 src/03_opto_fruit_calculator.py
python3 src/03_opto_fruit_calculator.py --json
```

## License
Code is released under the MIT License; figures, data, and supplementary tables are released under CC BY 4.0.
