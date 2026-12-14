# Chronos: Learning the Language of Time Series — LLM Course Project

Group project analyzing **Chronos: Learning the Language of Time Series** (Ansari et al., TMLR 2024).

**Authors:** Wandrille Boivin, Clément Gouy, Romain Lucas, Quentin Nguyen

## Structure
- `LLM_paper.pdf` — Original paper (Ansari et al., 2024)
- `chronos_experiment.py` — Python experimental study:
  - **Part A**: Tokenization limits (*Mean Scaling* vs. *Standard Scaling* on shifted sine waves & sparse spikes)
  - **Part B**: *KernelSynth* + *TSMixup* + Mini-Chronos causal Transformer comparing standard *Cross-Entropy* vs. *HL-Gauss* ordinal smoothing (evaluated with MASE and WQL)
- `plot_paper_benchmark.py` — Script reproducing Benchmark II (Zero-Shot, 27 datasets) from Figure 5 of the paper
- `experiment_outputs/` — Generated figures (`.png`/`.pdf`) and `results_summary.json`
- `presentation_chronos.tex` / `presentation_chronos.pdf` — Beamer slides (10 content slides + 4 section dividers, 4 equal parts)

## Usage
```bash
python chronos_experiment.py
python plot_paper_benchmark.py
pdflatex -output-directory=latex_build presentation_chronos.tex
```
