# AI Usage Disclosure

## Tools used

- [ ] Claude Code / Claude
- [ ] GitHub Copilot
- [x] ChatGPT / Gemini
- [ ] Cursor / Windsurf / other AI editor
- [ ] Other: _______________
- [ ] None

## Summary

ChatGPT helped me set up the Git repository, prepare the MERL data and reader, generate the
five CSC 411 material tables, implement stratified train/test splits, and implement and test the
NumPy regression network. I reviewed the generated commands and code, ran the provided tests,
checked table row counts and split coverage, and ran a small training sanity check. I remain
responsible for understanding and verifying the forward pass, backpropagation, data splits, and
project results.

## Log

### Entry 1

- **Date:** 2026-12-02
- **Tool:** ChatGPT
- **Related commit(s):** `b59260f`
- **What I asked for:** Help setting up the correct starter repository, MERL data, and reader output.
- **What it produced:** Git setup guidance, MERL file setup guidance, and a reader change to print the four angles plus RGB values.
- **What I changed, rejected, or had to fix:** I confirmed the nested starter folder was the actual repository and corrected the initial parent-folder setup.
- **How I checked it:** The reader output contained 1,048,576 lines and seven columns.

### Entry 2

- **Date:** 2026-12-10
- **Tool:** ChatGPT
- **Related commit(s):** `035f2ca`
- **What I asked for:** Generate and analyze five CSC 411 MERL material tables.
- **What it produced:** Tables for `white-marble`, `chrome`, `red-plastic`, `green-acrylic`, and `gold-metallic-paint`, plus a white-marble histogram.
- **What I changed, rejected, or had to fix:** I selected white marble as the primary material and kept one matte and several shiny materials. The first histogram attempt had a cache-permission problem and was rerun with a writable cache.
- **How I checked it:** Each table had 1,048,576 rows; channel ranges and above-one fractions were computed; the histogram was saved as `results/white-marble-histogram.png`.

### Entry 3

- **Date:** 2026-12-10
- **Tool:** ChatGPT
- **Related commit(s):** `bfc39a3`
- **What I asked for:** Implement the CSC 411 stratified splits and NumPy-only network.
- **What it produced:** `src/splits.py` and a completed `Network` class in `src/network.py`, including seeded initialization, forward propagation, backpropagation, mini-batch SGD, shuffling, early-stopping support, and save/load.
- **What I changed, rejected, or had to fix:** I reviewed the implementation and verified that it uses one hidden layer and one linear output for CSC 411.
- **How I checked it:** Fifteen applicable provided tests passed; a training sanity check reduced loss from 1.116429 to 0.016486; each material split had 524,288 training rows and 524,288 test rows with all 256 polar-angle pairs in both sets.

### Entry 4

- **Date:** 2026-12-10
- **Tool:** ChatGPT
- **Related commit(s):** pending commit for final training artifacts
- **What I asked for:** Train the five CSC 411 material networks, create the final weights and diagram, and run the complete checks.
- **What it produced:** Reproducible training code, five saved networks, five error CSV files, `results/materials.csv`, `results/weights.txt`, per-material renderer models, and `results/network.svg`.
- **What I changed, rejected, or had to fix:** I used the selected five materials, white marble as primary, a 4-32-1 tanh network, scaled-angle inputs, `log1p` targets, learning rate 0.01, batch size 8,192, and patience 10 with a 150-epoch maximum.
- **How I checked it:** All five runs completed; the final network diagram was generated; all 18 provided tests passed.

### Entry 5

- **Date:** 2026-12-10
- **Tool:** ChatGPT
- **Related commit(s):** pending commit for evaluation and hyperparameter results
- **What I asked for:** Complete Step 4.4 evaluation and the CSC 411 hyperparameter comparison.
- **What it produced:** Best-weight restoration with patience-10 early stopping, training plots, three error metrics, per-angle-pair error CSVs, renderer output, and a nine-configuration primary-material search.
- **What I changed, rejected, or had to fix:** I kept the final production configuration at learning rate 0.01 and hidden width 32, while recording the search result that 0.03 and width 64 was best in the 40-epoch comparison.
- **How I checked it:** The renderer produced `results/render.png` and `results/render.csv`; all 18 provided tests passed; the search table contains all nine configurations.

### Entry 6

- **Date:** 2026-12-10
- **Tool:** ChatGPT
- **Related commit(s):** pending commit for Track F
- **What I asked for:** Complete one approved extension track.
- **What it produced:** Track F material-comparison code and a ranked results CSV using the existing test and renderer measurements.
- **What I changed, rejected, or had to fix:** I selected Track F because the project already trains and renders five materials, so the comparison uses measured project outputs rather than synthetic data.
- **How I checked it:** The script reads `results/materials.csv` and `results/render.csv`, ranks the materials, and writes `tracks/material_comparison.csv`.

## Where the assistant was wrong

- The first shell loop treated all five material names as one filename because of shell word-splitting behavior. It was corrected using a shell array.
- Initially, all 100 MERL materials had been copied into the project instead of only the selected five. The 95 unselected files were moved to `~/Datasets/MERL/project-unused`.
- The first histogram attempt failed to save because Matplotlib could not use its default cache directory. It was rerun with a writable temporary cache.

