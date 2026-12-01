# Final presentation checklist (Prof. Yoon, Week 13)

Deck: `docs/submission/NiftyGEX_Final_Presentation_3models.html` (backup PDF alongside).

| Required item | Where | Status |
|---|---|---|
| Title, team members | Slide 1 | done (check the date) |
| Motivation / introduction | Slides 2-3 | done |
| Problem statement / hypotheses | Slide 2 | add hypotheses (below) |
| Related work and dataset | Slide 4 (data) | add related-work slide (`docs/related_work.md`) |
| Method / implementation | Slides 7-14 | done |
| Results and evaluation | Slides 16-21 | done |
| What worked and what did not | Slides 15, 22, backup 26 | done |
| Expected by 12/17 | - | add (below) |
| Reproducibility | Backup slide 27 | add main slide (below) |
| Ethics / broader impact | - | add (`docs/ethics_broader_impact.md`) |
| Limitations and future work | Slide 22 | add future work (below) |
| Team member contribution | - | add (below) |
| Reflection | Slide 23 (findings) | add personal reflection |

## Draft: hypotheses
- H1: a model that reads every contract forecasts next-day volatility better than HAR + GEX and tuned LightGBM.
- H2: contract interactions (self-attention) and history (GRU) explain any gain.
- H3: the gain survives the November 2024 weekly-expiry rule change.

## Draft: reproducibility
- Code: GitHub repository; every run records commit, config hash and clean-tree flag.
- Environment: `env/environment.yml` (Python 3.11, PyTorch 2.10 from conda-forge).
- Hyperparameters: d_model 64, 4 heads, 2 layers, GRU 64, head 32; AdamW lr 0.001, weight decay 0.01, batch 64, up to 60 epochs, patience 8; seeds 11, 12, 13 averaged.
- Compute: data pipeline about 3 minutes; main neural run about 2 hours on a laptop; final model on V100 GPUs (Northeastern cluster).
- Data: private; a small raw sample is kept; a rerun from a clean commit reproduced every data file and prediction.

## Draft: future work
- Pre-register the final design and test it on new data and another index option market.
- Add implied volatility to the HAR base (a later check suggested it helps).
- Study which chain features drive the correction.

## Draft: expected by 12/17
- Final report (6-8 pages, IEEE/NeurIPS format) with the three-model results.
- Code with run instructions; reproducibility pass from a clean commit.

## Draft: team contribution
- Bhalchandra Shinde: data pipeline (cleaning, pricing, GEX, features, tokens, targets), walk-forward harness, classical models, neural trainer and runner, follow-up experiments, report and slide generation.
- Asad Mulani: neural models (`nn/models.py`: DeepSets, self-attention, attention + GRU), related-work research, proposal presentation (research questions, data, models, evaluation), documentation.

## Reflection
To be written by each member.
