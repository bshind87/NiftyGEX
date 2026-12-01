# Reflection: Asad Mulani

- **Building to an interface.** Writing models.py against a fixed interface and 25 acceptance tests, without the real data, taught me how to build a component another person can plug in and trust.
- **The edge cases are the real work.** The architecture took a few lines; most of the effort went into empty snapshots, padding and contract order, which each could have broken training silently.
- **A strong baseline is hard to beat.** On its own, our attention + GRU network only matched HAR and LightGBM. It won only after it learned HAR's mistakes instead of the whole forecast.
- **Honest testing matters.** Walk-forward periods, pre-registration and paired tests showed which ideas really helped and which (more history, short horizons) did not.
- **A new domain.** I started with no finance background; explaining options, gamma and GEX simply was a skill in itself.
