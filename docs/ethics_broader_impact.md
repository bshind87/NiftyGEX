# Ethical considerations and broader impact

## Who could be affected
- **Retail traders.** SEBI's studies of equity derivatives find that most individual traders lose money, mostly in options. A volatility forecast could be misread as a trading signal. Our model forecasts risk; it is not trading advice, and its gains are statistical (better ranking on average over 26 test periods), not a guarantee on any single day.
- **Market integrity.** Expiry-day behaviour of index options has been the subject of regulatory action in India (for example SEBI's July 2025 interim order on alleged expiry-day index manipulation). Research on dealer positioning should not be used to design strategies that move prices around expiry.

## Data
- The market data come from a private broker data archive and are not redistributed; only a small raw sample (May to July 2022) is kept for checks. Written permission for sharing code and data is being confirmed.
- The data contain no personal information: market prices, volumes and aggregate open interest only. Participant positions are published by NSE as daily totals for four trader groups, not individuals.

## Possible misuse and limits
- Dealer positions are not observed, so every GEX sign is an estimate; conclusions about "what dealers will do" should be stated with that caveat.
- Results come from one market (NIFTY) and about seven years; they should be confirmed on new data before anyone relies on them.

## Environmental cost
- The models are small (about 112k parameters). The main neural run takes about two hours on a laptop (Apple MPS); the final model's recorded run used a few V100 GPU jobs on the Northeastern cluster, with three seeds. Classical baselines run on CPU in minutes.
- We kept models small on purpose: fewer than 2,000 labelled days do not justify larger networks.

## Transparency
- Every run records its code version, configuration hash and whether the working tree was clean.
- Tests were pre-registered before the neural runs; the final model was chosen after a follow-up experiment, and its comparisons with the baselines are labelled exploratory.
