# Related work

## Expiry pinning and dealer hedging
- **Ni, Pearson and Poteshman (2005), Journal of Financial Economics.** US stock prices cluster at option strikes on expiration dates; hedge rebalancing by option market makers contributes.
- **Avellaneda and Lipkin (2003), Quantitative Finance.** A market-induced mechanism for stock pinning through delta hedging.
- **Golez and Jackwerth (2012), Journal of Financial Economics.** S&P 500 futures are pulled toward the at-the-money strike when their options expire.
- **Barbon and Buraschi (2020), "Gamma Fragility".** Dealer gamma imbalance links to intraday momentum (negative gamma) or reversal (positive gamma).
- **Baltussen, Da, Lammers and Martens (2021), Journal of Financial Economics.** Hedging short gamma creates intraday momentum across more than 60 futures markets.

## Practitioner GEX
- **SqueezeMetrics GEX white paper (2016, revised 2017).** The public gamma-exposure method; assumes dealers are long calls and short puts. Different providers use different sign conventions, which motivates our three conventions.
- **Jangir, "A Participation Calibrated Gamma Exposure Methodology for Index Options" (SSRN preprint).** Questions the fixed call/put sign assumption for Indian markets.

## India
- **Gupta, Metia and Trivedi (2004).** Early study of option-expiration effects on NSE volume and prices (stock options).
- **Padhi and Shaikh (2014), Journal of Business Economics and Management.** NIFTY implied volatility contains information about future realized volatility.

## Volatility forecasting and evaluation
- **Corsi (2009).** HAR model: realized volatility regressed on its daily, weekly and monthly averages; a hard benchmark to beat.
- **Patton (2011).** QLIKE ranks volatility forecasts consistently when the target is measured with noise.
- **Diebold and Mariano (1995).** Test for comparing forecast losses.

## Deep learning on sets, sequences and option data
- **Zaheer et al. (2017), Deep Sets.** Models for unordered inputs; our DeepSets step.
- **Vaswani et al. (2017), Attention Is All You Need.** Self-attention.
- **Cho et al. (2014).** Gated recurrent units.
- **Kelly, Kuznetsov, Malamud and Xu, "Deep Learning from Implied Volatility Surfaces" (SSRN).** Deep models on the full option surface find signal that hand-built option features miss: the closest deep-learning precedent to our question.
- **Ke et al. (2017), LightGBM.** Strong baseline on tabular features.

## Our gap
Earlier work measures pinning and gamma effects with summary statistics, compresses the chain into one number, or applies deep learning to option prices. We found no work that learns from the full option chain, including open interest, with attention and compares it against GEX on NIFTY.
