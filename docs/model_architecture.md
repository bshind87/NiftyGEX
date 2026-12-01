# Neural model architecture (src/niftygex_eval/nn/models.py)

Author: Asad Mulani. Built to the interface in `docs/handoff_asad.md`; merged in PR #1.

## Inputs and output

| Tensor | Shape | Meaning |
|---|---|---|
| tokens | [B, L, N, F] | B days, L snapshots (5 min apart, index -1 = 15:15), N contract slots, F = 15 fields |
| mask | [B, L, N] bool | True = real contract, False = padding |
| state | [B, S] | volatility-state features of the day (S = 14) |
| output | [B] | one forecast per day |

## Building blocks

1. **TokenEmbedding**: per-contract MLP, 15 -> 64 -> 64 (GELU). Applied to every contract independently.
2. **Self-attention** (ChainEncoder): 2 pre-norm Transformer encoder layers, 4 heads, feed-forward 128, dropout 0.1. No positional encoding: a contract's place in the chain comes from its log-moneyness field, so the output does not depend on contract order.
3. **Pooling** to one 64-number chain summary per snapshot:
   - DeepSets: masked mean over real contracts.
   - Attention models: one learned query per head, masked softmax over contracts, heads concatenated.
   - Both append log(1 + number of real contracts) and project 65 -> 64. Means and softmax pools are averages, so without this count channel a total such as GEX could not be represented.
4. **GRU** (attention_gru only): hidden size 64 over the L chain summaries in time order; the last hidden state is used.
5. **Head**: summary + state -> 32 -> 1.

## The three models

| Model | Reads | Contracts interact? | History? |
|---|---|---|---|
| deepsets | last snapshot | no | no |
| attention | last snapshot | yes | no |
| attention_gru | all L snapshots | yes | yes |

## Edge cases handled

- **Padding mask direction**: PyTorch's `src_key_padding_mask` uses True = ignore, the opposite of our mask, so the encoder receives `~mask`.
- **Empty snapshots** (data gaps): a softmax over zero contracts gives NaN. For empty rows only, slot 0 is un-masked inside the encoder; pooling still uses the real mask, and padded pooling weights are set to exactly 0. Masked means divide by count.clamp(min=1).
- **Garbage in padding**: padded values are removed with torch.where / masked_fill, never by multiplication.

## Tests and size

- All 25 acceptance tests in `tests/test_nn_models.py` pass: shape, shuffle invariance, padding invariance, empty snapshot, count channel, history use, size, attention weights, overfitting a tiny batch, unknown names.
- attention_gru: 112,257 parameters.
- In the final model ("attention + GRU on HAR"), the head also takes HAR's forecast as an input and the output is added to HAR's forecast (112,289 parameters); see the final report, section 5.3.
