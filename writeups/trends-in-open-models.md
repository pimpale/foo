# Trends in open models

*1 December 2026*

A comparison of the architectures of five large open-weight models released in the last two months, based on their published configs, weight files and code:

| Model | Released | Lab |
|---|---|---|
| [Ergo](https://huggingface.co/Amazon-FMR/Ergo) | 1 Dec 2026 | Amazon FMR |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 25 Nov 2026 | Moonshot |
| [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 10 Nov 2026 | DeepSeek |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 7 Nov 2026 | Alibaba |
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | 14 Oct 2026 | Z.ai |

## Summary

All five are mixture-of-experts decoders aimed at context windows of around a million tokens, and none of them runs ordinary dense attention in every layer. They differ in how they avoid it:

- **Ergo** is the conservative one. It uses plain softmax attention, restricted to a 512-token window in three of every four layers. It has no sparse indexer, no recurrent layers, no n-gram memory and a single residual stream.
- **GLM-5.3** uses one kind of layer throughout: low-rank latent attention that reads only 2,048 selected tokens. Apart from that indexer it is a conventional design.
- **Kimi K3.1 Pro** replaces three of every four layers with a linear-recurrent layer and makes the fourth a sparse attention layer that reads only 2,048 selected tokens.
- **Qwen3.8-Flash-Next** has the same three-to-one layout as Kimi, selects tokens in blocks of four, and adds a hashed n-gram embedding table and a four-copy residual stream.
- **DeepSeek-V4.1-Flash** uses one kind of layer throughout: a 128-token window plus a top-512 selection from a compressed, shared key-value cache. It also has n-gram tables and a four-copy residual stream.

Four of the five have a learned indexer that chooses which past tokens attention may read; Ergo is the exception. Two (Qwen and DeepSeek) have n-gram lookup tables, and the same two widen the residual stream into four copies.

## Feature table

| Feature | Ergo | Kimi K3.1 Pro | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | GLM-5.3 |
|---|---|---|---|---|---|
| Total / active parameters | 1.1T / 55B | 2.8T / 104B | 180B / 6B | 763B / about 16B (my estimate) | 753B / about 40B (my estimate) |
| Layers × hidden size | 64 × 8192 | 93 × 7168 | 48 × 2560 | 40 × 5120 | 78 × 6144 |
| Context length | 1M | 1M | 262K native, "extensible" to 1M | 1M | 1M |
| Layer cadence | 3 local : 1 global | 3 recurrent : 1 sparse | 3 recurrent : 1 sparse | Uniform | Uniform |
| Cheap layers | Softmax attention, 512-token window | KDA (gated delta rule, per-channel decay) | Gated DeltaNet | — | — |
| Long-range layers | Dense softmax attention over everything | Sparse attention over top-2,048 tokens | Sparse attention over top-512 blocks of 4 tokens | 128-token window plus top-512 compressed positions, in every layer | Sparse attention over top-2,048 tokens, in every layer |
| Linear-recurrent attention | No | Yes (69 layers) | Yes (36 layers) | No | No |
| Learned attention indexer | No | Yes, per token | Yes, per block | Yes, two-level | Yes, per token |
| Index selection reused across layers | — | No | No | Yes (8 indexers for 38 layers) | Yes (21 indexers for 78 layers) |
| KV compression along the sequence | No | No | Index keys only (mean-pooled 4:1) | Yes (2:1 learned pooling in layers 2–19) | No |
| KV shared across layers | No | No | No | Yes (4 source layers serve 38) | No |
| N-gram ("engram") table | No | No | Yes: layer 2, bi- and trigrams, 51B parameters | Yes: layers 1 and 14, 2- to 4-grams, 197B parameters | No |
| Residual stream | Single; learned variance-preserving mix | Snapshot bank ("Attention Residual"): softmax mix over block snapshots | 4 copies ("Gated Residual") | 4 copies (Hyper-Connections with Sinkhorn) | Single; plain sum |
| Position encoding | RoPE in local layers; none in global layers | None in sparse layers; order comes from the recurrent layers | Partial RoPE (64 of 256 dims) in sparse layers | Partial RoPE (64 of 512 dims) | Partial RoPE (64 of 256 dims) |
| Attention output gate | No | Yes (all layers) | Yes (sigmoid gate) | No; learned per-head attention sink instead | No |
| Routed experts (active) | 256 (8) | 896 (16) | 512 (10) | 384 (6) | 256 (8) |
| Shared experts | 1 | 2 | 1 | 1 | 1 |
| Expert width vs hidden | 0.5× | 0.43×, inside a half-width latent | 0.25× | 0.45× | 0.33× |
| Dense leading layers | 1 | 1 | 0 | 0 | 3 |
| FFN activation | ReLU², ungated | "SiTU-GLU", gated | SiLU | SwiGLU with clamps | SwiGLU |
| 4-bit expert weights | Yes (MXFP4) | Yes (MXFP4, quantisation-aware training) | No (BF16; FP8 variant exists) | Yes (FP4, plus FP4/FP8 activations and caches) | No (FP8; BF16 variant exists) |
| Draft / multi-token head | None in the release | No | 1 layer | 3 layers ("DSpark", blocks of 5) | 1 layer |
| Modality | Text | Text, image | Text, image, video | Text, image | Text |

## Trends

### 1. Dense attention in every layer is gone

Three of the five use a four-layer rhythm of three cheap layers followed by one long-range layer. What fills the slots differs.

- **Ergo** keeps softmax attention everywhere and only changes the mask: a 512-token window in 48 layers, the full context in 16. All 64 layers have identical attention weights.
- **Kimi and Qwen** fill the cheap slots with a recurrent layer from the gated-delta-rule family, which carries a fixed-size state instead of a per-token cache. Their long-range slots are sparse, not dense.
- **DeepSeek and GLM** have no rhythm. In DeepSeek every layer sees its last 128 tokens, and layers 2–39 add 512 positions picked from a compressed cache. In GLM every layer attends to 2,048 selected tokens.

Ergo is the only model here that still computes attention over the entire context, in a quarter of its layers.

### 2. Learned indexers decide what attention reads

Kimi, Qwen, DeepSeek and GLM each run a small side attention that scores the past and keeps the top results. The main attention then sees only those.

- **GLM** scores individual tokens with 32 index heads of width 128 and keeps 2,048. An indexer runs in the first three layers and then in every fourth; the three layers after each one reuse its selection.
- **Kimi** uses the same indexer shape and budget as GLM, but each of its 24 sparse layers has its own.
- **Qwen** scores blocks of four tokens. Keys are mean-pooled per block, 512 blocks are kept, and all four tokens of a kept block are attended. Its model card calls this the "micro-block level" and contrasts it with per-token selection.
- **DeepSeek** selects in two levels. Layer 20 picks the best 2,048 blocks of 8 positions; later index layers rescore only inside those candidates and keep 512. Only 8 of 40 layers run an indexer, and the layers in between reuse the result.

So block- or chunk-level indexing appears in two models (Qwen and DeepSeek), reuse of one selection across several layers in two (DeepSeek and GLM), and indexing of some kind in four.

### 3. Memory per token is an explicit design target

DeepSeek's citation title is "Pushing the Limits of KV Cache Compression", and its design goes furthest:

- one key-value head, with a single 512-dim vector serving as both key and value;
- the long-range cache is written by only four layers (2, 8, 14, 20), and every other layer reads one of those;
- the first three of those caches pool two tokens into one;
- the cache is stored at 4 bits per value.

The table below is my arithmetic from the configs. It counts the values each model must keep per context token for long-range attention, including index keys. Sliding windows and recurrent states are fixed-size and excluded.

| Model | Values kept per token | Notes |
|---|---|---|
| GLM-5.3 | 47,616 | 78 layers × 576 latent, plus 21 index keys of 128 |
| Ergo | 32,768 | 16 global layers × 8 KV heads × 128 × (K and V) |
| Kimi K3.1 Pro | 16,896 | 24 layers × (576 latent + 128 index key) |
| Qwen3.8-Flash-Next | 13,824 | 12 layers × (2 KV heads × 256 × 2 + 128 index key) |
| DeepSeek-V4.1-Flash | 1,600 | 1,280 KV + 320 index key, stored as 4-bit values |

At 16 bits per value GLM needs about 95 KB per token and Ergo about 65 KB, or about 95 GB and 65 GB for a full 1M-token context. DeepSeek at 4 bits needs about 0.8 KB per token. Kimi and Qwen fall in between, and their recurrent layers add nothing per token. SGLang serves Kimi with an 8-bit cache, which would put it near 17 KB per token.

GLM and Ergo reach similar totals by opposite routes. GLM caches a compact latent in every layer; Ergo caches full keys and values but only in a quarter of its layers. GLM's sparsity cuts attention compute, not cache size, because any token might be selected later.

### 4. Parameters are moving into lookup tables

Qwen and DeepSeek both hash the last few token ids into large embedding tables and write the result into the residual stream through a gate. The gate compares the looked-up key with the current stream, and both use the same signed-square-root-then-sigmoid form.

- **Qwen**: one table at layer 2, bigrams and trigrams, 16 hash heads of about 20M rows each. It holds 51B of the model's 180B parameters. A dilated depthwise convolution follows the lookup.
- **DeepSeek**: tables at layers 1 and 14, 2- to 4-grams, 24 hash heads, about 384M rows of width 256 each. Together they hold about 197B of 763B parameters. Token ids are first collapsed so that case and whitespace variants hash alike.

Qwen's card gives the motivation: embedding rows cost almost no compute and are easier to offload from the accelerator than experts. Kimi, GLM and Ergo have no such table.

### 5. The residual stream is no longer a plain sum

Four of the five change the residual path. GLM keeps the plain pre-norm sum.

- **DeepSeek** keeps four copies of the stream. Each sublayer reads a weighted collapse of the copies and writes back to all of them, and the copies are remixed by a 4×4 matrix computed per token. That matrix is made doubly stochastic by 20 Sinkhorn iterations. This is the "manifold" constraint: it applies to the mixing matrix, not to the stream itself. The code calls the mechanism Hyper-Connections.
- **Qwen** also keeps four copies. Its read gate is element-wise and data-dependent through a rank-320 bottleneck; its write gate is one scalar per copy. The copies themselves pass through unchanged, with no Sinkhorn step.
- **Ergo** has one stream. Each sublayer output is mixed as `g·branch + sqrt(1−g²)·residual` with a learned per-dimension `g`, which keeps the stream's scale constant. It also normalises before and after every sublayer.
- **Kimi** uses what its serving code calls Attention Residual. The 93 layers are grouped into blocks of 12, and the running stream is snapshotted into a bank at the start of each block (at most 8 snapshots). The input to every sublayer is a per-token softmax mixture of the earlier snapshots and the current block's running sum. Each candidate is scored by a learned vector applied to its normalised value, so the weights depend on content. As I read the code, the running sum restarts at each block boundary, so earlier blocks are reachable only through the bank. The final output is aggregated the same way.

Seen together, Kimi, Qwen and DeepSeek all let a sublayer choose, per token, how to combine several stored versions of the stream. DeepSeek and Qwen keep four parallel copies; Kimi keeps up to eight snapshots taken along the depth.

### 6. Long-range layers carry less position information

- Ergo and Kimi use no position encoding at all in their long-range layers. Order is supplied by the cheap layers: RoPE in Ergo's windows, the recurrence in Kimi.
- Qwen, DeepSeek and GLM rotate only 64 dimensions of each head and leave the rest position-free.

### 7. Expert layers have converged

- All five use many narrow experts plus an always-on shared expert, with expert width at or below half the hidden size.
- Ergo, Kimi, DeepSeek and GLM pick experts with a selection-only balancing bias in place of an auxiliary loss. Qwen's config still carries an auxiliary loss coefficient.
- Ergo, Kimi and DeepSeek ship the routed experts at 4 bits and keep attention at higher precision. GLM ships at 8 bits and Qwen at 16.
- Kimi alone runs its experts in a shared half-width latent, with one down- and one up-projection per layer. Ergo's config has a matching option set to zero.
- Ergo alone gives each expert its own output normalisation.
- Kimi and DeepSeek both bound their gated activations. Kimi's SiTU-GLU passes the gate branch through `4·tanh(x/4)·sigmoid(x)` and soft-clips the other branch at ±25; DeepSeek hard-clamps both branches at 10. DeepSeek's code says the clamps keep low-bit activations in range, and both models are trained for 4-bit weights.

## Where each model sits

- **GLM-5.3** is the baseline the others depart from: uniform layers, latent attention, a per-token indexer, plain residuals. Its config is identical to GLM-5.2's apart from quantisation settings.
- **Ergo** shares the three-to-one cadence, the narrow 4-bit experts and the position-free long-range layers, but has no indexer, recurrent layers, cache compression, n-gram table or multi-copy residual. Its distinctive parts are small: the variance-preserving residual gate, per-expert output norms, ReLU² activations and sandwich norms.
- **Kimi** adds recurrent layers and gates to the GLM-style sparse layer, moves its experts into a latent, and replaces the residual sum with a mixture over depth snapshots. The indexer is new in K3.1; the serving code notes that K3 had none.
- **Qwen and DeepSeek** have the most new machinery, and much of it is the same: n-gram tables, four-copy residual streams and block-level indexing. DeepSeek adds cache compression and sharing; Qwen adds recurrent layers.

## Sources and caveats

- **Model names.** There is no "Qwen 3.8 Next" or "DeepSeek Flash 1014" on Hugging Face. I used Qwen3.8-Flash-Next, the only 3.8 model with the new architecture, and DeepSeek-V4.1-Flash-1017. The larger Qwen3.8-2.4T-A95B uses the older Qwen3.5 layout and has no indexer, n-gram table or multi-copy residual.
- **Ergo**: `config.json`, safetensors headers and the `ergo` model code in transformers main.
- **Qwen**: `config.json`, the model card and the `qwen4_exp` model code in transformers main.
- **DeepSeek**: `config.json` and the reference implementation shipped in the repo's `inference/` folder. I did not read the technical report.
- **GLM**: `config.json`, weight names and the `glm_moe_dsa` config code in transformers main. I read the attention code only far enough to confirm how indexers are shared.
- **Kimi**: `config.json`, the model card, safetensors shapes and SGLang's serving implementation (`kimi_k3.py` and `attn_residual.py` on main). Neither the model repo nor transformers contains model code for K3.1. The SGLang code is a heavily optimised serving path, not a reference model, and I read only the residual, activation, output-gate and latent-expert parts.
- Nothing here was run. The active-parameter estimates for DeepSeek and GLM and the per-token memory table are my own calculations from the configs.
