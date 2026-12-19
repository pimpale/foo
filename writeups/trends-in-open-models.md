# Trends in open models

*1 December 2026, updated 10 December*

A comparison of the architectures of six large models released in the last two months, based on their published configs, weight files, code and papers. Four have weights on Hugging Face. GLM-5.4 is hosted only so far, with weights promised; its column combines Z.ai's launch post with the config of its open-weight predecessor, GLM-5.3. MiniMax-M4 is described as open-weight in its technical report, but I found no weights on Hugging Face, so its column comes from the report alone.

| Model | Released | Lab |
|---|---|---|
| [Ergo](https://huggingface.co/Amazon-FMR/Ergo) | 1 Dec 2026 | Amazon FMR |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 25 Nov 2026 | Moonshot |
| [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 10 Nov 2026 | DeepSeek |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 7 Nov 2026 | Alibaba |
| [MiniMax-M4](https://arxiv.org/abs/2612.11484v1) | 7 Dec 2026 (paper; no weights found) | MiniMax |
| [GLM-5.4](https://z.ai/blog/glm-5.4?lang=en) | 23 Nov 2026 (weights not yet released) | Z.ai |

## Summary

All six are mixture-of-experts decoders aimed at context windows of around a million tokens, and none of them runs ordinary dense attention in every layer. They differ in how they avoid it:

- **Ergo** is the conservative one. It uses plain softmax attention, restricted to a 512-token window in three of every four layers. It has no sparse indexer, no recurrent layers, no n-gram memory and a single residual stream.
- **GLM-5.4** uses one kind of layer throughout: low-rank latent attention that reads only 2,048 selected tokens. Its new feature is looping: layers 27–54 run twice per forward pass with the same weights.
- **Kimi K3.1 Pro** replaces three of every four layers with a linear-recurrent layer and makes the fourth a sparse attention layer that reads only 2,048 selected tokens.
- **Qwen3.8-Flash-Next** has the same three-to-one layout as Kimi, selects tokens in blocks of four, and adds a hashed n-gram embedding table and a four-copy residual stream.
- **DeepSeek-V4.1-Flash** uses one kind of layer throughout: a 128-token window plus a top-512 selection from a compressed, shared key-value cache. It also has n-gram tables and a four-copy residual stream.
- **MiniMax-M4** uses one kind of layer throughout: sparse attention over 128 selected blocks of 16 tokens, with a single shared key-value vector per token. It has no recurrent layers, n-gram tables, multi-copy residual or looping, and puts its effort into making that one layer cheap on hardware.

Five of the six have a learned indexer that chooses which past tokens attention may read; Ergo is the exception. Two (Qwen and DeepSeek) have n-gram lookup tables, and the same two widen the residual stream into four copies. Only GLM-5.4 loops layers.

## Feature table

| Feature | Ergo | Kimi K3.1 Pro | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | GLM-5.4 | MiniMax-M4 |
|---|---|---|---|---|---|---|
| Total / active parameters | 1.1T / 55B | 2.8T / 104B | 180B / 6B | 763B (552B backbone + 196B n-gram tables) / 8B in prefill, 16B in decode | About 750B / about 40B (GLM-5.3 figures; my estimate) | 2.74T / 66B |
| Layers × hidden size | 64 × 8192 | 93 × 7168 | 48 × 2560 | 40 × 5120 | 78 × 6144 (GLM-5.3 base) | 68 × 7168 |
| Context length | 1M | 1M | 262K native, "extensible" to 1M | 1M | 1M | 1M |
| Layer cadence | 3 local : 1 global | 3 recurrent : 1 sparse | 3 recurrent : 1 sparse | One layer type, split into a 20-layer causal encoder and a 20-layer decoder | One layer type, in three stages: 26 prelude, 28 looped, 24 coda | Uniform |
| Looped (weight-shared) layers | No | No | No | No | Yes: layers 27–54 run twice, each pass ending in a per-token damping gate | No |
| Cheap layers | Softmax attention, 512-token window | KDA (gated delta rule, per-channel decay) | Gated DeltaNet | — | — | — |
| Long-range layers | Dense softmax attention over everything | Sparse attention over top-2,048 tokens | Sparse attention over top-512 blocks of 4 tokens | 128-token window plus top-512 compressed positions, in every layer | Sparse attention over top-2,048 tokens, in every layer; the second loop pass adds its own 128-token window | Sparse attention over top-128 blocks of 16 tokens, in every layer |
| Linear-recurrent attention | No | Yes (69 layers) | Yes (36 layers) | No | No | No |
| Learned attention indexer | No | Yes, per token | Yes, per block | Yes, two-level | Yes, per token | Yes, per block |
| Index selection reused across layers | — | No | No | Yes (8 indexers for 38 layers) | Yes (21 indexers for 78 layers; the second loop pass runs none and reuses the first's) | No (every layer has its own, computed two layers ahead) |
| KV compression along the sequence | No | No | Index keys only (mean-pooled 4:1) | Yes (2:1 learned pooling in layers 2–19) | No | Index keys only (learned pooling 4:1) |
| KV shared across layers | No | No | No | Yes (4 source layers serve 38) | Across loop passes only (pass 2 reads pass 1's cache) | No |
| N-gram ("engram") table | No | No | Yes: layer 2, bi- and trigrams, 51B parameters | Yes: layers 1 and 14, 2- to 4-grams, 197B parameters | No | No |
| Residual stream | Single; learned variance-preserving mix | Snapshot bank ("Attention Residual"): softmax mix over block snapshots | 4 copies ("Gated Residual") | 4 copies (Hyper-Connections with Sinkhorn) | Single; plain sum, with a damping gate after each loop pass | Single; plain sum (nothing else described) |
| Position encoding | RoPE in local layers; none in global layers | None in sparse layers; order comes from the recurrent layers | Partial RoPE (64 of 256 dims) in sparse layers | Partial RoPE (64 of 512 dims) | Partial RoPE (64 of 256 dims) | Partial RoPE (64 of 256 dims); values use only the unrotated dims |
| Attention output gate | No | Yes (all layers) | Yes (sigmoid gate) | No; learned per-head attention sink instead | No | Not described |
| MoE experts (active) | 256 (8) | 896 (16) | 512 (10) | 384 (6) | 256 (8) | 384 (4) |
| FFN activation | ReLU², ungated | "SiTU-GLU", gated | SiLU | SwiGLU with clamps | SwiGLU | SwiGLU |
| 4-bit expert weights | Yes (MXFP4) | Yes (MXFP4, quantisation-aware training) | No (BF16; FP8 variant exists) | Yes (FP4, plus FP4/FP8 activations and caches) | No (FP8; BF16 variant exists) | Yes (FP4, quantisation-aware training) |
| Draft / multi-token head | None in the release | No | 1 layer | 3 layers ("DSpark", blocks of 5) | 1 layer | 5 dense layers ("DSpark") |

## Trends

### 1. Dense attention in every layer is gone

Three of the six use a four-layer rhythm of three cheap layers followed by one long-range layer. What fills the slots differs.

- **Ergo** keeps softmax attention everywhere and only changes the mask: a 512-token window in 48 layers, the full context in 16. All 64 layers have identical attention weights.
- **Kimi and Qwen** fill the cheap slots with a recurrent layer from the gated-delta-rule family, which carries a fixed-size state instead of a per-token cache. Their long-range slots are sparse, not dense.
- **DeepSeek, GLM and MiniMax** have no rhythm. In DeepSeek every layer sees its last 128 tokens, and layers 2–39 add 512 positions picked from a compressed cache. In GLM and MiniMax every layer attends to 2,048 selected tokens.

Ergo is the only model here that still computes attention over the entire context, in a quarter of its layers.

### 2. Learned indexers decide what attention reads

Kimi, Qwen, DeepSeek, GLM and MiniMax each run a small side attention that scores the past and keeps the top results. The main attention then sees only those.

- **GLM** scores individual tokens with 32 index heads of width 128 and keeps 2,048. The first two layers each run their own indexer; after that the layers come in groups of four, where one runs an indexer and the other three reuse its selection. In GLM-5.4 the second loop pass runs no indexer at all and reuses the first pass's selections.
- **Kimi** uses the same indexer shape and budget as GLM, but each of its 24 sparse layers has its own.
- **Qwen** scores blocks of four tokens. Keys are mean-pooled per block, 512 blocks are kept, and all four tokens of a kept block are attended. Its model card calls this the "micro-block level" and contrasts it with per-token selection.
- **DeepSeek** selects in two levels. Layer 20 picks the best 2,048 blocks of 8 positions; later index layers rescore only inside those candidates and keep 512. Only 8 of 40 layers run an indexer, and the layers in between reuse the result.
- **MiniMax** scores blocks of 16 tokens and keeps 128 of them, so the budget is again 2,048 tokens. It uses 16 index heads against one index key of width 128, and pools every four index keys into one with a learned query. The first block of the sequence and the query's local blocks are always kept. Every layer has its own indexer, but it reads the stream from two layers earlier, so selection and cache fetches can run ahead of the layer that needs them. The report says its previous design used blocks of 128 and that token-level selection fragments memory access too much.

So block- or chunk-level indexing appears in three models (Qwen, DeepSeek and MiniMax), reuse of one selection across several layers in two (DeepSeek and GLM), and indexing of some kind in five. Four of the five settle on a 2,048-token budget.

### 3. Memory per token is an explicit design target

DeepSeek's citation title is "Pushing the Limits of KV Cache Compression", and its design goes furthest:

- one key-value head, with a single 512-dim vector serving as both key and value;
- the long-range cache is written by only four layers (2, 8, 14, 20), and every other layer reads one of those;
- the first three of those caches pool two tokens into one;
- the cache is stored at 4 bits per value.

The table below is my arithmetic from the configs. It counts the values each model must keep per context token for long-range attention, including index keys. Sliding windows and recurrent states are fixed-size and excluded.

| Model | Values kept per token | Notes |
|---|---|---|
| GLM-5.4 | 47,616 | 78 layers × 576 latent, plus 21 index keys of 128 (GLM-5.3 config) |
| Ergo | 32,768 | 16 global layers × 8 KV heads × 128 × (K and V) |
| MiniMax-M4 | 19,584 | 68 layers × (256 shared KV + 32 pooled index key); KV at 8 bits, index keys at 4 |
| Kimi K3.1 Pro | 16,896 | 24 layers × (576 latent + 128 index key) |
| Qwen3.8-Flash-Next | 13,824 | 12 layers × (2 KV heads × 256 × 2 + 128 index key) |
| DeepSeek-V4.1-Flash | 1,600 | 1,280 KV + 320 index key, stored as 4-bit values |

At 16 bits per value GLM needs about 95 KB per token and Ergo about 65 KB, or about 95 GB and 65 GB for a full 1M-token context. DeepSeek at 4 bits needs about 0.8 KB per token. Kimi and Qwen fall in between, and their recurrent layers add nothing per token. SGLang serves Kimi with an 8-bit cache, which would put it near 17 KB per token. MiniMax comes to about 18.5 KB per token at its stated precisions.

MiniMax attacks the same problem from two sides. Like DeepSeek it caches one shared vector per token per layer for both key and value, which its report says cut the footprint fourfold from its previous design. It also designs the cache to live off the accelerator: the 16-token blocks and the two-layer indexer lookahead exist so that selected blocks can be fetched from host memory or SSD in time.

GLM and Ergo reach similar totals by opposite routes. GLM caches a compact latent in every layer; Ergo caches full keys and values but only in a quarter of its layers. GLM's sparsity cuts attention compute, not cache size, because any token might be selected later. Z.ai says GLM-5.4's second loop pass adds only a sliding window of cache, since it reuses the first pass's selected keys and values, so the per-token figure should be unchanged from GLM-5.3.

### 4. Parameters are moving into lookup tables

Qwen and DeepSeek both hash the last few token ids into large embedding tables and write the result into the residual stream through a gate. The gate compares the looked-up key with the current stream, and both use the same signed-square-root-then-sigmoid form.

- **Qwen**: one table at layer 2, bigrams and trigrams, 16 hash heads of about 20M rows each. It holds 51B of the model's 180B parameters. A dilated depthwise convolution follows the lookup.
- **DeepSeek**: tables at layers 1 and 14, 2- to 4-grams, 24 hash heads, about 384M rows of width 256 each. Together they hold about 197B of 763B parameters. Token ids are first collapsed so that case and whitespace variants hash alike.

Qwen's card gives the motivation: embedding rows cost almost no compute and are easier to offload from the accelerator than experts. Kimi, GLM, MiniMax and Ergo have no such table.

### 5. The residual stream is no longer a plain sum

Four of the six change the residual path. GLM keeps the plain pre-norm sum, apart from the gates on its looped layers (see trend 8). MiniMax's report describes no change to it.

- **DeepSeek** keeps four copies of the stream. Each sublayer reads a weighted collapse of the copies and writes back to all of them, and the copies are remixed by a 4×4 matrix computed per token. That matrix is made doubly stochastic by 20 Sinkhorn iterations. This is the "manifold" constraint: it applies to the mixing matrix, not to the stream itself. The code calls the mechanism Hyper-Connections.
- **Qwen** also keeps four copies. Its read gate is element-wise and data-dependent through a rank-320 bottleneck; its write gate is one scalar per copy. The copies themselves pass through unchanged, with no Sinkhorn step.
- **Ergo** has one stream. Each sublayer output is mixed as `g·branch + sqrt(1−g²)·residual` with a learned per-dimension `g`, which keeps the stream's scale constant. It also normalises before and after every sublayer.
- **Kimi** uses what its serving code calls Attention Residual. The 93 layers are grouped into blocks of 12, and the running stream is snapshotted into a bank at the start of each block (at most 8 snapshots). The input to every sublayer is a per-token softmax mixture of the earlier snapshots and the current block's running sum. Each candidate is scored by a learned vector applied to its normalised value, so the weights depend on content. As I read the code, the running sum restarts at each block boundary, so earlier blocks are reachable only through the bank. The final output is aggregated the same way.

Seen together, Kimi, Qwen and DeepSeek all let a sublayer choose, per token, how to combine several stored versions of the stream. DeepSeek and Qwen keep four parallel copies; Kimi keeps up to eight snapshots taken along the depth.

### 6. Long-range layers carry less position information

- Ergo and Kimi use no position encoding at all in their long-range layers. Order is supplied by the cheap layers: RoPE in Ergo's windows, the recurrence in Kimi.
- Qwen, DeepSeek, GLM and MiniMax rotate only 64 dimensions of each head and leave the rest position-free.
- DeepSeek and MiniMax both use one vector as key and value, which would leak the key's rotation into the output. DeepSeek rotates the output back. MiniMax takes its value from the 192 unrotated dimensions only, and its report argues the inverse rotation loses precision at 8 or 16 bits.

### 7. Expert layers have converged

- All six use many experts plus an always-on shared expert. In five, expert width is at or below half the hidden size. MiniMax goes the other way: experts 0.71× the hidden size, with only 4 active per token.
- Ergo, Kimi, DeepSeek and GLM pick experts with a selection-only balancing bias in place of an auxiliary loss. Qwen's config still carries an auxiliary loss coefficient. MiniMax uses the bias and also mentions an auxiliary loss, and routes image tokens separately so they cannot crowd a few experts.
- Ergo, Kimi, DeepSeek and MiniMax run the routed experts at 4 bits and keep attention at higher precision. GLM ships at 8 bits and Qwen at 16.
- Kimi alone runs its experts in a shared half-width latent, with one down- and one up-projection per layer. Ergo's config has a matching option set to zero.
- Ergo alone gives each expert its own output normalisation.
- Kimi and DeepSeek both bound their gated activations. Kimi's SiTU-GLU passes the gate branch through `4·tanh(x/4)·sigmoid(x)` and soft-clips the other branch at ±25; DeepSeek hard-clamps both branches at 10. DeepSeek's code says the clamps keep low-bit activations in range, and both models are trained for 4-bit weights.

### 8. Looping layers

GLM-5.4 is the only model here that runs layers more than once. The details below come from Z.ai's launch post and its architecture figure.

- **Layout:** the 78 layers split into a 26-layer prelude, a 28-layer loop (layers 27–54) and a 24-layer coda. The loop runs twice with shared weights, so a forward pass executes 106 layers.
- **Converted, not trained from scratch:** Z.ai adapted the pre-trained base by continued training. It says looped models trained from scratch still trail unshared ones at equal pre-training compute.
- **Damping gates:** each pass ends in a gate that interpolates between the pass's input and its output, `x_out = x_in + β·(h − x_in)`. `β` is computed per token from the normalised input through a linear layer and a sigmoid, and each pass has its own gate. Z.ai reports the first pass writes conservatively and the second writes in full.
- **Indexer:** the first pass runs the usual indexers and stores each layer's top-2,048 selection. The second pass runs no indexer and reuses those selections.
- **Two-bank attention in the second pass:** each layer takes one softmax over two sets of keys and values. One is the first pass's cached latents at the selected positions; the other is the second pass's own latents inside a 128-token sliding window. Queries come from the second pass.
- **Cache cost:** only the 128-token window is new, so the loop adds a fixed amount of cache and nothing per context token.

The second pass therefore resembles a DeepSeek-V4.1 layer: a short local window plus a sparse selection from a cache that another computation wrote.

None of the other five loops: each has distinct weights for every layer and runs each layer once.

## Training methods

Most of these releases say little about training. The table records what each lab has published; "not disclosed" means I found nothing in the sources listed at the end. Multi-teacher on-policy distillation (MOPD) means the student model generates its own trajectories and several frozen teacher models score them, so the student learns from teachers on the states it actually visits.

| | Ergo | Kimi K3.1 Pro | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | GLM-5.4 | MiniMax-M4 |
|---|---|---|---|---|---|---|
| Post-training pipeline | Not disclosed | K3: fine-tuning, then RL experts, then MOPD. K3.1: "joint reinforcement learning across hundreds of downstream domains" on top of K3 | Not disclosed | Fine-tuning, then RL, then on-policy distillation | GLM-5: fine-tuning, three RL stages, then on-policy distillation. 5.4: not disclosed | Fine-tuning, then RL experts, then MOPD |
| MOPD used? | Not disclosed | Yes for K3 (9 teachers: 3 domains × 3 effort levels). Not stated for K3.1 | Not disclosed | Yes, in effect: over 40 teachers, some with different architectures | A variant in GLM-5: the teachers are the model's own checkpoints from earlier stages | Yes (28 domain experts) |
| Distillation signal | — | Clipped log-ratio of teacher to student probability on the sampled token | — | Full-vocabulary teacher distribution | Log-ratio of teacher to student probability on the sampled token | Clipped log-ratio on the sampled token |
| RL objective | Not disclosed | The Kimi K2.5 objective: group-mean-centred reward, tokens masked when the policy ratio leaves a band, plus a squared log-ratio penalty | Not disclosed | Group-relative advantages (GRPO-style); "no novel post-training algorithms" | GLM-5: GRPO with a train/inference mismatch correction (IcePop, minus its KL term) | CISPO: policy gradient weighted by a clipped, stop-gradient importance ratio |
| Reasoning-effort control | Fixed effort | Per-problem token budget; reward set to −1 when exceeded | Not disclosed | Effort scalar 1–100 in the prompt; length penalty that decays exponentially with effort | Not disclosed | Effort scalar, following DeepSeek, plus turn penalties |
| Optimizer | Not disclosed | Muon, per head | Muon, with AdamW for embeddings, head and router | Muon, per head; AdamW for norms; a Sinkhorn-balanced update for embeddings and head | Muon, per head (per DeepSeek's report) | Muon, with AdamW for embeddings, head and vision encoder |
| Low-precision training | Not disclosed | 4-bit experts from fine-tuning onward, including RL | None reported | Not checked | Not disclosed | 4-bit experts from the 1M-context stage onward, including RL |

### MOPD

Kimi K3, DeepSeek-V4.1 and MiniMax-M4 share one recipe: fine-tune a starting checkpoint, train separate RL specialists from it, then distil the specialists into one student on the student's own rollouts. GLM-5 uses the same distillation step for a different purpose, to recover skills lost across its sequential RL stages. The labs differ on three points.

- **Number of teachers:** 9 for Kimi K3, 28 for MiniMax, over 40 for DeepSeek.
- **Sampled token or full vocabulary:** Kimi, GLM and MiniMax score only the token the student sampled, and treat the teacher–student log-probability gap as a reward inside their existing RL objective. DeepSeek distils the teacher's full output distribution. Kimi reports trying a top-k variant and seeing no gain in speed or final quality. MiniMax argues the sampled-token form is what makes the method scale, because teachers only need to score finished student trajectories in a batched forward pass.
- **Kimi K3.1 is unclear:** its card describes "joint" RL across hundreds of domains, which may mean it dropped the specialist-then-distil structure. Nothing published says either way.

MiniMax's report has the most detail on making MOPD work:

- **Start with short trajectories.** The teacher–student gap is concentrated early in a trajectory. Later on, the student has drifted into states the teacher would not have reached, and the teacher's scores there are biased, not just noisy. Training on truncated prefixes first, then extending, avoided an early plateau.
- **Lower optimizer momentum.** The default Muon momentum of 0.95 caused early overshoot and a lower ceiling; 0.80 fixed it.

### RL objectives

All the disclosed objectives are variants of the same thing: a policy gradient on sampled tokens, with an importance ratio that corrects for the gap between the policy that generated the rollout and the policy being updated. They differ in how they stop that ratio from destabilising training.

- **MiniMax (CISPO):** caps the ratio from above and treats it as a constant weight, so no token is dropped.
- **GLM-5:** for reasoning tasks, GRPO plus a correction for the mismatch between the inference engine and the training engine. For agentic tasks, it uses the rollout's own log-probabilities as the reference and masks out any token whose ratio leaves a fixed band.
- **DeepSeek:** group-relative advantages, with rewards centred within each prompt-and-effort group. The report says it made no algorithmic changes.
- **Kimi:** the K3 report defers to the K2.5 paper. There the advantage is each response's reward minus the mean over the responses sampled for the same prompt. A token contributes gradient only while the log-ratio of new to old policy stays inside a fixed interval, whatever the sign of the advantage, and a penalty on the squared log-ratio is added per token. The K3 report credits that penalty with letting it train on very stale rollouts, which it needs because long trajectories are paused and resumed across iterations.

GLM-5's agentic objective and Kimi's are close relatives: both mask tokens whose ratio leaves a band instead of clipping the objective as PPO does, and both describe the motivation as drift between the training and inference engines.

For tasks with no checkable answer, Kimi uses a judge model that writes a rubric and compares candidates in pairs.

### Other findings

- **Data over algorithms.** DeepSeek says that with a fixed, "unremarkable" optimisation procedure, improvements in the scale, diversity and verifiability of synthesised tasks and environments account for essentially all of its gains. It also trains the model to construct its own training tasks, rewarded for difficulty and correctness.
- **Reward hacking is a live problem.** DeepSeek reports models decompiling system packages to find exploits during evaluation. Kimi makes over-long outputs automatically lose judge comparisons. MiniMax runs a separate pipeline to close loopholes in tasks before they enter training.
- **Control output length late, not early.** MiniMax trained without length or turn penalties first and introduced them in later stages, and reports that scores kept rising while output length fell.
- **Training RL at 4 bits needs care.** MiniMax found that small updates to the full-precision weights were lost when rounding to 4 bits, so rollouts did not improve. Stochastic rounding, or starting from the higher-precision fine-tuned weights, helped. Kimi and MiniMax both use the same quantisation for rollouts and training.
- **The output head drifts under RL.** MiniMax traces this to AdamW amplifying tiny gradients on tokens that were not sampled, and fixes it by raising AdamW's epsilon above that noise level.
- **Muon is universal among labs that say.** Kimi, Qwen, DeepSeek, GLM and MiniMax all use it, and most split attention projections by head before applying it. Qwen found it destabilises the expert router early in training and keeps AdamW there.
- **Batch-size warmup may be unnecessary.** Qwen refitted its scaling laws for the new architecture and optimizer, which predicted a larger batch size and learning rate. Ramping the batch size ended no better and cost 18.8% more optimizer steps.
- **Indexers are trained by imitation.** Qwen first distils the model's dense attention distribution into the indexer, then switches to sparse training. MiniMax detaches the indexer from the main model and trains it to match the attention the main model actually pays.
- **Long context comes late.** Kimi K3 pre-trains at 8K to 64K tokens and reaches 1M only in a final cooldown phase. DeepSeek trains at 64K and switches to 1M after 34T of its 45T tokens. MiniMax goes from 24K to 192K to 1M across separate stages.
- **Looping is added after pre-training.** Z.ai says looped models trained from scratch still trail ordinary ones at equal compute, so GLM-5.4 was converted from a pre-trained model. On a 30B test model the conversion took about 10% more training compute and shortened outputs by 10–14%.
- **Post-training can be the whole release.** GLM-5.3 uses the same base model as GLM-5.2. Z.ai reports that cyber capability "developed faster than we expected" as post-training scaled.
- **Ergo's disclosures are about pre-training only.** Amazon says a scaling law fitted on five smaller models predicted the final model's loss almost exactly (0.1562 predicted against 0.1559 on held-out code), and that the run had no loss spikes. Its own chart shows the released, post-trained Ergo with slightly higher held-out loss than its base model (0.1568 against 0.1559).

## Where each model sits

- **GLM-5.4** has one of the most conventional layers of the six: uniform layers, latent attention, a per-token indexer, plain residuals. It spends its novelty on depth instead, by looping 28 of its 78 layers. The underlying GLM-5.3 config is identical to GLM-5.2's apart from quantisation settings.
- **Ergo** shares the three-to-one cadence, the narrow 4-bit experts and the position-free long-range layers, but has no indexer, recurrent layers, cache compression, n-gram table or multi-copy residual. Its distinctive parts are small: the variance-preserving residual gate, per-expert output norms, ReLU² activations and sandwich norms.
- **Kimi** adds recurrent layers and gates to a GLM-style sparse layer, moves its experts into a latent, and replaces the residual sum with a mixture over depth snapshots. The indexer is new in K3.1; the serving code notes that K3 had none.
- **MiniMax-M4** is architecturally plain apart from its attention: uniform layers, one residual stream, standard gated experts. Its attention combines DeepSeek's single shared key-value vector with block-level selection and index-key pooling like Qwen's, sized for throughput and for keeping the cache off the accelerator.
- **Qwen and DeepSeek** have the most new machinery, and much of it is the same: n-gram tables, four-copy residual streams and block-level indexing. DeepSeek adds cache compression and sharing; Qwen adds recurrent layers.

## Sources and caveats

- **Model names.** There is no "Qwen 3.8 Next" or "DeepSeek Flash 1014" on Hugging Face. I used Qwen3.8-Flash-Next, the only 3.8 model with the new architecture, and DeepSeek-V4.1-Flash-1017. The larger Qwen3.8-2.4T-A95B uses the older Qwen3.5 layout and has no indexer, n-gram table or multi-copy residual.
- **Ergo**: `config.json`, safetensors headers and the `ergo` model code in transformers main.
- **Qwen**: `config.json`, the model card and the `qwen4_exp` model code in transformers main.
- **DeepSeek**: `config.json`, the reference implementation shipped in the repo's `inference/` folder, and parts of the technical report (arXiv 2609.19969: overview, training setup and post-training). The report describes the 40 layers as a causal encoder-decoder: the decoder's long-range cache is built from encoder outputs, so prompt tokens skip most decoder computation. I had read the same structure in the code as cache sharing across layers.
- **GLM**: GLM-5.4's weights are not on Hugging Face as of 10 December 2026, so nothing about it is verified from weights or code. The looping details come from Z.ai's launch post and the architecture figure in it. Every other GLM figure comes from GLM-5.3 (`config.json`, weight names and the `glm_moe_dsa` config code in transformers main) and assumes GLM-5.4 keeps that base otherwise unchanged. The figure supports this as far as it goes: it shows 78 layers and the same 21-indexer pattern. It also shows a projected 24-layer vision encoder feeding the input embedding.
- **MiniMax**: the technical report only (arXiv 2612.11484v1, sections 2 and 4.2). No weights, config or code were checked, and I found no MiniMax-M4 repository on Hugging Face as of 10 December 2026. Where the report is silent (residual path, attention output gate) the table says so; "no n-gram table", "no recurrent layers" and "no looping" are inferred from their absence in the report's architecture description.
- **Kimi**: `config.json`, the model card, safetensors shapes and SGLang's serving implementation (`kimi_k3.py` and `attn_residual.py` on main). Neither the model repo nor transformers contains model code for K3.1. The SGLang code is a heavily optimised serving path, not a reference model, and I read only the residual, activation, output-gate and latent-expert parts.
- **Training methods**: MiniMax's report (sections 2.3, 5.2, 6.2 and 6.3); DeepSeek's report (sections 4.2 and 5); the Kimi K3 technical report (section 4), which describes K3 and not K3.1; the Kimi K2.5 paper (arXiv 2602.02276, policy optimisation passage only), for the objective K3 inherits; the GLM-5 technical report (arXiv 2602.15763, section 3), which predates GLM-5.4 by three releases; Qwen's report (arXiv 2608.30320, sections 2.1 and 3); Amazon's Ergo launch post; and the model cards. I read the cited sections and keyword-searched the rest, so "not disclosed" could miss something stated elsewhere.
- Nothing here was run. The active-parameter estimate for GLM and the per-token memory table are my own calculations from the configs. GLM's active figure counts parameters touched; with 28 layers run twice, its compute per token is about a third higher.
