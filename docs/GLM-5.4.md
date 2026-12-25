# GLM-5.4 in WeightSwarm

GLM-5.4 (`zai-org/GLM-5.4`, published 2026-12-23) is a mixture of experts in which a block of layers runs twice. WeightSwarm's own engine runs its
text part. This page says what was built, how it was checked, what the numbers are, and what is missing.

## What the model is

| | |
|---|---|
| Layers stored / executed | 78 / 106: layers 0-25 once, 26-53 twice, 54-77 once |
| Width, heads, vocabulary | 6144, 64, 154,880 |
| Experts | 256 per layer, 8 chosen per token, one always on; the first 3 layers have none |
| Attention | latent (keys and values of a token in 576 numbers), with a scorer that picks 2048 positions once a text is longer than that |
| Second round of the block | each layer sees its own first-round cache (at the positions chosen then) and the last 128 tokens of the second round, in one softmax |
| End of a round | a learned gate per token decides how much of the round's work stays |
| Context | 1,048,576 tokens |
| Files | 780 GB in MXFP8 (8-bit floats, a power of two per 32 values); about 1.5 TB in BF16 (`zai-org/GLM-5.4-BF16`) |

## What was checked

1. **Against the reference code**, on tiny random models (`scripts/verify_glm.py`; the reference is the open pull request huggingface/transformers#52355,
   because no released version has the model): 5 GLM-5.4 set-ups and 3 of GLM-5, three text lengths each. Everything attended, a short window, 7
   chosen positions, three rounds, MXFP8 files. All 24 comparisons agree; the largest logit difference prints as 0.00000.
2. **Invariants** (`crates/ws-runtime/tests/latent.rs`): one pass, token by token, after a rollback, from restored cache blocks, in a token tree, and
   with layers and experts streamed, all bit for bit the same.
3. **The real weights**, by byte range: only the layers and the experts the prompt needs were fetched, 219 of 780 GB. Log:
   [`results/glm-5.4-real-weights-2026-12-23.txt`](results/glm-5.4-real-weights-2026-12-23.txt).

| Text so far | The model's favourite | Probability |
|---|---|---:|
| The capital of France is | ` Paris` | 18% |
| The capital of France is Paris, and the capital | ` of` | 96% |
| The capital of France is Paris, and the capital of Japan | ` is` | 99% |
| The capital of France is Paris, and the capital of Japan is | ` Tokyo` | 99% |
| … Tokyo | `.` | |

Average surprise over the 12 predictions: 3.67 nats per token (guessing would be 12.0). Four are below 1%: " capital" after "The", " of" after that, " France" after "The capital of", and
the word after "Paris,", where the model expected its own `[gMASK]` marker. One short prompt shows that the weights are read and used as intended. It is
**not** a comparison with the reference on the real weights, which would need a machine that holds 780 GB, and it says nothing about quality in use.

| Real run on 2 CPU cores, 8 GB RAM, no GPU | |
|---|---:|
| Prompt of 13 tokens | 2598 s, most of it downloading (217 GB at 196 MB/s) |
| Each further token | about 9 minutes, about 30 GB of experts downloaded again (tests ran beside it) |
| Private memory | 0.7 to 1.8 GB; the rest is mapped files |

These times measure a download, not the engine. **No useful speed has been measured for GLM-5.4.** Four things decide it: memory for 780 GB (or a
quantized copy), memory bandwidth, disk speed if experts are streamed, and a GPU path for this attention, which does not exist yet.

## Using it

With the files on a disk large enough:

    weightswarm import /path/to/GLM-5.4 --name glm
    weightswarm run glm --prompt "The capital of Japan is" --stream-budget 32G

Without them, for a look at a short prompt (needs `curl`, about 40 GB of disk and hundreds of GB of traffic):

    cargo run --release -p ws-runtime --example from_hub -- zai-org/GLM-5.4 --prompt "The capital of Japan is" --next 2 --dir parts --keep 6

Testers with a large machine: please run `scripts/verify_model.py` with the transformers branch above and send the report (see
[TESTING_GUIDE.md](TESTING_GUIDE.md)).

## Not built or not tested

- Pictures and video, and the multi-token-prediction layer (layer 78), which would allow drafting.
- Running it resident on a GPU: latent attention, experts and the loop are CPU paths.
- The scorer on the real weights: it starts to matter above 2048 tokens. On tiny models it matches the reference.
- (Done on 2026-12-25: MXFP8 stays as it is in memory, 1.125 bytes a weight with its scales instead of 2. Not run again with the real model.)
- `quantize` reading MXFP8 files; quality after quantization.
