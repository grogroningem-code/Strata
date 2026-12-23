# NemoChonk Gyro quants on Strata (experimental)

This branch lets `strata-nemochonk` load agentionai's Gyro-M-Fast and Gyro-S files for NemoChonk Nano 95B-A7B. It starts from Strata commit 1503ce9f3, not from the newest release, and nobody upstream has reviewed it.

Measured with no drafter:

| File | Hardware | Chats at once | Tokens/s, all chats together |
|---|---|---:|---:|
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 1 | 104 |
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 8 | 315 |
| Gyro-S, `--cuda-graph 1` | RTX 4090 Laptop 16 GB, Windows, 58% of the experts on the card | 1 | 107 |

The first two rows are from the current code (24 December), averages over code and prose; [what changed for the RTX 20 cards](#faster-writing-on-rtx-20-cards) is below. The laptop row was measured on 23 December, and nothing in the new code targets that card. On Windows, add `--cuda-graph 1` and restart once after the first chats; the [README](README.md) has the steps.

There is no ready-made program to download; you build it yourself. The code is on the branch `nemochonk-gyro`. The `main` branch of this fork is an old copy of Strata and can't read these files.

Build (standalone, needs CMake 3.24 and CUDA; set 75 to your card's architecture, 89 for an RTX 40 card):

    git clone --depth 1 -b nemochonk-gyro https://github.com/grogroningem-code/Strata.git
    cd Strata
    cmake -S engine/src/nemochonk -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
    ninja -C build strata-nemochonk nc_unit_test
    ./build/nc_unit_test

Run on two cards, eight chats:

    ./build/strata-nemochonk --model NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf --port 8080 --gpus 2 --pipeline 1 --split 21 --kv kvarn65 --kv-idx q8 --kv-resident 32768 --parallel 8 --ctx 400000 --reasoning none --temp 1 --top-p 1 --min-p 0.005

For one card, drop `--gpus`, `--pipeline` and `--split`, and start with a smaller `--ctx` and `--parallel 1`.

## Prompt reading speed

Two RTX 2080 Ti, Linux, Gyro-M-Fast, one chat: 2,667 and 2,672 tokens/s for prompts of 16,000 and 15,500 tokens, average of three starts. The version of 22 December was just as fast there.

RTX 4090 Laptop 16 GB, Windows, Gyro-S, one chat, the command from the [README](README.md):

| Prompt length | Speed or time | Runs |
|---|---:|---:|
| about 11 tokens | 120 ms | 15 |
| about 26 tokens | 110 ms | 5 |
| about 46 tokens | 134 ms | 11 |
| about 100 tokens | 170 ms | 12 |
| about 240 tokens | 208 ms | 12 |
| 16,000 tokens, first prompt after a start | 2,183 tokens/s | 3 |
| 15,500 tokens, second prompt | 2,581 tokens/s | 3 |
| 48,000 tokens | 2,531 tokens/s | 3 |

These are averages, measured with the Gyro-S file of 21 December. agentionai has since replaced it with a better one of the same size; two starts with that file wrote prose at 107 and 108 tokens/s and read 48,000 tokens at 2,481 tokens/s. The short prompts ran on a build half an hour older than the published one. The version of 22 December read the 16,000-token prompts at 360 and 498 tokens/s with its default settings.

## What makes it fast on a 16 GB card

About 58% of the experts fit on the card, so most of the work went into the other 42%. Each step was measured on the laptop while writing prose; the steps ran on different builds, so the numbers don't add up exactly.

| Step | Writing, tokens/s |
|---|---:|
| Start: `--cuda-graph 1`, missing experts computed on the processor | about 50 |
| More of each token recorded in CUDA graphs | 60 to 65 |
| Missing experts sent to the card and computed there | 77 to 81 |
| Busiest experts loaded first, from the saved `.eprof` file | 84 |
| Faster GPU code for the experts and the recurrent layers | 89 |
| Prompts read 2,048 tokens at a time (reading 5 times as fast, but fewer experts fit) | 83 |
| Work buffers share memory: 296 instead of 280 experts per layer on the card | 87 |
| Five processor threads copy a missing expert instead of one | 107 |

None of these steps compresses the model any further. They change where the experts are computed and how they get there.

## Faster writing on RTX 20 cards

New on 24 December, for cards of the RTX 20 family (compute capability 7.5). Measured on 2x RTX 2080 Ti with Gyro-M-Fast and the eight-chat command from above, two starts per column, drafting off. Averages in tokens/s; with eight chats it's the total of all of them:

| | Before | Faster experts and matrices | Plus experts beside the mixer |
|---|---:|---:|---:|
| 1 chat, code | 91.1 | 95.5 | 104.4 |
| 1 chat, prose | 90.8 | 95.2 | 104.0 |
| 8 chats, code | 289 | 296 | 318 |
| 8 chats, prose | 285 | 301 | 312 |

Eight chats vary a lot between runs (275 to 335 for prose), so call that gain roughly 10%.

The middle column has two changes. A single token no longer reads the experts' lookup table through a texture, which turned out slower than plain shared memory, and with two to four chats the large 4-bit and 6-bit matrices are now worked off four rows at a time. The last column runs the experts of a block on a second CUDA stream while the attention or recurrent part of the same block is still computing, because the two don't need each other's results.

All of this is on by default for RTX 20 cards. Other cards keep their old code for the matrices and the second stream, since I haven't measured them there. `STRATA_NC_EXPERT_STREAM=1` turns the second stream on for any card, and `0` turns it off; it needs every expert on the card and does nothing with `--cuda-graph 1`.

The answers didn't get worse: scored on 1,536 positions of a novel, the new code differs from the old by a KL divergence of 0.0059 one token at a time and 0.0052 in steps of four. Running the old code twice gives 0.0055 and 0.0050. I haven't tried it with drafting, with very long chats, or with Gyro-S on these cards.

## What the cache settings compress

The chat memory grows with the context and competes with the experts for space on the card. Three settings shrink it:

- `--kv kvarn65` stores the attention keys in 6 bits and the values in 5 bits. That's about 350 bytes per token and layer instead of 1,024.
- `--kv-idx q8` compresses the search index. NemoChonk's 8 sparse attention layers look through the whole chat and pick the 2,048 most useful tokens, and the index is what they search. It takes 136 bytes per token and layer in 8 bits, against 256 without the flag: 170 MiB instead of 320 for 163,840 tokens. `--kv-idx kvarn5` goes down to 5 bits and 86 bytes, so 108 MiB; numbers are [below](#the-5-bit-search-index).
- `--kv-resident 32768` keeps 32,768 tokens of keys and values per layer on the card and the rest in normal memory. The index always stays on the card whole.

### How much quality the cache settings cost

I compared each setting with the uncompressed cache on Gyro-M-Fast, on 2x RTX 2080 Ti with a build from 22 December. Each text is one window of 153,600 tokens, and the last 8,192 are scored. The numbers are the mean KL divergence, which says how far the predicted word probabilities drift; 0 means no change.

| Cache setting | Novel | Python code | Wikipedia | CUDA code | Average |
|---|---:|---:|---:|---:|---:|
| `--kv q8_0` | 0.00175 | 0.00117 | 0.00140 | 0.00093 | 0.00131 |
| `--kv kvarn65` | 0.00202 | 0.00171 | 0.00183 | 0.00150 | 0.00176 |
| `--kv kvarn65 --kv-idx q8 --kv-resident 32768` | 0.00210 | 0.00164 | 0.00168 | 0.00140 | 0.00170 |
| uncompressed, run a second time | 0.00168 | 0.00109 | not run | not run | |

The last row is the noise: at this length two identical runs already differ that much. With the recommended settings the most likely next word stayed the same in 97.7% (novel) to 99.2% (CUDA code) of the positions, and perplexity moved by less than 0.2%. On shorter windows of 8,192 tokens (Wikipedia text, first upload of Gyro-M-Fast), `q8_0` gave 0.00124, `kvarn65` 0.00153, and `kvarn65` with the 8-bit index 0.00160.

I tested the search index alone on 23 December, with uncompressed keys and values and the current Gyro-M-Fast file. For the sizes below 8 bits a test build only rounded the index values, to see whether they'd be worth writing. The 5-bit KVarN one was, and it's in the engine now.

| Search index | 8,192 tokens, average of 4 texts | Novel, 153,600 | Python code, 153,600 |
|---|---:|---:|---:|
| uncompressed, run a second time | 0.00070 | 0.00173 | 0.00099 |
| 8 bits (`--kv-idx q8`) | 0.00136 | 0.00178 | 0.00110 |
| 6 bits, KVarN | 0.00138 | 0.00172 | 0.00114 |
| 6 bits, plain | 0.00137 | 0.00184 | 0.00122 |
| 5 bits, KVarN | 0.00138 | 0.00184 | 0.00119 |
| 5 bits, plain | 0.00139 | 0.00198 | 0.00126 |
| 4 bits, KVarN | 0.00140 | 0.00193 | 0.00131 |
| 4 bits, plain | 0.00141 | 0.00245 | 0.00141 |
| 2 bits, plain | 0.00213 (2 texts) | 0.08249 | 0.05185 |

"Plain" mixes the 128 values of a token with a Hadamard rotation, then rounds them with one scale per token. KVarN also balances the values across groups of 128 tokens. Each cell is a single run, so don't read much into the last digit; still, KVarN did better than plain at every size on both long texts, by roughly one bit.

Short windows hide the damage: plain 4 bits looks free at 8,192 tokens and isn't at 153,600.

### The 5-bit search index

`--kv-idx kvarn5` is new since the evening of 23 December. I ran it against `q8` on 2x RTX 2080 Ti with Gyro-M-Fast and the eight-chat command from above, three starts each. Speeds are medians in tokens/s.

| | `--kv-idx q8` | `--kv-idx kvarn5` |
|---|---:|---:|
| Index for 8 chats of 400,000 tokens | 3.24 GiB | 2.06 GiB |
| Writing, 1 chat, after a 154,076-token text | 79.3 | 81.0 |
| Writing, 1 short chat, code | 91.5 | 91.5 |
| Writing, 8 short chats together, code | 289.5 | 291.2 |
| Writing, 8 short chats together, prose | 287.8 | 290.4 |
| KL divergence, novel, 153,600 tokens | 0.00174 | 0.00179 |
| KL divergence, Python code, 153,600 tokens | 0.00110 | 0.00115 |
| KL divergence, novel, 8,192 tokens | 0.00292 | 0.00301 |
| KL divergence, Python code, 8,192 tokens | 0.00066 | 0.00073 |

So you get 1.18 GiB back across the two cards, and a very long chat writes 2% faster. Short chats don't change: those differences sit inside the noise. The quality cost is small but shows up on all four texts. Reading the long text took about 75 seconds either way.

I haven't run it on the RTX 4090 Laptop or with eight long chats at once, so the commands in this guide still say `q8`. The speeds in this table are from before the changes of 24 December. Apart from the first one, the KL values for `q8` come from earlier builds.

This measures the cache only, not what the Gyro quantization does to the model. For that, see agentionai's own numbers on the model page.

## What to know first

- Builds from before the evening of 23 December have a bug with `--kv kvarn65`: when a chat was fully reset and then continued from a saved point, the engine could read cache rows that had already been overwritten, and the answer drifted slightly. It's fixed; pull and rebuild.
- CUDA only. I haven't built the new code for AMD, Intel or Apple.
- I haven't run Strata's Golden-36 quality comparison against BF16.
- Drafting (MTP) works but barely helps one chat, so the numbers above leave it off.
- The engine writes a small `.eprof` file next to the model, with counts of the experts your chats used. `--expert-profile off` turns that off.
- The log sometimes prints a nonsense speed such as `3000000000.00 tok/s`. Ignore it.

Most of the code was written by an AI model (Gemini 4 Neon) and reviewed by separate model runs; I built it and ran it on the hardware above with Claude Code. The `kvarn` cache formats are ported from BeeLlama (MIT, see engine/src/nemochonk/NOTICE.md).
