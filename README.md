# NemoChonk Gyro on Strata

This fork of [Strata](https://github.com/Niko1221/Strata) runs agentionai's Gyro quants of NemoChonk Nano 95B-A7B, a mixture-of-experts model whose original files take 63 GB. Gyro-M-Fast fits on two 22 GB cards; Gyro-S runs on a single 16 GB laptop card.

| File | Hardware | Chats at once | Writing, tokens/s, all chats together |
|---|---|---:|---:|
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 1 | 104 |
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 8 | 315 |
| Gyro-S | RTX 4090 Laptop 16 GB, Windows, 58% of the experts on the card | 1 | 107 |

All without a drafter. With one chat, the two 2080 Tis read long prompts at about 3,240 tokens/s and the laptop at about 3,870.

It's experimental. The code starts from Strata commit 1503ce9f3 rather than the newest release, nobody upstream has reviewed it, and it needs an NVIDIA card. Looking for the normal Strata app with its installer and the other models? That's [Niko1221/Strata](https://github.com/Niko1221/Strata).

## What this fork adds

| Feature | Flag | Default |
|---|---|---|
| Gyro-M-Fast and Gyro-S files | `--model FILE.gguf` | |
| KVarN compression of the chat memory, 5 or 6 bits | `--kv kvarn65`, `kvarn56`, `kvarn5` | off |
| Compressed search index, 8 bits or 5-bit KVarN | `--kv-idx q8`, `kvarn5` | off |
| Part of the chat memory in normal RAM | `--kv-resident 32768` | off |
| Up to 8 chats at once | `--parallel 8` | 1 |
| Two cards working at the same time | `--gpus 2 --pipeline 1 --split 21` | off |
| Drafting with an MTP file | `--mtp 1 --mtp-gguf FILE` | off |
| [Thinking guard](#thinking-guard) against endless reasoning | `--think-budget 8192` | off |
| Missing experts computed on the card, not the processor | automatic from about 20 GB/s PCIe | on |
| Experts beside the mixer on a second stream | `STRATA_NC_EXPERT_STREAM` | on for RTX 20 |
| Fewer kernel launches under Windows | `--cuda-graph 1` | off |

`--help` lists the rest. The server speaks the OpenAI API at `/v1/chat/completions`, with streaming and tool calls, and takes pictures if you pass a vision file with `--mmproj`.

## Build

There's no ready-made program to download. You need CMake 3.24, Ninja, a C++ compiler and the CUDA Toolkit. Set `75` for RTX 20 cards, `86` for RTX 30, `89` for RTX 40.

    git clone --depth 1 https://github.com/grogroningem-code/Strata.git
    cd Strata
    cmake -S engine/src/nemochonk -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
    ninja -C build strata-nemochonk nc_unit_test
    ./build/nc_unit_test

On Windows, do this in the "x64 Native Tools Command Prompt for VS". The model files are on [Hugging Face](https://huggingface.co/agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF).

## Run

### Two 22 GB cards, eight chats

    ./build/strata-nemochonk --model NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf --port 8080 --gpus 2 --pipeline 1 --split 21 --kv kvarn65 --kv-idx q8 --kv-resident 32768 --parallel 8 --ctx 400000 --reasoning none --temp 1 --top-p 1 --min-p 0.005

Each chat can grow to 400,000 tokens. All experts stay on the cards. `--reasoning none` turns thinking off; use `low`, `high` or `max` to turn it on.

### One 16 GB card, Windows

    build\strata-nemochonk.exe --model NemoChonk-Nano-95B-A7B-Gyro-S.gguf --port 8080 --gpus 1 --parallel 1 --ctx 163840 --chunk 4096 --cuda-graph 1 --kv kvarn65 --kv-idx q8 --kv-resident 32768 --reasoning none --temp 1 --top-p 1 --min-p 0.005

Close programs that use the graphics card first. Then chat for a few minutes and restart the server once. **The 107 needs that restart:** the engine counts which experts your chats use, saves the counts next to the model in a file ending in `.eprof`, and loads the busiest experts first at the next start. My runs used a file learned from 16 other prompts (12 prose, 4 code).

If you get less:

- Send one chat at a time. I haven't measured several on this laptop.
- Look for `--cuda-graph: coalesced decode / verify segments and T=1 experts run as CUDA graphs` in the startup log. Without that line the flag is off.
- Look for `eprof=1` in the `Loaded in` line; `eprof=0` means there's no saved expert file yet.
- Check the `experts=...` part of the `GPU 0` line. My runs had 296 of 512 experts per layer on the card (57.8%) with the default pieces, and 284 (55.5%) with `--chunk 4096`. More free card memory means more experts on the card.
- `cold-expert GPU prefill ON, decode(T<=8) ON` should follow the PCIe probe, which showed 23.8 GB/s here. I haven't tried a slower link.

## Thinking guard

With thinking on, this model can go round in circles for thousands of tokens. The guard is off unless you set it, and works in up to three stages:

    --reasoning high --think-budget 8192 --think-nudge 400 --think-revisit "2400:I keep going back and forth on this. What I already have points to" --think-revisit "5000:I already decided this, and repeating the analysis won't change it. So my answer is"

- `--think-revisit N:TEXT` watches for sentences that start with "wait", "actually", "let me re-check" and the like. After N thinking tokens and five more of those, it writes TEXT into the model's thoughts and lets it carry on. You can give several stages. `--think-revisit-count` changes the five; `--think-revisit-phrases "A|B"` replaces the word list.
- `--think-budget N` is the limit. When `--think-nudge` tokens are left (400 by default), the engine writes one reminder, "That is enough checking. The option that holds up best is", so the model can finish its thought. `--think-nudge-msg` changes the text.
- At the limit it writes "I'll settle on that and answer now." and closes the thinking (`--think-end-msg`).

The engine inserts text only after a finished line or sentence, waiting at most about 200 tokens for one. End your texts mid-sentence and without a trailing space, so the model continues them. A request can set its own limit with `reasoning_budget_tokens`; `0` turns the guard off for that request. The guard works in the server (`--port`) only. It can't be combined with drafting: the engine refuses to start with both flags, and with drafting on it ignores a limit set in a request.

I tested the first version on Gyro-M-Fast with a limit of 1,200 tokens and high reasoning. On 48 hard picture questions it cut the average thinking (geometric mean) from 2,314 to 1,129 tokens and the longest from 13,076 to 1,360, with 30 right answers instead of 28. Ordinary tasks didn't suffer:

| Tasks right | Without | With |
|---|---:|---:|
| Math, 24 | 24 | 24 |
| Knowledge, 24 | 23 | 24 |
| Code, 24 | 23 | 23 |
| Tool calls, 6 | 6 | 6 |

This is the second version. It adds `--think-revisit` and more room to finish, passes its unit tests, and hasn't run on the full model yet.

## Drafting (MTP)

    --mtp 1 --mtp-gguf MTP-FILE.gguf --mtp-depth 3 --mtp-draft-p-min 0.8 --mtp-draft-vocab LIST.bin

A small extra model guesses the next words and the big one checks them. The best setup I found is a 4-bit MTP file, three guesses at most, a stop when the drafter is less than 80% sure, and a list of 65,536 words to guess from. Build such a list with `tools/nc_draft_vocab.py`; lists made for other models don't fit, because the token numbers differ.

Tokens/s on 2x RTX 2080 Ti at temperature 1, measured on 22 December, before the changes that took plain writing from 91 to 104:

| | No drafting | MTP | N-gram, up to 5 |
|---|---:|---:|---:|
| 1 chat, code | 88.5 | 110.7 | 84.3 |
| 1 chat, prose | 88.5 | 94 | 83.5 |
| 1 chat, JSON | 87.1 | 116.1 | 87.5 |
| 1 chat, editing given code | 88.4 | 119.4 | 167.9 |
| 8 chats, code | 250 | 153 | 131 |
| 8 chats, prose | 253 | 133 | 148 |

So it can pay off for a single chat and always loses with eight, since `--pipeline 1` can't draft. N-gram drafting (`--lookup 3`) needs no extra file. I haven't repeated this on the current code.

The drafter always proposes its most likely word. `--mtp-draft-temp 1` makes it draw at random instead, with `--mtp-draft-top-k`, `--mtp-draft-top-p` and `--mtp-draft-min-p` as limits; that was slower here (94.2 against 96.6 tokens/s). The check at temperatures above 0 is exact speculative sampling, so drafting isn't meant to change what the model would say.

## Prompt reading speed

The code of 24 December reads long prompts 21% to 54% faster than the version I published the night before. All numbers are tokens/s with one chat and no drafting; each machine ran the command from this guide, except that the 2080 Tis also had `--expert-profile off`.

| | Before | Now | Starts now |
|---|---:|---:|---:|
| 2x RTX 2080 Ti, Gyro-M-Fast, 16,000 tokens | 2,512 | 3,228 to 3,268 | 3 |
| 2x RTX 2080 Ti, Gyro-M-Fast, 70,000 tokens | 2,212 | 3,227 to 3,253 | 3 |
| RTX 4090 Laptop 16 GB, Gyro-S, 16,000 tokens | not measured | 3,902 to 3,960 | 3 |
| RTX 4090 Laptop 16 GB, Gyro-S, 48,000 tokens | 2,517 | 3,863 to 3,874 | 3 |

Two of those gains come from settings. `--kv-idx q8` matters on RTX 20 cards, because they can search the 8-bit index with their integer units and have no fast path for the uncompressed one; the "before" runs there used the uncompressed index. (An older test of mine, on 23 December, read 16,000 tokens at 2,667, so count that row as a gain of 21% to 29%.) On the laptop, `--chunk 4096` reads 4,096 tokens per step. Steps of 2,048 were 4% slower and 8,192 gained less than 1%.

The rest is new GPU code:

- The experts use one input scale per 128 values, so a step does less work per expert.
- The recurrent layers got a new program for steps of 512 tokens or more.
- The attention unpacks the `kvarn` cache in pairs of 16-bit numbers, and falls back to the old 32-bit code when a value doesn't fit.
- The 2,048 chosen tokens come out of a bitmap instead of a sort. Same list, less time.

Writing speed didn't move: about 104 tokens/s with one chat and 306 to 326 with eight on the 2080 Tis, 101 to 104 on the laptop after a 48,000-token prompt.

It costs a little accuracy. Against the version before, KL divergence on a novel is 0.0036 on the 2080 Tis, where running the old code twice gives 0.0032. On the laptop it's 0.0041 against 0.0038 for the step before the new expert scales. The attention change added nothing I could measure.

Short prompts, on the laptop with the code of 23 December and default steps (I haven't repeated these):

| Prompt length | Time | Runs |
|---|---:|---:|
| about 11 tokens | 120 ms | 15 |
| about 26 tokens | 110 ms | 5 |
| about 46 tokens | 134 ms | 11 |
| about 100 tokens | 170 ms | 12 |
| about 240 tokens | 208 ms | 12 |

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

New on 24 December, for cards of the RTX 20 family (compute capability 7.5). Measured on 2x RTX 2080 Ti with Gyro-M-Fast, two starts per column, drafting off. The command was the eight-chat one from above with two differences: the search index was uncompressed (no `--kv-idx`) and `--expert-profile off`. In an earlier test the 8-bit index wrote just as fast. Averages in tokens/s; with eight chats it's the total of all of them:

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

I haven't run it on the RTX 4090 Laptop or with eight long chats at once, so the commands in this guide still say `q8`. The speeds in this table are from before the changes of 24 December, and I haven't repeated the comparison with the new reading code. Apart from the first one, the KL values for `q8` come from earlier builds.

## What to know first

- CUDA only. I haven't built the new code for AMD, Intel or Apple.
- I haven't run Strata's Golden-36 quality comparison against BF16. The KL numbers above measure the cache, not what the Gyro quantization does to the model; agentionai publishes that on the model page.
- Builds from before the evening of 23 December have a bug with `--kv kvarn65`: after a full reset, a chat continued from a saved point could read overwritten cache rows, and the answer drifted slightly. Pull and rebuild.
- I haven't compared the answers of `--cuda-graph 1` with the default on the full model; the unit tests do it on a small one.
- The engine writes a small `.eprof` file next to the model. `--expert-profile off` turns that off.
- The log sometimes prints a nonsense speed such as `3000000000.00 tok/s`. Ignore it.

## Credits

[Strata](https://github.com/Niko1221/Strata) and its NemoChonk engine are by Niko1221 and contributors ([MIT license](LICENSE)); please [support the original project](https://github.com/sponsors/Niko1221). The Gyro files are by [agentionai](https://huggingface.co/agentionai). Most of the code was written by an AI model (Gemini 4 Neon) and reviewed by separate model runs; I built it and ran it on the hardware above with Claude Code. The `kvarn` cache formats are ported from BeeLlama (MIT, see engine/src/nemochonk/NOTICE.md).
