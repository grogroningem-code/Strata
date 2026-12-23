# NemoChonk Gyro quants on Strata (experimental)

This branch lets `strata-nemochonk` load agentionai's Gyro-M-Fast and Gyro-S files for NemoChonk Nano 95B-A7B. It starts from Strata commit 1503ce9f3, not from the newest release, and nobody upstream has reviewed it.

Measured with no drafter:

| File | Hardware | Chats at once | Tokens/s, all chats together |
|---|---|---:|---:|
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 1 | 87 |
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 8 | 288 |
| Gyro-S, `--cuda-graph 1` | RTX 4090 Laptop 16 GB, Windows, 58% of the experts on the card | 1 | 107 |

The two Linux rows are from the version of 22 December. I've compiled the current code on that machine but not measured it there yet. On Windows, add `--cuda-graph 1` and restart once after the first chats; the [README](README.md) has the steps.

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

What to know first:

- CUDA only. I haven't built the new code for AMD, Intel or Apple.
- I haven't run Strata's Golden-36 quality comparison against BF16.
- Drafting (MTP) works but barely helps one chat, so the numbers above leave it off.
- The engine writes a small `.eprof` file next to the model, with counts of the experts your chats used. `--expert-profile off` turns that off.
- The log sometimes prints a nonsense speed such as `3000000000.00 tok/s`. Ignore it.

Most of the code was written by an AI model (Gemini 4 Neon) and reviewed by separate model runs; I built it and ran it on the hardware above with Claude Code. The `kvarn` cache formats are ported from BeeLlama (MIT, see engine/src/nemochonk/NOTICE.md).
