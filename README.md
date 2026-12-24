# HydraY Chess Engine

HydraY is a C++23 UCI chess engine with NNUE evaluation, for GUIs, bots and
automated testing: bitboards with PEXT sliding attacks, iterative deepening
alpha-beta/PVS with Lazy SMP, a lockless transposition table, Syzygy probing,
and a king-bucketed NNUE with threat inputs embedded in the binary. There is
no handcrafted evaluation since 2.0.0: strength comes from better nets.
Development happens on Linux; `make release` also cross-compiles Windows.

## Binaries

Releases carry static binaries for Linux and Windows, with the net embedded.
Pick the first line that describes your CPU:

| Build | CPU | Speed |
|---|---|---|
| `x86-64-v3-vnni` | AVX-VNNI: Intel 12th gen and later, AMD Zen 5 | 1.05 |
| `x86-64-v3` | AVX2 + BMI2: Intel Haswell and later, AMD Zen 3 and Zen 4 | 1.00 |
| `x86-64-v3-nobmi2` | AVX2: AMD Zen 1 and Zen 2, whose PEXT is very slow | 0.89 |
| `x86-64-v2` | SSE4.2 + POPCNT, for older CPUs | 0.64 |

Speed is nodes per second relative to `x86-64-v3` on one Intel performance core
(bench 12); the `x86-64-v2` binaries of 5.0.0 and 5.0.1 are much slower, at
0.15. All four search the same tree: a fixed-depth search visits the same nodes
on every build.

## Building

Needs `clang++` (preferred when installed) or `g++` with C++23, GNU `make`,
OpenMP and an x86-64 CPU; `mingw-w64` for Windows builds (`wine` runs them on
Linux).

```sh
make prod            # optimized build -> ./chess (-O3 -march=native, LTO)
make prod ARCH=-march=x86-64-v3   # portable build: a native binary may not start elsewhere
make pgo [ARCH=...]  # clang profile-guided build, about 1% faster
make release         # every release binary -> release/ (Linux and Windows)
make prod_windows    # cross-compile -> ./chess.exe
make debug | make cls | make help
make EXE=<name> [CXX=...] [EVALFILE=<net>]   # OpenBench build, optional net to embed
```

Objects go to `output/`. `make release` hides the tuning options
(`-DHYDRAY_RELEASE`); every other build keeps them for `tuning/`. With clang
it also builds the Linux binaries with PGO, which needs `llvm-profdata` and a
CPU that can run all four targets (AVX-VNNI included).

## Running

```sh
./chess                              # UCI (also uci, -uci, --uci)
./chess bench [depth]                # fixed-depth node fingerprint, default 14; last line `<nodes> nodes <nps> nps`
./chess perft suite [maxdepth]       # standard positions vs published counts
./chess perft [divide] <depth> [fen]
./chess datagen [options]            # self-play training data, see NNUE below
./chess datagen-dump <file.bin> [count]
./chess nnue-selftest <net.nnue>     # incremental accumulator == from-scratch rebuild
```

```txt
uci
isready
position startpos moves e2e4 e7e5
go depth 10
quit
```

### UCI options

```txt
Threads              spin,   default 1 (Lazy SMP)
Hash                 spin,   default 64 (MB, 1-4096)
Move Overhead        spin,   default 30 (ms kept in reserve for GUI and network lag)
Ponder               check,  default false (the GUI may send `go ponder`)
EvalFile             string, external .nnue net (default: embedded net)
SyzygyPath           string, tablebase directory
SyzygyProbeDepth     spin,   default 1 (minimum depth to probe at internal nodes)
MultiPV              spin,   default 1 (root lines reported per depth)
Clear Hash           button
```

`go` takes `searchmoves <moves>` and `mate <n>` besides the usual limits. After three
seconds a search also reports the root move it is on and aspiration bounds.

Outside release builds the tunable search constants of
`engine/search/search_constants.hpp` are also exposed as `spin` options.

**Syzygy**: the search probes 3-4-5 piece WDL tables at internal nodes and
plays the best DTZ move at a tablebase root. `engine/syzygy/download_syzygy.sh`
fetches them (~1 GB, not in git) from Lichess into `engine/syzygy/files`,
checked against `syzygy-3-4-5.sha256`; run again it repairs missing or damaged
files (`--check` only reports). Datagen uses the same files.

**Hash**: 4 entries per 64-byte bucket. On Linux the table is aligned to
2 MiB and advised for transparent huge pages, granted when
`/sys/kernel/mm/transparent_hugepage/enabled` is `always` or `madvise`.

## Testing

```sh
make test && ./tests/test      # functional tests, perft suite at depth 4 included
make perf | make all-tests | make test-valgrind
./chess perft suite 6          # every published perft depth (~626M nodes, seconds)
```

Perft counts the leaves of the legal-move tree; the counts of the standard
positions are published, so one wrong number proves a bug in move generation,
legality or make/unmake, with no search involved. It is deterministic and
load-independent: run it after any change there. When a count is wrong,
`perft divide` per root move narrows it down to the offending move.

Functional tests do not catch strength regressions. SPRT against a frozen
baseline, CCRL-anchored gauntlets, Stockfish calibration and SPSA tuning of
the search constants are documented in [tuning/README.md](tuning/README.md).

`make analyze` runs cppcheck, clang-tidy, iwyu, scan-build, the GCC analyzer,
cppclean and lizard (whichever are installed); `make complexity` lizard only.

## NNUE Evaluation

The evaluator is a quantised network:
`(768x4kb_hm + 63,554 threats -> 768)*2` dual-perspective accumulator,
pairwise-multiplied, then `768 -> 16 -> 1` with SCReLU and 8 output buckets.
Piece inputs are king-bucketed (4 buckets, horizontally mirrored); threat
inputs (since 5.0.0) encode which piece attacks or defends which, with i8
weights summed into the same accumulator. The accumulator is updated
incrementally on make/unmake; a king move across a bucket boundary refreshes
that perspective from a Finny table. The first net (768->256) measured
**+662 Elo** against the old handcrafted evaluator; later nets are validated
against the previous release.

- The net is **embedded in the binary** (`nnue/net/hydray.nnue` via
  `.incbin`). The file is not in git: `make` downloads it from the Hugging Face
  bucket [ThomasGhione/hydray-net](https://huggingface.co/buckets/ThomasGhione/hydray-net)
  as named by `nnue/net/hydray.nnue.sha256`. To ship a new net run
  `script/net.sh push <file.nnue>` (needs `HF_TOKEN` and the `hf` CLI), commit
  the updated `.sha256`, and rebuild.
- `EvalFile` loads an external net instead, to A/B candidates without
  rebuilding.
- The only handcrafted constants left are the piece values (`PIECE_VALUES`)
  used by SEE, capture ordering and the qsearch delta margins.

### Where the net comes from

The net is HydraY's own work, end to end:

- **Data**: self-play games of HydraY only, generated with `./chess datagen` at
  8,000-16,000 nodes per move from random 8-9 ply opening walks. Positions are
  labelled with HydraY's own search score and the game result; Syzygy
  tablebases adjudicate endings. No Stockfish, Leela or other engine's games,
  evaluations or nets were used, as data or as labels.
- **Lineage**: the first net (2.0.0) was trained on games of HydraY's old
  handcrafted evaluator; every later net on games played by an earlier HydraY
  net.
- **Training**: [bullet](https://github.com/jw1912/bullet) with our recipe, from
  random weights followed by a fine-tune. The 5.0.0 net was trained on a pool
  of 5.0 billion positions.

### Generating training data

```sh
./chess datagen --out nnue/data/pc1 --threads 8 --nodes 8000
./chess datagen --help        # every option with its default
```

Games are written in bulletformat. All threads append whole games to
`<prefix>.sNNNN.bin.part`; every `--shard` positions (default 50M, 1.6 GB) it
is sealed as `<prefix>.sNNNN.bin` with a JSON manifest (positions, machine,
build, labeler net fingerprint, nodes, seed...) and never changes again, so it
can be uploaded or trained on while the run goes on. Ctrl+C or SIGTERM is
safe: a restart appends to the open `.part` (`--seal-on-exit` seals it
instead), and a restart with other settings seals it first, so a shard never
mixes two configurations. Below `--min-free-gb` free (default 4) the threads
pause instead of corrupting a shard. With Syzygy files present, games are
adjudicated at under 6 pieces with the exact WDL result. A game whose random
opening leaves one side more than 400 cp ahead at the first search is
discarded (about 25%).

The dataset is on Hugging Face,
[ThomasGhione/hydray](https://huggingface.co/datasets/ThomasGhione/hydray);
[docker/README.md](docker/README.md) explains how to generate and upload it
with Docker.

### Training

The trainer is in `nnue/trainer/` (Rust, bullet-based), with Colab notebooks
for GPU runs; `colab_v12_threats.ipynb` holds the recipe of the current net.
`nnue/trainer/src/bin/sanity_deep.rs` is the reference reader for the
quantised layout: run it on any new net before swapping it in.

## Search

Iterative deepening over alpha-beta/PVS with aspiration windows, quiescence
search, null-move pruning, reverse futility pruning, ProbCut, singular
extensions, futility pruning, late move reductions and pruning, SEE and history
pruning, Syzygy WDL probes; killer, history, countermove, capture-history and
continuation-history move ordering; correction history (parameters derived
from Stockfish 18's, see Credits); draw handling; Lazy SMP (helper threads
share the transposition table, each with private heuristics).

## Project Layout

```txt
board/         board representation, FEN, move execution, legality, bitboards
engine/        engine runtime, evaluation seam, perft, time management
engine/search/ iterative deepening, alpha-beta/PVS, pruning, search constants
engine/sort/   move generation, move ordering, SEE
engine/syzygy/ Syzygy tablebase probing (Pyrrhic)
nnue/          NNUE net, accumulator, datagen, selftest, trainer
docker/        datagen image, Compose service, Hugging Face upload
tt/            Zobrist hashing and transposition table
uci/           UCI protocol interface
tests/         functional, performance, and benchmark programs
tuning/        SPRT, gauntlet, calibration and SPSA scripts
script/        benchmark and analysis helpers
```

## Credits

- The search techniques come from the
  [Chess Programming Wiki](https://www.chessprogramming.org) and the published
  literature on them.
- Stockfish is a calibration opponent in `tuning/` and is neither shipped nor
  linked. Its source was read for individual ideas, and a few UCI behaviours
  match it.
- The correction history is built on Stockfish 18's parameters: the table
  weights, update scales, fixed-point scale, limit and gates were carried over
  numerically from its `search.cpp` (`engine/search/search_constants.hpp`,
  `corrhist.hpp`). The weights, update scales and bonus rates have since been
  retuned with SPSA starting from those values; scale, limit and gates are
  still Stockfish's. Stockfish is GPL-3.0: only numeric constants were taken,
  no Stockfish code is included.
- `engine/syzygy/` is [Pyrrhic](https://github.com/AndyGrant/Pyrrhic), by Ronald
  de Man, Basil, Jon Dart and Andrew Grant, under its own MIT-style license.
- Nets are trained with [bullet](https://github.com/jw1912/bullet).
- `tests/ut.hpp` is [boost-ext/ut](https://github.com/boost-ext/ut).

## License

HydraY is free software: you can redistribute it and/or modify it under the
terms of the **GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.

Copyright (C) 2022-2026 Thomas Ghione, Andrea Vaccari, Daniele Ferretti,
Simone Tomasella, Alex Bonello (see [AUTHORS](AUTHORS)).

Relicensed from MIT to GPLv3+ with contributor consent in
[#59](https://github.com/ThomasGhione/HydraY/issues/59). Versions up to
`5.0.0` remain under the MIT license. Third-party components listed in
[Credits](#credits) and [AUTHORS](AUTHORS) retain their own licenses.
