# HydraY tuning and strength testing

Scripts to answer two questions: is a change stronger than the last build
(SPRT), and how strong is the engine overall (gauntlet, calibration). SPSA
tunes the search constants. Commands below run from the repository root
unless they `cd tuning`. Needs `fastchess` (or `cutechess-cli`), `ordo`, and
`matplotlib` for the live plots.

## SPRT (is the change really stronger?)

`tuning/run_sprt.sh` plays the current build against a frozen baseline under a
time control and runs a sequential test (SPRT) that stops as soon as the change
is accepted (H1) or rejected (H0). Search changes must be tested under a time
control, never at fixed depth.

```sh
make prod && ./tuning/run_sprt.sh --snapshot   # freeze baseline BEFORE editing
# ...make your change...
make prod && ./tuning/run_sprt.sh              # new vs baseline
```

The backend is **fastchess** when it is on your PATH (pentanomial model, needs
fewer games for the same decision); it falls back to `cutechess-cli`. Force one
with `SPRT_BACKEND=fastchess|cutechess`.

Env knobs (defaults): `TC=4+0.04`, `ELO0=0 ELO1=5` (gain test; use
`ELO0=-3 ELO1=3` to prove a cleanup is not a regression), `CONCURRENCY`,
`HASH`, `THREADS`. To test a candidate net without rebuilding:
`NEW_OPTS="EvalFile=/abs/candidate.nnue" ./tuning/run_sprt.sh`.

Watch a running test live (the SPRT verdict comes from fastchess itself; ordo
just shows Elo and error bars from the PGN):

```sh
watch -n 5 'ordo -q -s 1000 -J -p "$(ls -t tuning/sprt_*.pgn | head -1)"'
```

Or in a window that redraws every minute (needs matplotlib): Elo per game with
its 95% band, the pentanomial, LOS, the LLR against the SPRT bounds and the
expected end. Without a pgn it takes the newest one in the current directory.

```sh
./tuning/match_watch.py tuning/sprt_20261030_152225.pgn
```

## Gauntlet and calibration (absolute Elo)

`tuning/runfastchess.sh` answers "how strong are we overall?" instead of
"better than the last baseline?". The current build plays fixed opponents with
[fastchess](https://github.com/Disservin/fastchess), then
[ordo](https://github.com/michiguel/Ordo) turns the PGN into ratings with the
opponents pinned at known Elo values. Both must be on your PATH (the scripts
also look in `~/.local/bin`). It does not rebuild `./chess`: run `make prod`
first. Relative paths given to it are relative to `tuning/`.

```sh
make prod && ./tuning/runfastchess.sh            # Stockfish calibration, default levels
./tuning/runfastchess.sh --tag 2.0.0 --tag 2.1.0 --tag 3.0.0 --tag 3.1.0 \
                         --anchor HydraY_2.0.0=3000   # old releases
./tuning/runfastchess.sh --sf-levels ../stockfish/stockfish-18:3000,3190 \
                         --opponent ../stockfish/stockfish-11 --anchor stockfish-11=-
S=../stockfish; ./tuning/runfastchess.sh --engine <binary> --tc 10+0.1 --rounds 250 \
    --opponent $S/stockfish-11 --anchor stockfish-11=3491 \
    --opponent $S/stockfish-12 --anchor stockfish-12=3542 \
    --opponent $S/stockfish-16 --anchor stockfish-16=3617   # CCRL-anchored gauntlet
./tuning/elo_watch.sh --loop                     # live dashboard, another terminal
./tuning/match_watch.py tuning/<run>.pgn --anchor stockfish-11=3350   # live plot
```

- **Stockfish calibration** (`--sf-levels PATH:ELO,...`): one opponent per
  level, Stockfish limited with `UCI_LimitStrength`/`UCI_Elo` and pinned at
  that level, so the result is on the Stockfish UCI_Elo scale (not CCRL). The
  binary needs `UCI_Elo` (Stockfish 11+). With no opponents at all it runs
  `../stockfish/stockfish-18:2800,3000,3190` when that binary exists, otherwise
  every UCI engine in `tuning/`.
- **Old releases** (`--tag TAG`): built once from `git archive` (the checkout
  is never touched) and cached in `tuning/.refs/`. Pre-2.0.0 tags are
  saturated (the current engine scores near 100% against them) and tag 1.1.0
  and older ignore the clock; every engine gets a clock check before the games.
- **CCRL anchors**: full-strength Stockfish pinned at its CCRL 40/15 1-CPU
  rating (list of 2026-12-11: SF11 3491, SF12 3542, SF16 3617). The top of
  that list is compressed, so the estimate is only as good as the anchors
  around it; 10+0.1 on one VNNI core is not the CCRL hardware or time control.
- **Any engine** (`--opponent PATH`), with `--name` and per-engine UCI options
  (`--opt NAME=VALUE`, e.g. two nets on one binary with `EvalFile`).
- **Anchors**: `--anchor NAME=ELO` pins an opponent, `--anchor NAME=-` leaves
  it free (rated through the games). ordo pins all anchors together, so their
  differences enter the estimate. `--extra-pgn` adds games from other runs,
  e.g. the opponents playing each other.

Cores and hash are picked automatically: one thread per physical core and, on
a hybrid CPU, the largest group below the fastest one (the fastest stays free
for the system, fastchess and ordo); `--show-cpus` shows the choice. Resign is
two-sided by default: HydraY's eval scale is 2.3-3.2x Stockfish's, so the
one-sided rule cuts its losses short and lets its wins run long.

At the end, Ctrl+C included, `elo_watch.sh --save` writes the ratings, head to
head and anchors next to the PGN (`*_ratings.txt`, `*_h2h.txt`,
`*_anchors.txt`) and checks that every anchor came out exactly at its value.
The dashboard also shows, per opponent, the implied Elo (anchor plus our Elo
against that opponent alone): if it differs a lot between opponents, the
anchors are not consistent. `--help` on either script lists every option.

`match_watch.py` draws a gauntlet the same way: every engine on one rating
scale fixed by `--anchor NAME=ELO` (by default the first opponent at 0), with
its 95% band, a ladder and the standings, each engine's row against ours.


## Search-Constant Tuning

HydraY tunes search constants with SPSA, as Fishtest and OpenBench do:
`tuning/spsa.py` plays game pairs between theta+delta and theta-delta with
`fastchess` and moves theta along the perturbation by the score difference.
The constants are set through the engine's tuning spins, so build first with
`make prod` (release builds do not offer them).

```txt
tuning/spsa.py             SPSA tuner
tuning/spsa_watch.py       live plot of a running SPSA
tuning/groups/*.json       parameter groups (search_corrhist, search_evalmargins, ...)
tuning/run_sprt.sh         SPRT of the tuned values against a frozen baseline
```

A group lists its parameters under `parameter_ranges`, in either form:

```json
"CORR_WEIGHT_PAWN": "Integer(4000, 20000)",
"CORR_WEIGHT_PAWN": {"start": 10347, "min": 4000, "max": 20000, "c_end": 800, "r_end": 0.002}
```

`Integer(min, max)` starts from the engine's default, with `c_end` a
twentieth of the range and `r_end` 0.002. Run a group:

```sh
cd tuning
./spsa.py search_corrhist                       # 1500 iterations x 16 games, 8+0.08
./spsa.py search_corrhist --iterations 3000 --pairs 8 --tc 8+0.08 --concurrency 11
```

Games run at 1 thread and 64 MB, from `books/openings.pgn`, with as many
parallel games as physical cores minus one. Theta and the iteration are
saved to `spsa_<group>_state.json` after every iteration: stop with `Ctrl+C`
and rerun the same command to resume. To start over, move the state file
away.

SPSA suits numeric constants. Switches and small depth limits, where a step
of 1 changes behaviour, are decided with an SPRT each.

### Reading SPSA results

`spsa_<group>.log` has one line per iteration: the score of theta+ against
theta- and theta after the update. The score is not an Elo gain, since
theta+ and theta- move in a random direction each time; what matters is
where theta drifts. `./spsa_watch.py <group>` plots it in a window that
redraws every minute: one panel per parameter, the start with a band of
+-c_end/2 around it, the drift in units of `c_end`, and the expected end
from the last 50 iterations. To apply the result, freeze the current build as the
baseline, write the final theta, rounded, into
`engine/search/search_constants.hpp`, rebuild and run an SPRT:

```sh
./tuning/run_sprt.sh --snapshot                 # before changing the constants
make prod
TC=8+0.08 MAXGAMES=8000 ./tuning/run_sprt.sh
```
