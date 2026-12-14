// SPDX-License-Identifier: GPL-3.0-or-later
//
// HydraY - UCI chess engine
// Copyright (C) 2022-2026 Thomas Ghione, Andrea Vaccari, Daniele Ferretti,
//                         Simone Tomasella, Alex Bonello
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// HydraY NNUE: the deep net, (768x4kb_hm + threats -> 768)x2 -> pairwise -> 768 -> 16 -> 1,
// with material-count output buckets on BOTH layers after the feature transformer.
//
// THREAT INPUTS (../threats.rs): 63,554 more features, "piece a on s attacks
// piece v on t", summed into the same 768 accumulator. Their weights l0t are a
// matrix of their own: a clip of ±127/QA and a save in i8, so that the engine's
// accumulator still sees QA-scaled values. HYDRAY_L0T_FACTOR=pair adds a factoriser
// l0tf, one column per (attacker, victim) pair shared by every feature of the pair:
// a rare feature then starts from what its pair learns on all squares. The save
// folds it into l0t (and clamps the sum to the i8 range), so the file is unchanged.
//
// One hidden layer, not bullet's 16 -> 32 -> 1 example: the second layer costs
// little but was never validated on a net this size. Adapted from bullet
// examples/progression/4_multi_layer.rs, the sequel of 3_input_buckets.rs that
// trainer.rs comes from.
//
// Two choices come with the architecture and are not free:
//   1. CReLU on the feature transformer, with the pairwise product of its two
//      halves supplying the quadratic term and halving the width (768 -> 384 per
//      perspective), so l1's input is 768 and not 1536;
//   2. init_with_effective_input_size(32): fan-in 32 (the active features per
//      position), the right init for sparse inputs.
//
// OUTPUT BUCKETS: 16 by default, 8 for the control arm of the 16-bucket test.
// bullet's MaterialCount takes the count as a const generic, so it is read at
// COMPILE time from HYDRAY_OUTPUT_BUCKETS; cargo rebuilds when the variable
// changes, so EVERY cargo command of one run must pass the same value.
//
// QUANTISED FILE LAYOUT (little-endian, save_format order), OB = output buckets:
//
//   l0w  [4*768][768]   i16  QA=255   (factoriser folded in)
//   l0b  [768]          i16  QA=255
//   l1w  [OB][16][768]  i8   QB=64    (transposed: each bucket contiguous)
//   l1b  [OB][16]       f32
//   l2w  [OB][1][16]    f32           (transposed)
//   l2b  [OB]           f32
//   l0t  [63554][768]   i8   QA=255
//
//   OB = 16: 53,728,320 B (a multiple of 64: bullet adds no padding)
//   OB = 8:  53,628,960 B, padded to 53,628,992
//
// Only l0 and l1w are quantised; the 16 -> 1 tail stays float. sanity_deep.rs is
// the reference reader, and the C++ must agree with it byte for byte.
//
// Usage, stages included:
//   HYDRAY_OUTPUT_BUCKETS=16 cargo run -r --bin trainer_deep --features cuda --
//       <data.bin[,data2.bin...]> [superbatches] [net_id] [start_sb] [resume_ckpt]
//   Several data files are read as one stream, in order. A resumed run skips to
//   the sample where the previous stage stopped (bullet counts the batches
//   done, modulo the epoch), so stages train exactly like one uninterrupted run.
//   STAGE_END=<n> ends the current stage; it must sit right in front of cargo
//   (`env STAGE_END=40 cargo ...`), see trainer.rs.
//
// RECIPE: read from the environment at run time, so one build trains every arm of
// a recipe test. Each variable left unset keeps the recipe of the 4.2.0 net, and
// every stage of a run must see the same values (the notebook passes them).
//   HYDRAY_LR=step|cosine|steps
//                           step: x0.1 at superbatches/2 (default); cosine: down to
//                           HYDRAY_LR_FINAL at the last superbatch; steps: piecewise
//                           constant schedule read from HYDRAY_LR_STEPS
//   HYDRAY_LR_START         default 0.001
//   HYDRAY_LR_FINAL         cosine only, default HYDRAY_LR_START * 0.3^5 (bullet's examples)
//   HYDRAY_LR_STEPS         steps only, comma-separated `after_sb:lr` pairs in strictly
//                           increasing superbatch order (e.g. `60:0.0001,240:0.00003`)
//   HYDRAY_WARMUP           batches of LR warmup in superbatch 1 (bullet's lr::Warmup), default 0
//   HYDRAY_WDL              weight of the game result in the target, default 0.3
//   HYDRAY_EVAL_SCALE       sigmoid scale of the labels, default 400
//   HYDRAY_LOSS=mse|pow2.5  default mse
//   HYDRAY_L1B_INIT         initial l1 bias, default 0 (bullet zeroes it)
//   HYDRAY_FLOAT_CLIP       weight clip of the float tail l1b, l2w, l2b; default
//                           bullet's 1.98, which only the quantised layers need
//   HYDRAY_INIT_NET         start from this quantised net (same layout, or one
//                           without threats: l0t starts at zero) instead of
//                           random weights; the run checks it evaluates the same
//   HYDRAY_REVIVE=1         with HYDRAY_INIT_NET: re-initialise its dead l1 neurons
//                           (bias HYDRAY_L1B_INIT, default 0.1), see sanity_deep.rs
//   HYDRAY_QAT=1            quantisation-aware training: the forward computes what
//                           the quantised net computes, see QAT below
//   HYDRAY_L0T_FACTOR=none|pair  threat factoriser (default none, see THREAT INPUTS);
//                           meant for a run from scratch, the fine-tune starting
//                           from the folded net without it
//
// QAT: bullet's faux_quantise puts a value on the grid of step 1/q in the forward
// and passes the gradient through unchanged (straight-through). Four places, the
// four roundings of network_deep.hpp: l0's saved weight (l0w + l0f, which is what
// the save rounds), l0t and l0b to 1/QA, the pairwise product truncated to 1/QA (the
// engine's integer division, nudged by half a step of the float error margin),
// l1w to 1/QB. The tail stays float. Measured on antidead-160sb, 600k holdout
// positions, float checkpoint against the engine: l1w rounding 14.8 cp rms, l0
// 3.9, pairwise truncation 2.6 (nnue/tools/qatgap.cpp).

use std::sync::Arc;

use bullet_compiler::tensor::TValue;
use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{get_num_buckets, ChessBucketsMirrored, SparseInputType},
        outputs::MaterialCount,
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        Affine, InitSettings, ModelBuilder, Shape,
    },
    trainer::{
        save::SavedFormat,
        schedule::{lr, lr::LrScheduler, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{loader, ValueTrainerBuilder},
};

// The reference reader: it loads HYDRAY_INIT_NET and converts it to bullet's layout.
#[allow(dead_code)]
#[path = "sanity_deep.rs"]
mod sanity_deep;
use sanity_deep::threats;

// The width lives in sanity_deep.rs, the oracle; the engine's HIDDEN (network.hpp) must match.
const HIDDEN_SIZE: usize = sanity_deep::HIDDEN;
// Width of the hidden layer; the forward's cost scales linearly with it.
const L1_SIZE: usize = 16;
const OUTPUT_BUCKETS: usize = match option_env!("HYDRAY_OUTPUT_BUCKETS") {
    None => 16,
    Some(s) => match s.as_bytes() {
        b"16" => 16,
        b"8" => 8,
        _ => panic!("HYDRAY_OUTPUT_BUCKETS must be 8 or 16"),
    },
};
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;

// Keep in sync with nnue/network.hpp KING_BUCKET_MAP and sanity.rs.
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];
const INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);
const PIECE_INPUTS: usize = 768 * INPUT_BUCKETS;

// The piece features of ChessBucketsMirrored, then the threat features from
// PIECE_INPUTS on. bullet takes the features of the two perspectives in pairs:
// their threat counts are always equal (a pair of pieces that attack each other
// is one feature in each perspective, if not always the same one).
#[derive(Clone)]
struct Inputs {
    pieces: ChessBucketsMirrored,
    // HYDRAY_L0T_FACTOR=pair: the pair of every threat feature; each active threat
    // also activates its pair's input, one of threats::PAIRS after the threats.
    pairs: Option<Arc<Vec<u16>>>,
}

impl Inputs {
    fn new(pairs: Option<Arc<Vec<u16>>>) -> Self {
        Self { pieces: ChessBucketsMirrored::new(BUCKET_LAYOUT), pairs }
    }
}

impl SparseInputType for Inputs {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        PIECE_INPUTS + threats::FEATURES + if self.pairs.is_some() { threats::PAIRS } else { 0 }
    }

    fn max_active(&self) -> usize {
        32 + threats::MAX_ACTIVE * if self.pairs.is_some() { 2 } else { 1 }
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        self.pieces.map_features(pos, &mut f);
        let mut lists = [[0usize; threats::MAX_ACTIVE]; 2];
        let mut counts = [0usize; 2];
        // The record is stored from the side to move, the opponent's king already in
        // the opponent's own view.
        for (i, stm) in [true, false].into_iter().enumerate() {
            let ksq = if stm { pos.our_ksq() } else { pos.opp_ksq() };
            let to_view = if stm { 0 } else { 56 } ^ if ksq % 8 > 3 { 7 } else { 0 };
            let mut board = [threats::NONE; 64];
            let mut occ = 0u64;
            for (piece, sq) in pos.into_iter() {
                let sq = usize::from(sq) ^ to_view;
                board[sq] = (usize::from((piece & 8 != 0) == stm) * 6 + usize::from(piece & 7)) as u8;
                occ |= 1 << sq;
            }
            threats::map(&board, occ, |feature| {
                lists[i][counts[i]] = feature;
                counts[i] += 1;
            });
        }
        assert_eq!(counts[0], counts[1], "threat counts differ between the perspectives");
        for k in 0..counts[0] {
            f(PIECE_INPUTS + lists[0][k], PIECE_INPUTS + lists[1][k]);
        }
        if let Some(pairs) = &self.pairs {
            let base = PIECE_INPUTS + threats::FEATURES;
            for k in 0..counts[0] {
                f(base + usize::from(pairs[lists[0][k]]), base + usize::from(pairs[lists[1][k]]));
            }
        }
    }

    fn shorthand(&self) -> String {
        format!("{}+threats{}", self.pieces.shorthand(), if self.pairs.is_some() { "+pairs" } else { "" })
    }

    fn description(&self) -> String {
        "King bucketed, mirrored piece inputs with threat inputs".to_string()
    }
}

const SANITY_FENS: [(&str, &str); 5] = [
    ("startpos (w)", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"),
    ("startpos (b)", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b - - 0 1"),
    ("stm up a queen (w)", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"),
    ("stm down a queen (w)", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w - - 0 1"),
    ("middlegame ~24 pieces (w)", "r1bq1rk1/pp3ppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 1"),
];

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name}={v} does not parse")),
        Err(_) => default,
    }
}

/// Piecewise-constant LR schedule switching after each `(after_sb, lr)` boundary.
#[derive(Clone, Debug)]
struct MultiStepLR {
    start: f32,
    drops: Vec<(usize, f32)>,
}

impl MultiStepLR {
    fn parse(start: f32, spec: &str) -> Self {
        let trimmed = spec.trim();
        assert!(!trimmed.is_empty(), "HYDRAY_LR=steps requires HYDRAY_LR_STEPS=sb:lr,...");
        let mut drops = Vec::new();
        let mut prev_sb = 0usize;
        for part in trimmed.split(',') {
            let (sb_str, lr_str) = part
                .trim()
                .split_once(':')
                .unwrap_or_else(|| panic!("HYDRAY_LR_STEPS entry '{part}' must be sb:lr"));
            let sb: usize = sb_str
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("HYDRAY_LR_STEPS invalid superbatch '{sb_str}'"));
            let val: f32 = lr_str
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("HYDRAY_LR_STEPS invalid lr '{lr_str}'"));
            assert!(sb > prev_sb, "HYDRAY_LR_STEPS boundaries must strictly increase (> {prev_sb}, got {sb})");
            assert!(val.is_finite() && val > 0.0, "HYDRAY_LR_STEPS lr must be positive and finite (got {val})");
            drops.push((sb, val));
            prev_sb = sb;
        }
        Self { start, drops }
    }
}

impl LrScheduler for MultiStepLR {
    fn lr(&self, _batch: usize, superbatch: usize) -> f32 {
        let mut current = self.start;
        for &(after_sb, val) in &self.drops {
            if superbatch > after_sb {
                current = val;
            }
        }
        current
    }

    fn colourful(&self) -> String {
        let mut desc = format!("start {}", self.start);
        for &(after_sb, val) in &self.drops {
            desc.push_str(&format!(", after sb {after_sb} -> {val}"));
        }
        desc
    }
}

// Both Step and Cosine delegate to bullet; MultiStep supports asymmetric phases.
#[derive(Clone, Debug)]
enum Lr {
    Step(lr::StepLR),
    Cosine(lr::CosineDecayLR),
    MultiStep(MultiStepLR),
}

impl LrScheduler for Lr {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        match self {
            Lr::Step(s) => s.lr(batch, superbatch),
            Lr::Cosine(c) => c.lr(batch, superbatch),
            Lr::MultiStep(m) => m.lr(batch, superbatch),
        }
    }

    fn colourful(&self) -> String {
        match self {
            Lr::Step(s) => s.colourful(),
            Lr::Cosine(c) => c.colourful(),
            Lr::MultiStep(m) => m.colourful(),
        }
    }
}

// bullet's new_affine, with the initial values given.
fn affine<'a>(b: &'a ModelBuilder, id: &str, inputs: usize, outputs: usize, w: InitSettings, bias: InitSettings) -> Affine<'a> {
    Affine { weights: b.new_weights(format!("{id}w"), (outputs, inputs), w), bias: b.new_weights(format!("{id}b"), (outputs, 1), bias) }
}

fn custom(values: &[f32]) -> InitSettings {
    InitSettings::Custom(TValue::F32(values.to_vec()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "../data/hydray_16M_interleaved.bin".to_string());
    let superbatches: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let net_id = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "hydray-deep-shakedown".to_string());
    let start_superbatch: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let resume_from = args.get(5).cloned();
    let stage_end: usize = std::env::var("STAGE_END")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(superbatches);
    // The notebook checks this line against the arm it means to train.
    println!("trainer_deep: 768x{INPUT_BUCKETS}hm + threats -> {HIDDEN_SIZE} -> {L1_SIZE} -> 1, {OUTPUT_BUCKETS} output buckets");

    let lr_kind: String = env_or("HYDRAY_LR", "step".to_string());
    let lr_start: f32 = env_or("HYDRAY_LR_START", 0.001);
    let lr_final: f32 = env_or("HYDRAY_LR_FINAL", lr_start * 0.3f32.powi(5));
    let lr_steps: String = env_or("HYDRAY_LR_STEPS", String::new());
    let warmup: usize = env_or("HYDRAY_WARMUP", 0);
    let wdl_weight: f32 = env_or("HYDRAY_WDL", 0.3);
    let eval_scale: f32 = env_or("HYDRAY_EVAL_SCALE", SCALE as f32);
    let loss: String = env_or("HYDRAY_LOSS", "mse".to_string());
    let float_clip: f32 = env_or("HYDRAY_FLOAT_CLIP", AdamWParams::default().max_weight);
    let init_net: String = env_or("HYDRAY_INIT_NET", String::new());
    let revive = env_or("HYDRAY_REVIVE", 0) != 0;
    let l1b_init: f32 = env_or("HYDRAY_L1B_INIT", if revive { 0.1 } else { 0.0 });
    let qat = env_or("HYDRAY_QAT", 0) != 0;
    let l0t_factor: String = env_or("HYDRAY_L0T_FACTOR", "none".to_string());
    let factor = match l0t_factor.as_str() {
        "none" => false,
        "pair" => true,
        other => panic!("HYDRAY_L0T_FACTOR={other}: none or pair"),
    };
    assert!(!(factor && qat), "HYDRAY_L0T_FACTOR=pair is for runs from scratch: the QAT fine-tune starts from the folded net");
    let feature_pairs = factor.then(|| Arc::new(threats::feature_pairs()));
    assert!(!revive || !init_net.is_empty(), "HYDRAY_REVIVE needs HYDRAY_INIT_NET");
    let lr_scheduler = match lr_kind.as_str() {
        "step" => {
            assert!(lr_steps.is_empty(), "HYDRAY_LR_STEPS requires HYDRAY_LR=steps");
            Lr::Step(lr::StepLR { start: lr_start, gamma: 0.1, step: (superbatches / 2).max(1) })
        }
        "cosine" => {
            assert!(lr_steps.is_empty(), "HYDRAY_LR_STEPS requires HYDRAY_LR=steps");
            Lr::Cosine(lr::CosineDecayLR { initial_lr: lr_start, final_lr: lr_final, final_superbatch: superbatches })
        }
        "steps" => Lr::MultiStep(MultiStepLR::parse(lr_start, &lr_steps)),
        other => panic!("HYDRAY_LR={other}: step, cosine or steps"),
    };
    let pow25 = match loss.as_str() {
        "mse" => false,
        "pow2.5" => true,
        other => panic!("HYDRAY_LOSS={other}: mse or pow2.5"),
    };
    // One line with the whole recipe: the notebook checks it against the arm.
    println!(
        "recipe: lr {lr_kind} {lr_start} (final {lr_final}), lr_steps '{lr_steps}', warmup {warmup}, wdl {wdl_weight}, \
         eval_scale {eval_scale}, loss {loss}, l1b_init {l1b_init}, float_clip {float_clip}, init_net '{init_net}', \
         revive {revive}, qat {qat}, l0t_factor {l0t_factor}"
    );

    let init = (!init_net.is_empty()).then(|| {
        let net = sanity_deep::load(&init_net);
        assert_eq!(net.ob, OUTPUT_BUCKETS, "{init_net}: {} output buckets, this build has {OUTPUT_BUCKETS}", net.ob);
        let b = sanity_deep::to_bullet(&net, revive.then_some(l1b_init));
        println!("init net {init_net}: {} dead l1 neurons revived, {} l0 values past the ±0.99 clip", b.revived, b.clipped);
        b
    });

    // The saved l0t is l0t + its pair's column of l0tf, clamped to what i8 holds at QA.
    let l0t_format = if factor {
        let pairs = feature_pairs.clone().unwrap();
        SavedFormat::id("l0t").transform(move |store, mut weights| {
            let pair_cols = store.get("l0tf").values.f32();
            let limit = f32::from(i8::MAX) / f32::from(QA);
            let mut clamped = 0usize;
            for (feature, &pair) in pairs.iter().enumerate() {
                let col = &pair_cols[usize::from(pair) * HIDDEN_SIZE..][..HIDDEN_SIZE];
                for (w, &f) in weights[feature * HIDDEN_SIZE..][..HIDDEN_SIZE].iter_mut().zip(col) {
                    *w += f;
                    if w.abs() > limit {
                        *w = w.clamp(-limit, limit);
                        clamped += 1;
                    }
                }
            }
            println!("l0t + l0tf: {clamped} weights clamped to the i8 range");
            weights
        })
    } else {
        SavedFormat::id("l0t")
    };

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Inputs::new(feature_pairs.clone()))
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // i8 at QB=64: bullet FAILS on a weight that does not fit (it does
            // not truncate silently), so a wrong scale shows up at save time.
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(QB),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            l0t_format.round().quantise::<i8>(QA),
        ])
        .loss_fn(if pow25 {
            |output, target| output.sigmoid().power_error(target, 2.5)
        } else {
            |output, target| output.sigmoid().squared_error(target)
        })
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // Same weights, names and order as bullet's new_affine: unset knobs give
            // the same initial net as before.
            let l0f_init = init.as_ref().map_or(InitSettings::Zeroed, |n| custom(&n.l0f));
            let l0f = builder.new_weights("l0f", Shape::new(HIDDEN_SIZE, 768), l0f_init);
            let mut l0 = match &init {
                Some(n) => affine(builder, "l0", PIECE_INPUTS, HIDDEN_SIZE, custom(&n.l0w), custom(&n.l0b)),
                None => {
                    let l0 = builder.new_affine("l0", PIECE_INPUTS, HIDDEN_SIZE);
                    l0.init_with_effective_input_size(32);
                    l0
                }
            };
            let l0t_init = init.as_ref().map_or(InitSettings::Zeroed, |n| custom(&n.l0t));
            let mut l0t = builder.new_weights("l0t", Shape::new(HIDDEN_SIZE, threats::FEATURES), l0t_init);
            l0.weights = l0.weights + l0f.repeat(INPUT_BUCKETS);
            let (qa, qb) = (QA as f32, QB as f32);
            if qat {
                l0.weights = l0.weights.faux_quantise(qa, true);
                l0.bias = l0.bias.faux_quantise(qa, true);
                l0t = l0t.faux_quantise(qa, true);
            }
            // The threat columns after the piece columns: bullet keeps a matrix
            // column-major, so that is the two buffers end to end.
            let mut columns = l0.weights
                .reshape((HIDDEN_SIZE * PIECE_INPUTS, 1))
                .concat(l0t.reshape((HIDDEN_SIZE * threats::FEATURES, 1)));
            // The pair columns last, as the inputs number them. Not quantised in the
            // forward: the factoriser is for runs from scratch, QAT fine-tunes without it.
            if factor {
                let l0tf = builder.new_weights("l0tf", Shape::new(HIDDEN_SIZE, threats::PAIRS), InitSettings::Zeroed);
                columns = columns.concat(l0tf.reshape((HIDDEN_SIZE * threats::PAIRS, 1)));
            }
            let inputs = PIECE_INPUTS + threats::FEATURES + if factor { threats::PAIRS } else { 0 };
            l0.weights = columns.reshape((HIDDEN_SIZE, inputs));

            // l1's inputs are all >= 0, so with a zero bias a neuron can fall below
            // zero for every input and never fire again: HYDRAY_L1B_INIT.
            let (l1w_init, l1_bias) = match &init {
                Some(n) => (custom(&n.l1w), custom(&n.l1b)),
                None => (
                    InitSettings::Normal { mean: 0.0, stdev: (2.0 / HIDDEN_SIZE as f32).sqrt() },
                    if l1b_init == 0.0 { InitSettings::Zeroed } else { custom(&[l1b_init; OUTPUT_BUCKETS * L1_SIZE]) },
                ),
            };
            let mut l1 = affine(builder, "l1", HIDDEN_SIZE, OUTPUT_BUCKETS * L1_SIZE, l1w_init, l1_bias);
            if qat {
                l1.weights = l1.weights.faux_quantise(qb, true);
            }
            let l2 = match &init {
                Some(n) => affine(builder, "l2", L1_SIZE, OUTPUT_BUCKETS, custom(&n.l2w), custom(&n.l2b)),
                None => builder.new_affine("l2", L1_SIZE, OUTPUT_BUCKETS),
            };

            // Pairwise: CReLU on the two halves of the feature transformer, then
            // their product. A fast form of `.crelu().pairwise_mul()`.
            // Under QAT the product is truncated to 1/QA, as the engine's integer
            // division; the nudge keeps float error from truncating a whole value
            // one step low (sanity_deep.rs, PAIRWISE_NUDGE).
            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let pairwise = |input| {
                let p = ft(input, 0, HIDDEN_SIZE / 2) * ft(input, HIDDEN_SIZE / 2, HIDDEN_SIZE);
                if qat { (p + sanity_deep::PAIRWISE_NUDGE).faux_quantise(qa, false) } else { p }
            };
            let stm_hidden = pairwise(stm_inputs);
            let ntm_hidden = pairwise(ntm_inputs);

            // l1 computes every bucket's outputs and select keeps one: its cost
            // grows with OUTPUT_BUCKETS.
            let hl1 = stm_hidden.concat(ntm_hidden);
            let hl2 = l1.forward(hl1).select(output_buckets).screlu();
            l2.forward(hl2).select(output_buckets)
        });

    // The SAVED l0 weight is l0w + l0f: clipping both to ±0.99 keeps the sum in
    // the ±1.98 that is i16-safe at QA=255.
    let stricter = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", stricter);
    trainer.optimiser.set_params_for_weight("l0f", stricter);
    let threat_clip = f32::from(i8::MAX) / f32::from(QA);
    trainer.optimiser.set_params_for_weight("l0t", AdamWParams { max_weight: threat_clip, min_weight: -threat_clip, ..Default::default() });
    if factor {
        trainer.optimiser.set_params_for_weight("l0tf", AdamWParams { max_weight: threat_clip, min_weight: -threat_clip, ..Default::default() });
    }
    let float_tail = AdamWParams { max_weight: float_clip, min_weight: -float_clip, ..Default::default() };
    for id in ["l1b", "l2w", "l2b"] {
        trainer.optimiser.set_params_for_weight(id, float_tail);
    }

    let last_quantised = format!("checkpoints/{net_id}-{stage_end}/quantised.bin");
    let schedule = TrainingSchedule {
        net_id,
        eval_scale,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch,
            end_superbatch: stage_end,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_weight },
        lr_scheduler: lr::Warmup { inner: lr_scheduler, warmup_batches: warmup },
        save_rate: superbatches.clamp(1, 10),
    };

    let settings = LocalSettings {
        // Finding the threats makes preparing a batch CPU work worth spreading.
        threads: std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 8)),
        test_set: None, // not implemented by bullet at the pinned rev: see trainer.rs
        output_directory: "checkpoints",
        batch_queue_size: 64,
    };

    let data_paths: Vec<&str> = data_path.split(',').collect();
    let data_loader = loader::DirectSequentialDataLoader::new(&data_paths);

    if let Some(ckpt) = &resume_from {
        println!("resuming from {ckpt} at superbatch {start_superbatch}");
        trainer.load_from_checkpoint(ckpt);
    } else if let Some(n) = &init {
        // Against the float forward over the same weights (under QAT, the same
        // roundings): a wrong layout misses by hundreds of centipawns, summation
        // order by far less than one.
        for (label, fen) in SANITY_FENS {
            let ours = trainer.eval(fen) * SCALE as f32;
            let reference = sanity_deep::evaluate_bullet(n, fen, qat);
            println!("init check {label}: bullet {ours:.1} cp, reference {reference:.1} cp");
            assert!((ours - reference).abs() < 1.0, "the starting net does not evaluate like {init_net}");
        }
    }

    trainer.run(&schedule, &settings, &data_loader);

    println!("=== sanity evals (stm-relative) ===");
    for (label, fen) in SANITY_FENS {
        println!("{label}: {}", trainer.eval(fen));
    }
    // The saved l0t folds l0tf in: the quantised file must evaluate like the model,
    // up to quantisation (tens of cp at most); a layout error misses by hundreds.
    if factor && std::path::Path::new(&last_quantised).exists() {
        let saved = sanity_deep::load(&last_quantised);
        for (label, fen) in SANITY_FENS {
            let ours = trainer.eval(fen) * SCALE as f32;
            println!("fold check {label}: bullet {ours:.1} cp, saved net {} cp", sanity_deep::evaluate(&saved, fen));
        }
    }
}

// The inputs bullet trains on must be the oracle's: cargo test --features train --bin trainer_deep
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_match_the_oracle() {
        let extra = [
            "r2q1rk1/pp1nbppp/2p1pn2/3p4/2PP1B2/2N1PN2/PP3PPP/R2QKB1R b KQ - 0 1",
            "8/5k2/3p4/2pPp3/2P1P3/5K2/8/8 b - - 0 1",
            "4r1k1/1q3ppp/8/3Q4/8/6P1/5PKP/4R3 w - - 0 1",
            "2kr3r/ppp2ppp/2n5/2b1q3/4n3/2N2N2/PPPBQPPP/R3K2R w KQ - 0 1",
        ];
        for fen in SANITY_FENS.iter().map(|(_, fen)| *fen).chain(extra) {
            let pos: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            let (mut stm, mut ntm) = (Vec::new(), Vec::new());
            Inputs::new(None).map_features(&pos, |s, n| {
                stm.push(s);
                ntm.push(n);
            });
            let (mut us, mut them, _) = sanity_deep::features(OUTPUT_BUCKETS, fen);
            let (us_threats, them_threats) = sanity_deep::threat_features(fen);
            us.extend(us_threats.iter().map(|f| PIECE_INPUTS + f));
            them.extend(them_threats.iter().map(|f| PIECE_INPUTS + f));
            for list in [&mut stm, &mut ntm, &mut us, &mut them] {
                list.sort_unstable();
            }
            assert!(us_threats.len() > 4, "{fen}: too few threats to test anything");
            assert_eq!((stm, ntm), (us, them), "{fen}");
        }
    }

    #[test]
    fn multistep_lr_schedule_boundaries_and_display() {
        let s = MultiStepLR::parse(0.001, "60:0.0001,240:0.00003");
        assert_eq!(s.lr(0, 1), 0.001);
        assert_eq!(s.lr(6103, 60), 0.001);
        assert_eq!(s.lr(0, 61), 0.0001);
        assert_eq!(s.lr(0, 240), 0.0001);
        assert_eq!(s.lr(0, 241), 0.00003);
        assert_eq!(s.lr(0, 320), 0.00003);
        // Check decimal formatting used by the notebook's recipe-line assertion.
        assert_eq!(format!("{}", "0.00005".parse::<f32>().unwrap()), "0.00005");
        assert_eq!(format!("{}", "0.0000025".parse::<f32>().unwrap()), "0.0000025");
    }

    #[test]
    fn feature_pairs_follow_the_index() {
        let pairs = threats::feature_pairs();
        let mut pair = 0u16;
        for a in 0..12 {
            for v in 0..12 {
                if !threats::pair_is_feature(a, v) {
                    continue;
                }
                let mut seen = 0;
                for from in 0..64 {
                    for to in 0..64 {
                        if let Some(i) = threats::index(a, from, v, to) {
                            // A pawn never stands on a back rank: no feature there.
                            let pawn_on_back_rank = v % 6 == 0 && (to / 8 == 0 || to / 8 == 7);
                            if threats::attacks(a, from, 0) & (1u64 << to) != 0 && !pawn_on_back_rank {
                                assert_eq!(pairs[i], pair, "a {a} v {v} from {from} to {to}");
                                seen += 1;
                            }
                        }
                    }
                }
                assert_eq!(seen, pairs.iter().filter(|&&p| p == pair).count(), "a {a} v {v}");
                pair += 1;
            }
        }
        assert_eq!(usize::from(pair), threats::PAIRS);
    }

    #[test]
    #[should_panic(expected = "strictly increase")]
    fn multistep_lr_rejects_non_increasing_boundaries() {
        MultiStepLR::parse(0.001, "80:0.0001,80:0.00003");
    }
}
