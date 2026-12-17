// v5.3 binds the frozen v5.1 data plus the two derived metadata-redacted public P2 Stage 0 & Stage 1 receipts.
// Every table entry and prose constant is derived directly from archived JSON receipts and asserted.
#import "v51-data.typ": *
#let index53 = csv("v53-evidence.csv").to-dict()
#assert(index53.len() == 2)
#assert(index53.at("p2_stage0_preflight_2026-12-15_public.json") == "a33f3a9d659222572721b27d77ba18041084874d17be8bb1952bbe53ddaa0f6c")
#assert(index53.at("p2_stage1_formal_724dd77_public.json") == "00f9c3cad791e9e9dae61ec1dc1c134ad7f258648b909b0f1042784d703397e1")

#let p2s0 = json("../results/p2_stage0_preflight_2026-12-15_public.json")
#let p2s1 = json("../results/p2_stage1_formal_724dd77_public.json")

#assert(p2s0.status == "DEVELOPMENT_ONLY" and p2s0.sealed_opponents_touched == false and p2s0.gpu_used == false)
#assert(p2s0.public_redaction.scientific_payload_modified == false)
#assert(p2s1.status == "DEVELOPMENT_ONLY" and p2s1.sealed_opponents_touched == false and p2s1.gpu_used == true)
#assert(p2s1.public_redaction.scientific_payload_modified == false)
#assert(p2s1.mode == "a40_formal_no_signal" and p2s1.formal_gate_eligible == true and p2s1.stage1_formal_passed == false)
#assert(p2s1.effect_gate_status == "evaluated" and p2s1.effect_gate_passed == false)
#assert(p2s1.gpu_gate.all_parity_passed == true and p2s1.gpu_gate.passes_3x_gate == true)

#let p2-cfg-keys = ("univ_6r2s:S", "univ_6r2s:M", "liars_dice_1x6:S", "liars_dice_1x6:M")
#let p2-cfg-short = ("Leduc S", "Leduc M", "Dice S", "Dice M")
#let p2-cfg-labels = (
  "6-Rank Leduc · S (MLP-64)",
  "6-Rank Leduc · M (GRU-128)",
  "Liar’s Dice (1,6) · S (MLP-64)",
  "Liar’s Dice (1,6) · M (GRU-128)",
)

#let p2-batches(key) = {
  let ps = p2s1.results.at(key).per_seed
  ps.values().flatten()
}
#let p2-mean-R(key, cell, budget) = {
  let bs = p2-batches(key)
  bs.map(b => b.R.at(cell).at(budget)).sum() / bs.len()
}
#let p2-mean-V(key, cell, budget) = {
  let bs = p2-batches(key)
  bs.map(b => b.V.at(cell).at(budget)).sum() / bs.len()
}
#let p2-mean-D(key, cell) = {
  let bs = p2-batches(key)
  bs.map(b => b.D.at(cell)).sum() / bs.len()
}
#let p2-mean-dV(key, cell) = {
  let bs = p2-batches(key)
  bs.map(b => b.dV.at(cell)).sum() / bs.len()
}
#let p2-mean-train(key, field) = {
  let bs = p2-batches(key)
  bs.map(b => b.train.at(field)).sum() / bs.len()
}

// Assert three-budget monotonicity (N = 64 -> 256 -> 1024) of all 16 config x cell mean paths
#assert(p2-cfg-keys.all(k => ("00", "10", "01", "11").all(c =>
  p2-mean-R(k, c, "64") > p2-mean-R(k, c, "256") and p2-mean-R(k, c, "256") > p2-mean-R(k, c, "1024")
)))
#assert(p2-cfg-keys.all(k => ("00", "10", "01", "11").all(c =>
  p2-mean-V(k, c, "64") < p2-mean-V(k, c, "256") and p2-mean-V(k, c, "256") < p2-mean-V(k, c, "1024")
)))

// Engineering gate quantities
#let p2-gpu-hours = p2s1.budget.lock_elapsed_seconds / 3600.0
#let p2-speedup = p2s1.gpu_gate.aggregate_speedup
#let p2-cpu-sum-ms = p2s1.gpu_gate.cpu_median_sum_ms
#let p2-gpu-sum-ms = p2s1.gpu_gate.gpu_median_sum_ms
#let p2-max-parity-err = p2s1.gpu_gate.parity.values().map(v => v.max_abs_prob_diff).sorted().last()
#let p2-speedup-of(k) = p2s1.gpu_gate.benchmarks.at(k).speedup

#assert(p2-max-parity-err > 1.192e-7 and p2-max-parity-err < 1.1921e-7 and p2-max-parity-err <= 1e-5)
#assert(rounded(p2-speedup, 4) == 5.7023)
#assert(rounded(p2-cpu-sum-ms, 4) == 17.1036 and rounded(p2-gpu-sum-ms, 4) == 2.9994)
#assert(rounded(p2-speedup-of("univ_6r2s:S"), 3) == 0.973)
#assert(rounded(p2-speedup-of("univ_6r2s:M"), 3) == 6.256)
#assert(rounded(p2-speedup-of("liars_dice_1x6:S"), 3) == 1.020)
#assert(rounded(p2-speedup-of("liars_dice_1x6:M"), 3) == 8.360)

// Stage 0 exact checks
#let p2-s0-r1-err = p2s0.leduc_6rank_theorem2_recovery.recovery_longdouble.physical_max_errors.round_1
#let p2-s0-r2-err = p2s0.leduc_6rank_theorem2_recovery.recovery_longdouble.physical_max_errors.round_2
#assert(p2-s0-r1-err > 1.1823e-16 and p2-s0-r1-err < 1.1824e-16)
#assert(p2-s0-r2-err > 2.3917e-16 and p2-s0-r2-err < 2.3918e-16)
#assert(p2s0.leduc_6rank_theorem2_recovery.physical_12card_sets.total == 4032)
#assert(p2s0.leduc_6rank_theorem2_recovery.rank_isomorphic_sets.total == 1116)
#assert(p2s0.leduc_6rank_theorem2_recovery.kappa2.rank_r1 == 11.0)
#assert(p2s0.leduc_6rank_theorem2_recovery.inverse_col_norm_sq.rank_r1 == 101)
#assert(p2s0.leduc_6rank_theorem2_recovery.inverse_col_norm_sq.physical_r1 == 111)
#assert(p2s0.liars_dice_1x6_channel.chance_matrix_rank == 1)
#assert(p2s0.liars_dice_1x6_channel.tensor_encoding_check.visited_infosets == 24576)

// Stage 1 per-config gates and all four closed-loop cell means
#assert(rounded(p2s1.results.at("univ_6r2s:S").gate.H.mean, 6) == -.004313)
#assert(rounded(p2s1.results.at("univ_6r2s:M").gate.H.mean, 6) == .003620)
#assert(rounded(p2s1.results.at("liars_dice_1x6:S").gate.H.mean, 6) == -.009601)
#assert(rounded(p2s1.results.at("liars_dice_1x6:M").gate.H.mean, 6) == -.013877)

#assert(rounded(p2-mean-dV("univ_6r2s:S", "10"), 6) == .123358 and rounded(p2-mean-dV("univ_6r2s:S", "01"), 6) == .140282)
#assert(rounded(p2-mean-dV("univ_6r2s:M", "10"), 6) == .121607 and rounded(p2-mean-dV("univ_6r2s:M", "01"), 6) == .140471)
#assert(rounded(p2-mean-dV("liars_dice_1x6:S", "10"), 6) == .161370 and rounded(p2-mean-dV("liars_dice_1x6:S", "01"), 6) == .180069)
#assert(rounded(p2-mean-dV("liars_dice_1x6:M", "10"), 6) == .161741 and rounded(p2-mean-dV("liars_dice_1x6:M", "01"), 6) == .191772)

// Batch-level monotonicity audit: verify exactly 1 of 512 batch x cell dV endpoints is negative
#let p2-all-batch-dvs = p2-cfg-keys.map(k => p2-batches(k).map(b => ("00", "10", "01", "11").map(c => b.dV.at(c)))).flatten()
#assert(p2-all-batch-dvs.len() == 512)
#let p2-neg-batch-dvs = p2-all-batch-dvs.filter(v => v < 0)
#assert(p2-neg-batch-dvs.len() == 1 and rounded(p2-neg-batch-dvs.first(), 6) == -.005064)

// Verify all 128 fits reduce training NLL from epoch 1 to epoch 20
#let p2-all-fits = p2-cfg-keys.map(k => p2-batches(k)).flatten()
#assert(p2-all-fits.len() == 128)
#assert(p2-all-fits.all(b => b.train.final_train_nll < b.train.initial_train_nll))

// Verify Dice S low-budget R10(64) < R00(64) counterexample & high-budget R_fitted(1024) > R00(1024)
#let p2-dice-s-r10-64 = p2-mean-R("liars_dice_1x6:S", "10", "64")
#let p2-dice-s-r00-64 = p2-mean-R("liars_dice_1x6:S", "00", "64")
#assert(rounded(p2-dice-s-r10-64, 6) == .120003 and rounded(p2-dice-s-r00-64, 6) == .121594 and p2-dice-s-r10-64 < p2-dice-s-r00-64)
#assert(p2-cfg-keys.all(k => ("10", "01", "11").all(c => p2-mean-R(k, c, "1024") > p2-mean-R(k, "00", "1024"))))

// Range helpers for D and dV across the 16 config x cell means
#let p2-cell-Ds = p2-cfg-keys.map(k => ("00", "10", "01", "11").map(c => p2-mean-D(k, c))).flatten().sorted()
#let p2-min-D = p2-cell-Ds.first()
#let p2-max-D = p2-cell-Ds.last()
#assert(rounded(p2-min-D, 5) == -.13430 and rounded(p2-max-D, 5) == -.10485)
