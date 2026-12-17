// v5.2 binds the frozen v5.1 data plus the two pre-registered P2 Stage 0 & Stage 1 receipts.
// The Python verifier checks every digest and recomputes Stage 1 math before Typst compiles.
#import "v51-data.typ": *
#let index52 = csv("v52-evidence.csv").to-dict()
#assert(index52.len() == 2)
#assert(index52.at("p2_stage0_preflight_2026-12-15.json") == "8a769ebaed338892201f82693dbe10ac5f4c11316d9180a8ebf6e8681263eacd")
#assert(index52.at("p2_stage1_formal_724dd77.json") == "7b42acffd760eacc85500f336c8a89d4750203330f6c717119e6541a69b4ba79")

#let p2s0 = json("../results/p2_stage0_preflight_2026-12-15.json")
#let p2s1 = json("../results/p2_stage1_formal_724dd77.json")

#assert(p2s0.status == "DEVELOPMENT_ONLY" and p2s0.sealed_opponents_touched == false and p2s0.gpu_used == false)
#assert(p2s1.status == "DEVELOPMENT_ONLY" and p2s1.sealed_opponents_touched == false and p2s1.gpu_used == true)
#assert(p2s1.mode == "a40_formal_no_signal" and p2s1.formal_gate_eligible == true and p2s1.stage1_formal_passed == false)
#assert(p2s1.effect_gate_status == "evaluated" and p2s1.effect_gate_passed == false)
#assert(p2s1.gpu_gate.all_parity_passed == true and p2s1.gpu_gate.passes_3x_gate == true)

#let p2-cfg-keys = ("univ_6r2s:S", "univ_6r2s:M", "liars_dice_1x6:S", "liars_dice_1x6:M")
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

#let p2-gpu-hours = p2s1.budget.lock_elapsed_seconds / 3600.0
#let p2-speedup = p2s1.gpu_gate.aggregate_speedup
#let p2-max-parity-err = p2s1.gpu_gate.parity.values().map(v => v.max_abs_prob_diff).sorted().last()

#assert(p2s0.leduc_6rank_theorem2_recovery.physical_12card_sets.total == 4032)
#assert(p2s0.leduc_6rank_theorem2_recovery.kappa2.rank_r1 == 11.0)
#assert(p2s0.leduc_6rank_theorem2_recovery.inverse_col_norm_sq.rank_r1 == 101)
#assert(p2s0.liars_dice_1x6_channel.chance_matrix_rank == 1)
#assert(p2s0.liars_dice_1x6_channel.tensor_encoding_check.visited_infosets == 24576)

#assert(rounded(p2-speedup, 4) == 5.7023)
#assert(p2-max-parity-err <= 1e-5)
#assert(rounded(p2s1.results.at("univ_6r2s:S").gate.H.mean, 6) == -.004313)
#assert(rounded(p2s1.results.at("univ_6r2s:M").gate.H.mean, 6) == .003620)
#assert(rounded(p2s1.results.at("liars_dice_1x6:S").gate.H.mean, 6) == -.009601)
#assert(rounded(p2s1.results.at("liars_dice_1x6:M").gate.H.mean, 6) == -.013877)
#assert(rounded(p2s1.results.at("univ_6r2s:S").gate.dV11.mean, 6) == .139053)
#assert(rounded(p2s1.results.at("univ_6r2s:M").gate.dV11.mean, 6) == .141832)
#assert(rounded(p2s1.results.at("liars_dice_1x6:S").gate.dV11.mean, 6) == .179798)
#assert(rounded(p2s1.results.at("liars_dice_1x6:M").gate.dV11.mean, 6) == .185857)
