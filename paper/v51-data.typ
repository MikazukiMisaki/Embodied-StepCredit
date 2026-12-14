// v5.1 binds the frozen v5 evidence index plus the four public-development receipts.
// The Python verifier checks every digest before Typst compiles.
#import "v5-data.typ": *
#let index51 = csv("v51-evidence.csv").to-dict()
#assert(index51.len() == 4)
#assert(index51.at("v51_summary_2026-12-14.json") == "7a44fc65ecb4943581fcf1cbee2c502170b9ed1716d822f31ad5144d70c54129")
#let v51 = json("../results/v51_summary_2026-12-14.json")
#assert(v51.status == "DEVELOPMENT_ONLY" and v51.sealed_opponents_touched == false)
#assert(v51.replicates == 10000 and v51.bootstrap_seed == 105)
#for name in ("v51_ablation_2026-12-14.json", "v51_public_2026-12-14.json", "v51_public_replay_2026-12-14.json") {
  assert(name in v51.inputs_sha256)
  let receipt = json("../results/" + name)
  assert(receipt.status == "DEVELOPMENT_ONLY" and receipt.sealed_opponents_touched == false)
}
#let v51-main = v51.panels.main.arms
#let v51-small = v51.panels.main.small
#let v51-ref = v51.panels.main.reference
#let v51-aligned = v51.panels.main.aligned
#let v51-leave = v51.panels.handwritten
#let v51-leave-arms = v51.panels.handwritten.arms
#let v51-handwritten = v51.individuals.dev_handcrafted_v1
#let v51-seven = v51.panels.equal_seven
#let v51-public = v51.public
#let v51-public-panel = v51.public_panel.arms
#let v51-public-H = v51.public_H
#let v51-public-V11 = v51.public_V11
#let v51-arm-names = ("original", "A", "B")
#let v51-arm-labels = ("Original", "A  Dirichlet", "B  Blueprint")
#let v51-counts(arm) = v51.counts.values().map(c => c.at(arm).over).sum()
#let v51-reversals(arm) = v51.counts.values().map(c => c.at(arm).reversal).sum()
#let v51-public-names = ("cfr_plus", "trap", "tempo", "polar")
#let v51-public-labels = ("CFR+", "Pair trap", "Bet tempo", "Polarised")
#assert(v51-counts("original") == 13 and v51-counts("A") == 264 and v51-counts("B") == 223)
#assert(v51-reversals("original") == 166 and v51-reversals("A") == 307 and v51-reversals("B") == 103)
#let v51-public-over = v51.public.values().map(p => p.counts.over).sum()
#assert(v51-public-over == 276)
#assert(rounded(v51-main.original.means.adaptive.first(), 5) == .16562)
#assert(rounded(v51-main.A.means.adaptive.first(), 5) == -.06222)
#assert(rounded(v51-main.B.means.adaptive.first(), 5) == .16419)
#assert(rounded(v51-main.original.vs_random.delta, 5) == -.00791)
#assert(rounded(v51-main.A.vs_random.delta, 5) == -.00725)
#assert(rounded(v51-main.B.vs_random.delta, 5) == .01349)
#assert(rounded(v51-main.B.vs_fixed.delta, 5) == .00862)
#assert(rounded(v51-main.B.shared_vs_original.delta, 5) == -.00152)
#assert(v51.counts.dev_handcrafted_v1.original.reversal == 128)
#assert(v51.counts.dev_handcrafted_v1.A.reversal == 38)
#assert(v51.counts.dev_handcrafted_v1.B.reversal == 0)
#assert(rounded(v51-handwritten.original.means.adaptive.first() - v51-handwritten.original.means.at("768").first(), 5) == -.06507)
#assert(rounded(v51-handwritten.A.means.adaptive.first() - v51-handwritten.A.means.at("768").first(), 5) == .01677)
#assert(rounded(v51-handwritten.B.means.adaptive.first() - v51-handwritten.B.means.at("768").first(), 5) == .05932)
#assert(rounded(v51-leave.small.H, 5) == .02128)
#assert(rounded(v51-leave.small.H_hoeffding95.first(), 5) == .01487)
#assert(rounded(v51-leave.small.H_hoeffding95.last(), 5) == .02768)
#assert(rounded(v51-leave-arms.original.vs_random.delta, 5) == .00460)
#assert(rounded(v51-leave.reference.at("11").V, 5) == .02634)
#assert(rounded(v51-leave.aligned.at("11").V, 5) == .02011)
#assert(rounded(v51-seven.arms.original.vs_random.delta, 5) == .01484)
#assert(rounded(v51-public-H, 5) == .04572 and rounded(v51-public-V11, 5) == -.03365)
#assert(rounded(v51-public-panel.original.vs_random.delta, 5) == .01433)
#assert(v51-public.cfr_plus.modal == "self_ref" and v51-public.trap.counts.reversal == 62)
