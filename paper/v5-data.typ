// The Python verifier checks the bytes of every entry before compilation.
#let index = csv("v5-evidence.csv").to-dict()
#assert(index.len() == 29)
#let evidence = (:)
#for (file, digest) in index {
  assert(digest.len() == 64)
  let key = file.split("_2026-").first()
  let data = json("../results/" + file)
  assert(not (key in evidence))
  if key.ends-with("_summary") {
    let raw = "adaptive_" + data.stage
    assert(key == raw + "_summary" and data.input_sha256 == index.at(raw + "_2026-12-14.json"))
    assert(evidence.at(raw).stage == data.stage and data.replicates == 10000)
    assert(data.total == evidence.at(raw).batches * data.opponents.len())
  } else {
    assert(data.status == "DEVELOPMENT_ONLY")
    if key != "interaction_rank" { assert(data.sealed_opponents_touched == false) }
  }
  evidence.insert(key, data)
}
#let run = evidence.rehearsal_v1
#let panel = run.primary_panel
#let scores = panel.estimate
#let names = ("cfr_temp_0.5", "cfr_temp_2.0", "dev_mccfr_1", "dev_handcrafted_v1", "dev_fold_biased", "call_biased", "raise_biased")
#let labels = ("CFR 0.5", "CFR 2.0", "MCCFR 1", "Hand-written", "Fold stress", "Call control", "Raise control")
#let cells = ("00", "10", "01", "11")
#let seeds = ("1", "101", "102", "103", "104", "105")
#let theory = evidence.interaction_rank
#let search = evidence.search_extension
#let curve = evidence.budget_audit.opponents.handcrafted.curve
#let hand = evidence.likelihood_audit.opponents.handcrafted
#let crossed = evidence.continuation_cells
#let transfer = evidence.continuation_transfer
#let local = evidence.mccfr_local
#let loc = local.concentration.aligned_forward.info
#let dev = evidence.adaptive_development_summary
#let sens = evidence.adaptive_sensitivity_summary
#let pilot = evidence.adaptive_pilot_summary
#let raw = evidence.adaptive_development
#let audit = evidence.adaptive_diagnosis
#let replay = audit.opponents.dev_handcrafted_v1
#let trial = dev.panel
#let means = trial.means
#let loss = dev.opponents.dev_handcrafted_v1.paired.at("adaptive-768")
#let four = replay.top_loss.slice(0,4)
#let share = four.map(i => replay.mean_by_info.at(i).at(4)).sum() / replay.mean.at(4)
#let reduction = 1 - means.at("12288").at(2) / means.map_12288.at(2)
#let total-hands = (dev.total + sens.total) * raw.hands
// Rehearsal components were rounded separately to nine decimals.
#let close(x,y) = calc.abs(x - y) < 2e-9
#let rounded(x,n) = calc.round(x,digits: n)
#let avg(xs) = xs.sum()/xs.len()
#let med(xs) = {
  let sorted = xs.sorted()
  let m = calc.floor(sorted.len()/2)
  (sorted.at(m) + sorted.at(sorted.len() - 1 - m))/2
}
#let check5(row,v,lo,hi) = {
  assert(rounded(row.delta,5) == v and row.percentile95.map(x => rounded(x,5)) == (lo,hi))
}
#assert(run.batches == 128 and run.hands_per_batch == 256 and run.deal_pairs_per_batch == 64)
#assert(run.opponents.keys().sorted() == names.sorted() and panel.family_members.values().flatten() == names.slice(0,4))
#assert(rounded(scores.H,6) == .043058 and close(scores.D11 - scores.D00,scores.H))
#assert(scores.D11 < 0 and scores.D00 < scores.D11 and run.opponents.dev_fold_biased.scores.H < 0)
#for row in (scores, ..run.opponents.values().map(o => o.scores)) {
  assert(close(row.belief + row.response + row.interaction, row.H))
  for c in cells { assert(close(row.at("R"+c+"_384") - row.at("R"+c+"_24"),row.at("D"+c))) }
}
#assert(theory.p6.q == (("27/50","27/50"),("27/50","23/50")) and theory.p6.interaction == "-2/25")
#assert(theory.p7.uniform_bayes == "1/4" and theory.p7.cells.len() == 4)
#for (w,r) in theory.p7.cells {
  let q = r.at("1")
  assert(q == r.at("-1") and q.at("00") == "27/50" and q.at("11") == "173/400")
  assert(q.at("10") == (if w in ("A","B") {"53/100"} else {"47/100"}))
  assert(q.at("01") == (if w in ("A","C") {"53/100"} else {"47/100"}))
}
#assert(theory.matrices.first.determinant == "1/25" and theory.matrices.J.joint.determinant == "1/500")
#assert(theory.matrices.J.conditional.determinant == "1/16" and theory.noise.designs.first().counts == (8,64,64))
#assert(theory.mccfr_1_prefix_recovery.map(r => r.sets).sum() == 288 and theory.mccfr_1_prefix_recovery.all(r => r.max_error < 6.54e-15))
#assert(search.repeats == 512 and search.budgets == (24,96,384,768,1536,3072,6144,12288))
#assert(evidence.budget_audit.budgets == search.budgets and evidence.budget_audit.opponents.handcrafted.model == "uniform")
#assert(evidence.mixture_audit.max_certified_percent_on_grid == 39 and evidence.mixture_audit.next_percent_bounds.KL_self_ref_minus_uniform < 0)
#for alg in ("root","tree") {
  for c in cells {
    let r = search.results.at(alg).at(c).metrics.chips
    assert(close(r.means.last()-r.means.at(3),r.delta) and (r.delta < 0) == (c == "11"))
  }
}
#assert(local.seeds.keys() == seeds and local.infos.len() == 288 and local.pairs.len() == 672)
#assert(loc.common == (1,19) and not loc.passes and rounded(100*loc.median_held_coverage,2) == 73.12)
#assert(local.concentration.aligned_forward.action.common == (4,49) and local.pairs.at(4) == (1,2) and local.pairs.at(49) == (19,2))
#let diagnostics = ()
#let worst = ()
#for s in seeds {
  let r = local.seeds.at(s)
  let a = r.cells.at("11").aligned
  assert(a.delta < 0 and close(a.delta, loc.rows.at(s).gross_gain - loc.rows.at(s).gross_loss))
  assert((r.cells.at("01").aligned.delta < 0) == (s == "101"))
  assert(("00","10").all(c => r.cells.at(c).aligned.delta > 0))
  if s != "1" { assert(close(a.delta,evidence.continuation_seeds.opponents.at("mccfr_"+s).aligned.delta)) }
  for i in (4,49) { assert(a.low.q.at(i) < a.low.q.at(i - 2)) }
  for (i,d) in r.diagnostics.enumerate() {
    if "noise" in d {
      let row = (a.high.reach.at(i), d.noise, d.tv)
      diagnostics.push(row)
      if i in loc.rows.at(s).top { worst.push(row) }
    }
  }
}
#assert(diagnostics.len() == 1710 and worst.len() == 52)
#assert(rounded(med(worst.map(r => r.at(1))),2) == 8.54 and rounded(med(diagnostics.map(r => r.at(1))),2) == 12.73)
#assert(raw.batches == 128 and raw.hands == 256 and dev.total == 896 and sens.total == 640 and total-hands == 393216)
#assert(dev.over_cap == 13 and sens.over_cap == 245 and dev.opponents.keys().sorted() == names.sorted())
#assert(sens.opponents.keys().sorted() == seeds.slice(1).map(s => "mccfr_" + s))
#assert(audit.input_sha256 == index.at("adaptive_development_2026-12-14.json") and audit.infos == local.infos)
#assert(four == (231,184,93,46) and rounded(100*share,2) == 84.65)
#for i in four {
  let info = audit.infos.at(i)
  assert(info.contains("[Round 2]") and info.contains("[Round1: 1 1]"))
  assert(info.contains("[Private: 1]") == info.contains("[Public: 0]"))
  let k = audit.pairs.position(p => p == (i,2))
  assert(close(replay.mean_by_action.at(k),-replay.mean_by_info.at(i).at(4)))
}
#let logs = raw.opponents.dev_handcrafted_v1
#assert(logs.len() == replay.negative_batches and replay.negative_batches == 128)
#assert(logs.all(r => r.trace.predicted_gain.len() == 5 and calc.min(..r.trace.predicted_gain) > 0 and r.scores.adaptive.first() < r.scores.at("768").first()))
#assert(logs.all(r => r.fit.folds.all(f => f.prior == "uniform" and f.max_update.len() == 3)))
#assert(close(avg(logs.map(r => calc.min(..r.trace.predicted_gain))),replay.min_candidate_gain))
#assert(rounded(replay.min_candidate_gain,5) == .01734 and close(replay.mean.at(3),loss.delta))
#check5(loss,-.06507,-.06857,-.06144)
#check5(trial.random,-.00791,-.00911,-.00672)
#assert(rounded(means.adaptive.first(),5) == .16562 and rounded(means.at("1536").first(),5) == .17452)
#assert(close(means.adaptive.at(1),trial.random.metrics.at(1)) and rounded(dev.covered_of_96,2) == 7.10)
#assert(rounded(trial.paired.at("adaptive-fixed").delta,5) == -.00130 and rounded(trial.paired.at("adaptive-masked").delta,5) == .01723)
#assert(rounded(trial.paired.at("12288-map_12288").delta,5) == .03370 and rounded(100*reduction,2) == 9.41)
#assert(rounded(sens.panel.random.delta,5) == -.00325 and rounded(sens.panel.paired.at("12288-map_12288").delta,5) == .03840)
#for summary in (pilot,dev,sens) {
  let source = evidence.at("adaptive_"+summary.stage)
  assert(source.hands == 256 and source.opponents.keys().sorted() == summary.opponents.keys().sorted())
  let batches = source.opponents.values().flatten()
  assert(batches.len() == summary.total and batches.all(r => calc.max(..r.trace.predicted_cost) <= 12288 + 1e-7))
  assert(batches.filter(r => r.scores.adaptive.at(1) > 12288 + 1e-7).len() == summary.over_cap)
  assert(close(avg(batches.map(r => avg(r.fit.folds.map(f => f.covered)))),summary.covered_of_96))
  let p = summary.panel
  for (k,m) in p.means {
    for j in range(3) {
      assert(close(m.at(j),summary.weights.pairs().map(((name,w)) => w * avg(source.opponents.at(name).map(r => r.scores.at(k).at(j)))).sum()))
    }
  }
  for (k,r) in p.paired {
    let (a,b) = k.split("-")
    assert(close(p.means.at(a).first() - p.means.at(b).first(),r.delta))
  }
  for r in (p.random,p.round,p.constant) {
    assert(close(p.means.adaptive.first() - r.metrics.first(),r.delta) and r.metrics.at(1) <= p.means.adaptive.at(1) + 1e-7)
  }
}
#assert(raw.families == panel.family_members and dev.weights.values().sum() > .999999)
#assert(("uniform","call_biased","raise_biased","self_ref").slice(1).all(m => hand.visible_KL_nats_per_hand.at(m) > hand.visible_KL_nats_per_hand.uniform and hand.greedy_regret.at(m) < hand.greedy_regret.uniform))
#assert(close(curve.at("12288").closed_loop_chips - curve.at("768").closed_loop_chips,crossed.opponents.dev_handcrafted_v1.cells.at("11").reference.delta))
#assert(rounded(curve.at("12288").root_regret - curve.at("768").root_regret,5) == .03419)
#assert(search.results.tree.at("11").metrics.regret.interval.first() < 0 and search.results.tree.at("11").metrics.regret.interval.last() > 0)
#for name in ("dev_handcrafted_v1","dev_mccfr_1") {
  for (c,row) in crossed.opponents.at(name).cells {
    assert((row.reference.delta < 0) == (c == "11") and (row.aligned.delta < 0) == (c == "11"))
  }
}
#assert(rounded(evidence.replanning.scores.reference.decomposition.sum,5) == -.01191 and rounded(evidence.replanning.scores.aligned.delta,5) == .06665)
#let cpu5 = raw.cpu_seconds + evidence.adaptive_sensitivity.cpu_seconds + evidence.adaptive_pilot.cpu_seconds + audit.cpu_seconds
#assert(cpu5 == 7104.5)
