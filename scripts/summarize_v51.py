"""Reweight families and rematch nominal whole-hand costs inside paired resamples."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FILES = dict(original='adaptive_development_2026-12-14.json', paired='v51_ablation_2026-12-14.json',
             public='v51_public_replay_2026-12-14.json', first='v51_public_2026-12-14.json',
             rehearsal='rehearsal_v1_2026-12-13/receipt.json', crossed='continuation_cells_2026-12-13.json',
             controls='round_budgets_2026-12-13.json', sensitivity='adaptive_sensitivity_2026-12-14.json')
METHODS = ('768', '1536', '12288', 'adaptive')
CELLS = ('00', '10', '01', '11')
REPS = 10000


def load():
    data, hashes = {}, {}
    for key, name in FILES.items():
        raw = (ROOT/'results'/name).read_bytes()
        d = json.loads(raw)
        assert d['status'] == 'DEVELOPMENT_ONLY' and d['sealed_opponents_touched'] is False
        data[key] = d
        hashes[name] = sha256(raw).hexdigest()
    return data, hashes


def weights(families, omit=None):
    keep = [[n for n in rows if n != omit] for f, rows in families.items() if f != omit]
    keep = [group for group in keep if group]
    return {n: 1/(len(keep)*len(group)) for group in keep for n in group}


def interval(values):
    return dict(delta=float(values[0]), percentile95=np.percentile(values[1:], [2.5,97.5]).tolist())


def mix(low, high, cap):
    rate = (cap-low[:,1])/(high[:,1]-low[:,1])
    assert np.isfinite(rate).all() and rate.min() >= -1e-10 and rate.max() <= 1+1e-10
    return low+rate[:,None]*(high-low), float(rate[0])


def summarize_arm(x):
    lo, middle, hi, rule = x.transpose(1,0,2)
    random, rate = mix(lo, hi, rule[:,1])
    return dict(means=dict(zip(METHODS,x[0].tolist())), random_rate=rate, random_means=random[0].tolist(),
                vs_low=interval(rule[:,0]-lo[:,0]), vs_fixed=interval(rule[:,0]-middle[:,0]),
                vs_high=interval(rule[:,0]-hi[:,0]), vs_random=interval(rule[:,0]-random[:,0]),
                risk_vs_random=interval(rule[:,2]-random[:,2]))


def aggregate(w, bootstrap):
    arms = next(iter(bootstrap.values())).keys()
    scores = {a: sum(v*bootstrap[n][a] for n,v in w.items()) for a in arms}
    cap = np.minimum.reduce([x[:,3,1] for x in scores.values()])
    shared = {a: mix(x[:,0],x[:,3],cap) for a,x in scores.items()}
    base = shared['original'][0][:,0]
    out = {}
    for key, x in scores.items():
        values, frequency = shared[key]
        out[key] = dict(**summarize_arm(x), shared_rate=frequency, shared_means=values[0].tolist(),
                        shared_vs_original=interval(values[:,0]-base),
                        vs_original=interval(x[:,3,0]-scores['original'][:,3,0]))
    return dict(weights=w, shared_cap=float(cap[0]), arms=out)


def strata(groups):
    rng = np.random.default_rng(105)
    boot, counts = {}, {}
    for name, arms in groups.items():
        weights = np.vstack([np.ones(128),rng.multinomial(128,np.full(128,1/128),REPS)])/128
        boot[name], counts[name] = {}, {}
        for key, records in arms.items():
            scores = np.array([[r['scores'][k] for k in METHODS] for r in records])
            assert scores.shape == (128,4,4)
            boot[name][key] = (weights @ scores.reshape(128,-1)).reshape(REPS+1,4,4)
            gain = scores[:,3,0]-scores[:,0,0]
            pred = np.array([min(r['trace']['predicted_gain']) for r in records])
            counts[name][key] = dict(min_prediction=float(pred.mean()), positive=int((pred > 1e-10).sum()),
                negative=int((gain < -1e-10).sum()), reversal=int(((pred > 1e-10)&(gain < -1e-10)).sum()),
                over=int((scores[:,3,1] > 12288+1e-7).sum()),
                all_distinct=sum(r.get('distinct') == 5 for r in records) if 'distinct' in records[0] else None)
    return boot, counts


def factorial(w, rows, large):
    small = {k: sum(v*rows[n]['scores'][k] for n,v in w.items())
             for k in ('D00','D10','D01','D11','H','belief','response','interaction')}
    ranges = {n: np.ptp([cell['H'] for cell in rows[n]['cells_by_model'].values()]) for n in w}
    hw = math.sqrt(math.log(40)/2*sum((v*ranges[n])**2/128 for n,v in w.items()))
    small['H_hoeffding95'] = [small['H']-hw, small['H']+hw]
    result = dict(small=small)
    for mode in ('reference','aligned'):
        result[mode] = {}
        for c in CELLS:
            def change(name, field):
                scores = large[name]['cells'][c][mode][field]
                return scores['12288']-scores['768']
            result[mode][c] = {key:sum(v*change(n,field) for n,v in w.items())
                                for key,field in [('V','closed_loop_chips'),('R','reference_regret')]}
    return result


def analyze(data):
    dev, paired, public = (data[k] for k in ('original','paired','public'))
    groups = {}
    for name, old in dev['opponents'].items():
        fresh = paired['opponents'][name]
        assert all(a['history_sha256'] == b['history_sha256'] and a['number'] == b['number'] == i
                   for i,(a,b) in enumerate(zip(old,fresh,strict=True)))
        groups[name] = dict(original=old,A=[r['arms']['A'] for r in fresh],B=[r['arms']['B'] for r in fresh])
    boot, counts = strata(groups)
    family = dev['families']
    panels = {}
    for omit in [None,*family,*weights(family)]:
        w = weights(family,omit)
        p = aggregate(w,boot)
        p.update(factorial(w,data['rehearsal']['opponents'],data['crossed']['opponents']))
        panels[omit or 'main'] = p
    panels['equal_seven'] = aggregate(dict.fromkeys(groups,1/7),boot)
    individuals = {n:aggregate({n:1.},boot)['arms'] for n in groups}
    controls = {n:{m:v['schedules']['HH']['chips']['mean']-v['schedules']['LL']['chips']['mean']
                   for m,v in row.items()} for n,row in data['controls']['opponents'].items()}
    sensitivity = {n:sum(r['scores']['adaptive'][1]>12288+1e-7 for r in group)
                   for n,group in data['sensitivity']['opponents'].items()}
    other = {n:{'original':[r['arms']['original'] for r in group]} for n,group in public['opponents'].items()}
    boot, stress_counts = strata(other)
    stress = {}
    for n,group in public['opponents'].items():
        evidence = public['cells'][n]
        selected = [r['fit']['map'] for r in group]
        assert evidence['modal'] == max(evidence['small'],key=selected.count)
        small = evidence['small']
        stress[n] = dict(map_counts=Counter(selected),modal=evidence['modal'],kl=evidence['kl'],
            H=float(np.mean([small[m]['H'] for m in selected])),
            interaction=float(np.mean([small[m]['interaction'] for m in selected])),
            D={c:float(np.mean([small[m]['D'][c] for m in selected])) for c in CELLS},
            large={c:(np.subtract(r['12288']['score'],r['768']['score'])).tolist() for c,r in evidence['large'].items()},
            rule=summarize_arm(boot[n]['original']),counts=stress_counts[n]['original'])
    return dict(panels=panels, individuals=individuals, counts=counts, uniform_controls=controls,
                sensitivity_over=sensitivity, public=stress, public_panel=aggregate(weights(public['families']),boot),
                public_H=float(np.mean([r['H'] for r in stress.values()])),
                public_V11=float(np.mean([r['large']['11'][0] for r in stress.values()])))


if __name__ == '__main__':
    start = time.process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.output.exists() or not __debug__:
        raise ValueError('Use a fresh path and run without -O')
    data, hashes = load()
    out = analyze(data)
    out.update(status='DEVELOPMENT_ONLY',sealed_opponents_touched=False,inputs_sha256=hashes,
               source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),replicates=REPS,bootstrap_seed=105,
               cpu_seconds=time.process_time()-start)
    raw = (json.dumps(out,indent=2,allow_nan=False)+'\n').encode()
    with args.output.open('xb') as f:
        f.write(raw)
    print(sha256(raw).hexdigest(),out['cpu_seconds'])
    for k in ('main','handwritten','equal_seven'):
        print(k,[(a,round(r['vs_random']['delta'],6)) for a,r in out['panels'][k]['arms'].items()])
