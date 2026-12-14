"""Audit v5.1 against archived streams, independent EM, terminal paths and full FFTs."""
from hashlib import sha256
import json
import time

import numpy as np

import summarize_v51 as summary
from verify_adaptive import ROOT, as_policy, projected, legacy, flat, gate, runner
import leduc_v51_ablation as exp


def close(a,b,tol=1e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def audit_scores(game, tree, rival, policy, costs, score):
    actor = as_policy(tree,policy)
    schedule = dict(zip(tree.infos,np.broadcast_to(costs,(288,)),strict=True))
    close(projected(game,rival,actor,schedule),np.array(score)[[0,1,3]],1e-7)
    regret = 0.
    for seat in (0,1):
        _,_,q,reach = gate.compute_exact_reach_and_q(game,seat,as_policy(tree,tree.ref),rival)
        regret += sum(p*sum(a*(max(q[i].values())-q[i][k]) for k,a in actor.table[i].items())
                      for i,p in reach.items())/(2*sum(reach.values()))
    close(regret,score[2])


def check_fft(game,tree,ref,belief,response,plans):
    error = 0.
    for seat in (0,1):
        b = gate.compute_exact_reach_and_q(game,seat,ref,belief)[1]
        pmfs = flat.pilot.compute_exact_payoff_pmfs(seat,b,ref,response)
        for i,pmf in pmfs.items():
            for n,law in plans.items():
                exact = legacy.fft_choices(pmf,n,{'max_l1_correction':0.})
                error = max(error,max(abs(law[tree.index[i,a]]-p) for a,p in exact.items()))
    assert error < 1e-9
    return error


def check_batch(game,tree,lib,rival,hands,record,full):
    ref = lib['self_ref']
    if 'A' in record['arms']:
        a,paths = exp.continuous(game,tree,hands)
        close(paths,record['fit'])
        # Separate dictionary implementation sums over hidden deals and expected counts.
        for j,group in enumerate(exp.samples(hands)):
            branches = [exp.ad.visible.preextract_visible_game_branches(game,h) for h in group]
            legal = {i:tuple(row) for i,row in ref.table.items()}
            fit = exp.ad.visible.fit_em_shrinkage('check',branches,lib['uniform'],legal,2.)
            close(a[j],tree.vector(fit),1e-12)
        choices = {'A':a,'B':(a+tree.ref)*.5}
    else:
        candidates,detail = exp.ad.estimate(game,tree,hands,{n:tree.vector(v) for n,v in lib.items()})
        assert detail == record['fit']
        choices = {'original':np.asarray(candidates)}
    errors = []
    for key,models in choices.items():
        arm = record['arms'][key]
        assert sha256(models.round(12).astype('<f8').tobytes()).hexdigest() == arm['model_sha256']
        checks = dict(fft_l1=0.,max_swap_error=0.)
        plans = tree.plans(models[-1],exp.GRID,checks)
        if full:
            model = as_policy(tree,models[-1])
            errors.append(check_fft(game,tree,ref,model,model,plans))
        rule,costs,trace = exp.ad.Evaluator(tree,models).select(plans,checks)
        assert trace['order'] == arm['trace']['order']
        for n,law in plans.items():
            audit_scores(game,tree,rival,law,n,arm['scores'][str(n)])
        audit_scores(game,tree,rival,rule,costs,arm['scores']['adaptive'])
        for j,model in enumerate(models):
            p = as_policy(tree,model)
            base = projected(game,p,as_policy(tree,plans[768]),dict.fromkeys(tree.infos,768))
            high = projected(game,p,as_policy(tree,rule),dict(zip(tree.infos,costs)))
            close(high[0]-base[0],arm['trace']['predicted_gain'][j])
            close(high[1],arm['trace']['predicted_cost'][j],1e-7)
    return errors


def verify():
    start = time.process_time()
    data,hashes = summary.load()
    raw = (ROOT/'results/v51_summary_2026-12-14.json').read_bytes()
    result = json.loads(raw)
    assert result['status'] == 'DEVELOPMENT_ONLY' and result['sealed_opponents_touched'] is False
    assert result['inputs_sha256'] == hashes
    assert result['source_sha256'] == flat.sha256_lf(ROOT/'scripts/summarize_v51.py')
    regenerated = summary.analyze(data)
    assert all(result[k] == v for k,v in regenerated.items())
    # The first public run preceded a stream alias fix affecting only the original suite.
    first,public = data['first'],data['public']
    for n in exp.PUBLIC:
        for a,b in zip(first['opponents'][n],public['opponents'][n],strict=True):
            assert all(a[k] == b[k] for k in a if k != 'cpu')
        assert all(first['cells'][n][k] == v for k,v in public['cells'][n].items() if k != 'cpu_seconds')
    tree,lib,dev,families = runner.prepare('development')
    game = runner.new_game()
    stress = exp.public_policies(game,gate.enumerate_game_structure(game)[1])
    seen,errors = set(),[]
    for stage,policies in [('paired',dev),('public',stress)]:
        d = data[stage]
        assert d['policies'] == {k:v.sha256() for k,v in policies.items()}
        assert d['batches'] == 128 and d['hands'] == 256 and d['stage'] == stage
        close(d['cpu_seconds'],d['parent_cpu_seconds']+sum(d['cpu_by_phase'].values()))
        for path,h in d['sha256_lf'].items():
            assert flat.sha256_lf(ROOT/path) == h,path
        for n,group in d['opponents'].items():
            assert len(group) == 128
            for j,r in enumerate(group):
                assert j == r['number'] and r['history_sha256'] not in seen
                seen.add(r['history_sha256'])
                hands = exp.history(game,lib['self_ref'],policies[n],j)
                assert sha256(repr(hands).encode()).hexdigest() == r['history_sha256']
                assert r['checks']['fft_l1'] < 1e-8 and r['checks']['max_swap_error'] < 1e-10
                if stage == 'paired':
                    assert all(min(np.diff(p)) >= -1e-9 for p in r['fit'])
                else:
                    ll = np.log([gate.exact_visible_game_marginal_likelihoods(game,h,list(lib.values())) for h in hands]).sum(axis=0)
                    assert r['fit']['map'] == list(lib)[int(ll.argmax())]
                for a in r['arms'].values():
                    trace = a['trace']
                    order = trace['order']
                    assert len(order) == len(set(order)) and all(0 <= i < 288 for i in order)
                    assert len(trace['predicted_gain']) == 5 and min(trace['predicted_gain']) >= -1e-10
                    assert max(trace['predicted_cost']) <= 12288+1e-7
                    for k,(v,c,risk,visits) in a['scores'].items():
                        assert -13 <= v <= 13 and -1e-10 <= risk <= 26 and 768-1e-7 <= c <= 49152+1e-7
                        if k != 'adaptive':
                            close(c,int(k)*visits,1e-7)
                if j == 0:
                    errors.extend(check_batch(game,tree,lib,policies[n],hands,r,n in ('dev_handcrafted_v1','trap')))
    for n,r in public['cells'].items():
        truth,model = stress[n],lib[r['modal']]
        for m,cells in r['small'].items():
            for c in summary.CELLS:
                close(cells['D'][c],cells['R'][c]['384']-cells['R'][c]['24'],2e-9)
            close(cells['H'],cells['D']['11']-cells['D']['00'],2e-9)
        for c,rows in r['large'].items():
            plans = {int(k):np.array(v['policy']) for k,v in rows.items()}
            for k,law in plans.items():
                close(np.add.reduceat(law,tree.starts),1.)
                audit_scores(game,tree,truth,law,k,rows[str(k)]['score'])
            b,response = [(truth,model)[int(bit)] for bit in c]
            errors.append(check_fft(game,tree,lib['self_ref'],b,response,plans))
    for name,panel in result['panels'].items():
        w = panel['weights']
        close(sum(w.values()),1.)
        for key,arm in panel['arms'].items():
            close(arm['shared_means'][1],panel['shared_cap'])
            src = data['original' if key == 'original' else 'paired']['opponents']
            def average(method):
                return sum(weight*np.mean([(r if key == 'original' else r['arms'][key])['scores'][method]
                                          for r in src[n]],axis=0) for n,weight in w.items())
            lo,hi,adaptive = map(average,('768','12288','adaptive'))
            mixed = lo+arm['random_rate']*(hi-lo)
            close(mixed[1],adaptive[1])
            close(adaptive[0]-mixed[0],arm['vs_random']['delta'])
        if name == 'equal_seven':
            continue
        close(panel['small']['H'],sum(v*data['rehearsal']['opponents'][n]['scores']['H'] for n,v in w.items()))
        for mode in ('reference','aligned'):
            for c in summary.CELLS:
                close(panel[mode][c]['V'],sum(v*data['crossed']['opponents'][n]['cells'][c][mode]['delta'] for n,v in w.items()))
    print(len(seen),'histories, full FFT maximum error',max(errors),'CPU seconds',time.process_time()-start)
    print('Summary SHA-256',sha256(raw).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    verify()
