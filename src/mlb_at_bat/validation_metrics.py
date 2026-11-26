"""Small additive summaries for paired validation; no model fitting."""
from collections import Counter, defaultdict
import math
import numpy as np
from .simulation_validation import ENDINGS

COUNTS = tuple(f'{b}-{s}' for b in range(4) for s in range(3))
MEASUREMENTS = ('release_speed', 'plate_x', 'plate_z', 'pfx_x', 'pfx_z')


def trace_statistics(rows, attempts):
    """Reach is unique runs; occupancy/visits count all applied events, even failures."""
    visits, reached, transitions, results, lengths, endings = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    ending_pitch, reached_pitch, tiers, supports = Counter(), Counter(), Counter(), Counter()
    seen_counts, seen_pitch, by_run = defaultdict(set), defaultdict(set), defaultdict(list)
    moments = {}
    bad_updates = 0
    sparse = unconditioned = 0
    for row in rows:
        if not row.get('applied', True):
            continue
        run = int(row.get('replicate', 0))
        count = f"{int(row['pre_balls'])}-{int(row['pre_strikes'])}"
        step = int(row['step'])
        outcome = row['pitch_result']
        terminal = row.get('terminal_event')
        if not isinstance(terminal, str): terminal = None
        visits[count] += 1
        seen_counts[run].add(count)
        seen_pitch[run].add(step)
        results[f'{count}|{outcome}'] += 1
        results[f'pitch:{step}|{outcome}'] += 1
        destination = terminal or f"{int(row['post_balls'])}-{int(row['post_strikes'])}"
        transitions[f'{count}|{destination}'] += 1
        by_run[run].append(row)
        if terminal:
            lengths[str(step)] += 1
            endings[terminal] += 1
            ending_pitch[f'{step}|{terminal}'] += 1
        generation = row.get('generation') or {}
        if generation:
            tiers[generation['tier']] += 1
            support = int(generation['support'])
            supports['1-19' if support < 20 else '20-99' if support < 100 else '100+'] += 1
            sparse += int(generation.get('sparse_fallback', False))
            unconditioned += int(not generation.get('pitcher_conditioned', False))
        if 'post_workload' in row:
            bad_updates += int(row['post_workload'] != row['pre_workload'] + 1 or
                               row['post_event_depth'] != row['pre_event_depth'] + 1)
        group = f"{row.get('pitch_type', 'UNKNOWN')}|{outcome}"
        for name in MEASUREMENTS:
            value = row.get(name)
            if value is not None and math.isfinite(float(value)):
                key = f'{group}|{name}'
                entry = moments.setdefault(key, [0, 0., 0.])
                entry[0] += 1; entry[1] += float(value); entry[2] += float(value)**2
    for values in seen_counts.values(): reached.update(values)
    for values in seen_pitch.values(): reached_pitch.update(map(str, values))
    run_lengths = [len(by_run.get(i, [])) for i in range(attempts)]
    terminal_lengths = [int(k) for k,v in lengths.items() for _ in range(v)]
    return dict(attempts=attempts, applied=sum(visits.values()), completed=sum(lengths.values()),
        visits=dict(visits), reach=dict(reached), results=dict(results), transitions=dict(transitions),
        lengths=dict(lengths), endings=dict(endings), ending_pitch=dict(ending_pitch),
        reached_pitch=dict(reached_pitch), tiers=dict(tiers), support_bins=dict(supports),
        sparse=sparse, pitcher_unconditioned=unconditioned, invalid_updates=bad_updates,
        moments=moments, run_lengths=run_lengths, completed_lengths=terminal_lengths)


def combine_statistics(items):
    output = {name: {} for name in ['visits','reach','results','transitions','lengths','endings','ending_pitch','reached_pitch','tiers','support_bins','moments']}
    for item in items:
        for key in ['attempts','applied','completed','sparse','pitcher_unconditioned','invalid_updates']:
            output[key] = output.get(key, 0) + item[key]
        for key in output.keys() & item.keys():
            if isinstance(output[key], dict):
                if key == 'moments':
                    for name, vals in item[key].items():
                        output[key][name] = [a+b for a,b in zip(output[key].get(name,[0,0.,0.]), vals)]
                else:
                    output[key] = dict(Counter(output[key]) + Counter(item[key]))
    return output


def distribution_report(stats):
    n, total, completed = stats['attempts'], stats['applied'], stats['completed']
    lengths = np.array([int(k) for k,v in stats['lengths'].items() for _ in range(v)])
    counts = {}
    for count in COUNTS:
        visits = stats['visits'].get(count,0)
        counts[count] = dict(pitch_support=visits, small_sample=visits < 100,
            reach_probability=stats['reach'].get(count,0)/n,
            pitch_share=visits/total if total else None, visits_per_pa=visits/n,
            repeated_visits_per_pa=(visits-stats['reach'].get(count,0))/n,
            result_probabilities={k.split('|',1)[1]:v/visits for k,v in stats['results'].items() if k.startswith(count+'|')},
            transition_probabilities={k.split('|',1)[1]:v/visits for k,v in stats['transitions'].items() if k.startswith(count+'|')})
    pitch_numbers = {}
    for i in range(1, max([int(k) for k in stats['reached_pitch']] or [1])+1):
        reach=stats['reached_pitch'].get(str(i),0)
        ended=stats['lengths'].get(str(i),0)
        pitch_numbers[str(i)] = dict(reached=reach, ended=ended, reach_probability=reach/n,
            ending_hazard=ended/reach if reach else None,
            endings_per_attempt={e:stats['ending_pitch'].get(f'{i}|{e}',0)/n for e in ENDINGS})
    return dict(attempts=n,completed=completed,noncompletion=1-completed/n,
        mean_length_completed_only=float(lengths.mean()) if len(lengths) else None,
        length_quantiles_completed_only={str(q):float(np.quantile(lengths,q)) if len(lengths) else None for q in [.5,.75,.9,.95,.99]},
        length_frequencies_all_attempts={str(i):stats['lengths'].get(str(i),0)/n for i in range(1,7)} | {'7+':sum(v for k,v in stats['lengths'].items() if int(k)>=7)/n},
        full_length_counts_completed_only=stats['lengths'],
        endings_all_attempts={e:stats['endings'].get(e,0)/n for e in ENDINGS},counts=counts,pitch_numbers=pitch_numbers,
        results_by_pitch_number={k:v for k,v in stats['results'].items() if k.startswith('pitch:')},
        invalid_updates=stats['invalid_updates'],donor_tiers=stats['tiers'],donor_support_bins=stats['support_bins'],
        sparse_fraction=stats['sparse']/total if total else None,
        pitcher_identity_lost_fraction=stats['pitcher_unconditioned']/total if total else None)


def paired_intervals(contexts, *, draws=1000, seed=42):
    """Equal PA weight; cluster historical sampling separately from replicate MC error."""
    names=['mean_length_completed_only','two_pitch_frequency']+[f'ending:{e}' for e in ENDINGS]
    matrix=[]; mc=[]
    for c in contexts:
        o,s=c['observed'],c['simulated']; r=s['attempts']
        lengths=s['completed_lengths']; obs=o['completed_lengths'][0]
        values=[np.mean(lengths)-obs if lengths else np.nan, s['lengths'].get('2',0)/r-float(obs==2)]
        values += [s['endings'].get(e,0)/r-float(o['endings'].get(e,0)) for e in ENDINGS]
        matrix.append(values)
        # Terminal/frequency estimates keep failure mass. Length MC is conditional.
        probs=[s['lengths'].get('2',0)/r]+[s['endings'].get(e,0)/r for e in ENDINGS]
        mc.append([np.var(lengths,ddof=1)/len(lengths) if len(lengths)>1 else np.nan]+
                  [p*(1-p)/(r-1) if r>1 else np.nan for p in probs])
    a=np.asarray(matrix); games=np.array([c['game_pk'] for c in contexts]); unique=np.unique(games)
    rng=np.random.default_rng(seed); boot=[]
    groups=[a[games==g] for g in unique]
    sums=np.array([np.nansum(g,axis=0) for g in groups]); counts=np.array([np.isfinite(g).sum(axis=0) for g in groups])
    for _ in range(draws):
        ix=rng.integers(0,len(unique),len(unique)); boot.append(sums[ix].sum(0)/counts[ix].sum(0))
    intervals=np.quantile(boot,[.025,.975],axis=0)
    return {name:dict(simulated_minus_observed=float(np.nanmean(a[:,i])),
        game_cluster_95_interval=intervals[:,i].tolist(),contexts_with_value=int(np.isfinite(a[:,i]).sum()),
        conditional_monte_carlo_standard_error=float(np.sqrt(np.nansum(np.asarray(mc)[:,i]))/np.isfinite(a[:,i]).sum())) for i,name in enumerate(names)}
