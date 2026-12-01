"""Count training images with an observed candidate better at detail than the ranking winner."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL = 1e-12


def summarize(rows):
    summaries = {}
    for train, name in [(True, 'current40'), (False, 'other176')]:
        summary = {key: [] for key in ['any_strict_dual', 'strict_dual_with_extra_detail_vs_first_rankmax',
            'safe_rank_with_extra_detail_vs_first_rankmax','rescue_drop_at_positive_rank',
            'rescue_drop_at_nonnegative_rank','strict_dual_with_extra_detail_vs_all_rankmax']}
        for row in (r for r in rows if r['train'] == train):
            slots = row['slots']
            best = max(s['delta_mr'] for s in slots)
            winners = [s for s in slots if best - s['delta_mr'] <= TOL]
            first = winners[0]
            lower_bound = first['delta_correct']
            all_bound = max(s['delta_correct'] for s in winners)
            dual = [s for s in slots if s['delta_mr'] > TOL and s['delta_correct'] > 0]
            safe = [s for s in slots if s['delta_mr'] >= -TOL and s['delta_correct'] >= 0]
            alternatives = {
                'any_strict_dual': dual,
                'strict_dual_with_extra_detail_vs_first_rankmax':[s for s in dual if s['delta_correct']>lower_bound],
                'strict_dual_with_extra_detail_vs_all_rankmax':[s for s in dual if s['delta_correct']>all_bound],
                'safe_rank_with_extra_detail_vs_first_rankmax':[s for s in safe if s['delta_correct']>lower_bound],
                'rescue_drop_at_positive_rank':[s for s in safe if lower_bound<0 and s['delta_mr']>TOL],
                'rescue_drop_at_nonnegative_rank':safe if lower_bound<0 else []
            }
            for key, candidates in alternatives.items():
                if candidates:
                    summary[key].append(dict(image=row['image'], pair=row['pair'], first_rank=first, candidates=candidates))
        summaries[name] = summary
    return summaries


if __name__=='__main__':
    data = json.loads((ROOT/'opportunity_216.json').read_bytes())
    output = summarize(data['records'])
    (ROOT/'opportunity_vs_rank.json').write_text(json.dumps(output, indent=2)+'\n')
