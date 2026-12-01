"""R0 training candidates on the fixed owner-preserving 216 × 656 gallery, on CPU."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
FEAS = BASE / 'strict_full40_20261201/feasibility'
sys.path.insert(0, str(FEAS))
from opportunity_216 import alternative_recall
from natural_routes import evaluate, sha, read, GAL

TOL = 1e-12
READABLE = ('readable_answer', 'readable_plain')
CLEAN = (*READABLE, 'direct_eos', 'canonical_tool')
CATEGORIES = (*CLEAN, 'role_noise', 'other')


def save(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == payload, path
    else:
        tmp = path.with_name(path.name + '.part')
        tmp.write_bytes(payload)
        tmp.replace(path)


def six_recalls(sim, gold, verify=False):
    six = {k: float(v.mean()) for k, v in evaluate(sim, gold).items()}
    if verify:
        alternate = alternative_recall(sim, gold)
        assert all(abs(six[k] - alternate[k]) < 1e-13 for k in six)
    return six


def mean_recall(six):
    return float(np.mean(list(six.values())))


def highest(slots):
    peak = max(s['delta_mr'] for s in slots)
    return [s for s in slots if peak - s['delta_mr'] <= TOL]


def choices(slots):
    """Slots arrive in original order. EPS ties keep the earliest eligible slot."""
    top = highest(slots)
    peak_correct = max(s['delta_correct'] for s in top)
    safe = [s for s in slots if s['delta_mr'] >= -TOL and s['delta_correct'] >= 0]
    strict = [s for s in safe if s['delta_correct'] > max(0, peak_correct)]
    dual = [s for s in strict if s['delta_mr'] > TOL]
    # All-eligible pools include the archived direct EOS of this image.
    protected = highest(safe)[0]
    joint = top[0]
    if strict:
        best_ab = max(s['delta_correct'] for s in strict)
        joint = highest([s for s in strict if s['delta_correct'] == best_ab])[0]
    return dict(rank=top[0]['slot'], rank_ties=[s['slot'] for s in top],
                protected=protected['slot'], joint=joint['slot'],
                safe=[s['slot'] for s in safe], strict=[s['slot'] for s in strict],
                strict_dual=[s['slot'] for s in dual],
                eos_dual=[s['slot'] for s in safe if s['delta_mr'] > TOL and s['delta_correct'] > 0],
                rescue=[s['slot'] for s in safe if s['delta_correct'] > peak_correct])


def coverage(rows):
    image_pair = {r['image']: r['pair'] for r, _ in rows}
    pairs = Counter(image_pair.values())
    return dict(slots=len(rows), images=len(image_pair), pairs=len(pairs),
                pairs_both_images=sum(n == 2 for n in pairs.values()))


def by_quality(rows):
    clean_text = [(r, s) for r, s in rows if s['category'] in READABLE]
    return dict(all=coverage(rows), readable_combined=coverage(clean_text),
                categories={cat: coverage([(r, s) for r, s in rows if s['category'] == cat]) for cat in CATEGORIES})


def main():
    samples = ROOT / 'samples'
    done = read(samples / 'complete.json')
    assert len(done['lock']) == 64
    previous_file = FEAS / 'opportunity_216.json'
    previous = read(previous_file)
    sources = previous['source'].copy()
    roster_path = GAL / 'roster.json'
    assert sha(roster_path) == sources['roster']
    roster = read(roster_path)['rows']
    wanted = {r['image'] for r in roster}
    assert len(roster) == len(wanted) == 40 and set(done['files']) == wanted
    assert all(r['split'] == 'train' for r in roster)
    assert all(n == 2 for n in Counter(r['pair'] for r in roster).values())

    rows_path, gallery_path = GAL / 'rows.json', GAL / 'gallery.npz'
    assert (sha(rows_path), sha(gallery_path)) == (sources['rows'], sources['gallery'])
    gallery_rows = read(rows_path)
    with np.load(gallery_path) as data:
        names = data['images'].tolist()
        visible = data['visible_ids']
        unique_gold = data['gold']
    assert names == [r['image'] for r in gallery_rows] and len(set(names)) == 216
    text_col = {int(t): i for i,t in enumerate(visible)}
    occ = [(i, text_col[t]) for i,r in enumerate(gallery_rows) for t in r['native_ids'] if t in text_col]
    owner, expanded = np.asarray(occ).T
    gold = np.arange(216)[:, None] == owner[None, :]
    check = np.zeros_like(unique_gold)
    check[owner, expanded] = True
    assert gold.shape == (216, 656) and unique_gold.shape == (216,260)
    assert np.array_equal(unique_gold, check) and gold.any(1).all() and (gold.sum(0) == 1).all()
    native = BASE / 'relation_candidates_20261120/native/features.pt'
    assert sha(native) == sources['text']
    texts = torch.load(native, map_location='cpu', weights_only=True)['features'][visible].double().numpy()
    previous_rows = {r['image']: r for r in previous['records']}
    eos_visuals, detail, old_vectors = {}, {}, {}
    panels = {'98': 'joint_answer_pairs_20261127/fresh98', '118': 'hard_reward_calibration_20261127/followup_pool'}
    input_detail = {}
    for tag, folder in panels.items():
        vectors = BASE / 'candidate_joint_mr_20261130/features/data' / (tag + '.npz')
        assert sha(vectors) == sources['feature_sha'][tag]
        detail_file = BASE / folder / 'inputs/vectors.pt'
        input_detail[tag] = sha(detail_file)
        assert input_detail[tag] == read(BASE / folder / 'inputs/manifest.json')['compiled']['vectors.pt']
        panel_ab = torch.load(detail_file, weights_only=True, map_location='cpu')
        with np.load(vectors) as old:
            for name, original in zip(old['images'].tolist(), old['visual'], strict=True):
                eos_visuals[name] = original[previous_rows[name]['eos']].astype(np.float64)
                if name in wanted:
                    hard = panel_ab[name][:4].double().numpy()
                    detail[name] = hard[::2] - hard[1::2]
                    old_vectors[name] = original
    assert set(detail) == wanted and set(eos_visuals) == set(names)
    base_unique = np.stack([eos_visuals[n] for n in names]) @ texts.T
    base = base_unique[:,expanded].copy()
    base_six = six_recalls(base,gold,verify=True)
    assert all(abs(v-previous['base_recall'][k]) < TOL for k,v in base_six.items())
    base_mr = mean_recall(base_six)
    eos_counts = {}
    scores = []
    candidate_sim = []
    for i, r in enumerate(roster):
        name, idx = r['image'], r['gallery_index']
        assert names[idx] == name and previous_rows[name]['train'] and previous_rows[name]['pair'] == r['pair']
        file = samples / (name + '.pt')
        assert sha(file) == done['files'][name]
        sample = torch.load(file, weights_only=True, map_location='cpu')
        assert (sample['image'], sample['rgb']) == (name, r['rgb_sha256'])
        z = sample['visual'].double().numpy()
        quality = sample['quality']
        assert z.shape == (8, texts.shape[1]) and np.isfinite(z).all() and len(quality) == 8
        assert all(q['category'] in CATEGORIES and type(q['historical_first_noise']) is bool for q in quality)
        eos = previous_rows[name]['eos']
        assert quality[eos]['category'] == 'direct_eos'
        assert np.array_equal(z[eos], eos_visuals[name])
        # Keep each distinct score row linked to all eight original trajectory slots.
        sim = (z @ texts.T)[:,expanded]
        ab = z @ detail[name].T
        hits = (ab > 0).sum(axis=1)
        eos_counts[name] = int(hits[eos])
        assert eos_counts[name] == previous_rows[name]['ab_before']
        candidate_sim.append(sim)
        one_row = base.copy()
        records = []
        for j, q in enumerate(quality):
            one_row[idx] = sim[j]
            six = six_recalls(one_row, gold, verify=(j == 0 and i in (0, 19, 39)))
            delta = mean_recall(six) - base_mr
            if q['category'] == 'direct_eos':
                assert abs(delta) <= TOL and eos_counts[name] == int(hits[j])
                assert np.array_equal(z[j], old_vectors[name][j])
            if np.array_equal(z[j], old_vectors[name][j]):
                archived = previous_rows[name]['slots'][j]
                assert abs(delta - archived['delta_mr']) <= TOL
                assert int(hits[j]-hits[eos]) == archived['delta_correct']
            records.append(dict(slot=j, category=q['category'], historical_first_noise=q['historical_first_noise'],
                                recalls=six, delta_mr=delta, ab_margins=ab[j].tolist(), correct=int(hits[j]),
                                delta_correct=int(hits[j] - hits[eos])))
        clean = [s for s in records if s['category'] in CLEAN and not s['historical_first_noise']]
        row = dict(image=name, pair=r['pair'], side=r['side'], attribute=r['attribute'],
                   index=idx, eos=eos, source=done['files'][name], slots=records,
                   clean=choices(clean), all_eight=choices(records))
        scores.append(row)

    summary = {}
    for mode in ['clean','all_eight']:
        pools = [[s for s in r['slots'] if mode == 'all_eight' or (s['category'] in CLEAN and not s['historical_first_noise'])] for r in scores]
        conditions = {'eligible': [(r,s) for r,p in zip(scores,pools) for s in p]}
        for key in ('rank_ties','safe','eos_dual','rescue','strict','strict_dual'):
            conditions[key] = [(r,r['slots'][j]) for r in scores for j in r[mode][key]]
        if mode == 'clean':
            conditions['strict_beats_unfiltered_rankmax'] = [
                (r,s) for r,s in conditions['strict'] if s['delta_correct'] >
                max(r['slots'][j]['delta_correct'] for j in r['all_eight']['rank_ties'])]
        counter = {k: by_quality(v) for k,v in conditions.items()}
        collective = {}
        for method in ('rank','protected','joint'):
            mat = base.copy()
            selected = [r[mode][method] for r in scores]
            for r,sim,j in zip(scores,candidate_sim,selected,strict=True):
                mat[r['index']] = sim[j]
            six = six_recalls(mat,gold,verify=True)
            correct = sum(r['slots'][j]['correct'] for r,j in zip(scores,selected))
            collective[method] = dict(mR=mean_recall(six), delta_mr=mean_recall(six)-base_mr,
                                      recalls=six, ab_correct=correct, delta_correct=correct-sum(eos_counts.values()),
                                      ab_questions=80, selected_slots=selected)
        summary[mode] = dict(coverage=counter, simultaneous=collective)
    dest = ROOT / 'evaluation'
    dest.mkdir(exist_ok=True)
    save(dest/'slots.json', scores)
    save(dest/'summary.json',dict(baseline=dict(mR=base_mr,recalls=base_six,ab_correct=sum(eos_counts.values()),ab_questions=80),
                                  modes=summary, gallery=[216,656], train_images=40, train_pairs=20,
                                  train_slots=320, absolute_tolerance=TOL, sources=dict(
                                      old_gallery=sources, hard_AB=input_detail, eos_index=sha(previous_file),
                                      samples=sha(samples/'complete.json'), sampling_lock=done['lock'],
                                      script=sha(Path(__file__)), records=sha(dest/'slots.json'))))
    print('Scored 320 observed training candidates on the 216 × 656 owner-preserving gallery.',flush=True)


if __name__ == '__main__':
    main()
