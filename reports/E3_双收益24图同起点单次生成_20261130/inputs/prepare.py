"""Freeze the screened RFPO roster and the pre-training native retrieval gallery."""
import argparse
from collections import Counter
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
PRIOR = REPORTS / "E3_先验选答的双向召回对照_20261130"
sys.path.insert(0, str(PRIOR))
from select_and_evaluate import ARCHIVE, ROWS, digest, gold_mask, load_panel, read, save, strict_and_admissible
from independent.select_jointly import visible_scores


def main(feature_dir, scores_dir, train_arrow):
    lock = read(ARCHIVE / "lock.json")
    screen_path = PRIOR / "training_signal/screened_pairs.json"
    assert digest(screen_path) == "a9611af89663d62074d117ec24be8d6793c8f773112c0e77926f09a6d06a41ae"
    screen = read(screen_path)
    assert screen["inputs"] == [digest(p) for p in ROWS.values()]
    source_paths = [ARCHIVE / "lock.json", screen_path, PRIOR / "training_signal/screen_pairs.py",
                    PRIOR / "independent/select_jointly.py", PRIOR / "select_and_evaluate.py"]
    bank_path = feature_dir / "bank.npz"
    with np.load(bank_path) as bank:
        native = bank["features"]
        even = bank["even"]
        assert len(even) == 1635 and even.sum() == 798
        data = {tag:load_panel(tag, feature_dir, scores_dir, native) for tag in ROWS}
    ids = np.concatenate([v["ids"] for v in data.values()])
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:,0]] = False
    all_ids = np.unique(ids)
    visible = all_ids[~hidden[all_ids]]
    assert len(visible) == 260 and hidden.sum() == 181
    gold = gold_mask(ids, visible)
    rows, slots, vectors, sims = [], [], [], []
    arrow_hash = hashlib.sha256()
    with train_arrow.open("rb") as fh:
        for chunk in iter(lambda:fh.read(4 << 20), b""):
            arrow_hash.update(chunk)
    with pa.memory_map(str(train_arrow)) as mapped:
        table = ipc.open_file(mapped).read_all()
        for tag, panel in data.items():
            folder = ROWS[tag].parents[1]
            metadata = PRIOR / "features" / f"{tag}.json"
            assert read(metadata) == read(feature_dir / f"{tag}.json")
            archive_files = [folder / k for k in lock["sources"][tag]]
            assert all(digest(p) == lock["sources"][tag][str(p.relative_to(folder))] for p in archive_files)
            raw = ARCHIVE / "indices" / f"trajectories_{tag}.json"
            score_index = ARCHIVE / "indices" / f"scores_{tag}.json"
            source_paths.extend([metadata, raw, score_index, *archive_files])
            feedback = read(folder / "feedback_verified.json")["images"]
            trajectories = read(raw)["files"]
            with np.load(feature_dir / f"{tag}.npz") as dataset:
                for j,(row,score,similarity) in enumerate(zip(panel["rows"],panel["scores"],panel["sims"])):
                    name = row["image"]
                    assert row["split"] == "train" and table["path"][row["row"]].as_py() == name
                    assert table["caption"][row["row"]].as_py() == row["captions"]
                    pixels = Image.open(io.BytesIO(table["image"][row["row"]].as_py())).convert("RGB").tobytes()
                    assert hashlib.sha256(pixels).hexdigest() == row["rgb_sha256"] == feedback[name]["rgb"]
                    assert row["feedback"] == feedback[name]["feedback"]
                    _, slot, _ = strict_and_admissible(row, score, similarity, even, hidden)
                    slots.append(slot)
                    vectors.append(dataset["visual"][j,slot])
                    sims.append(similarity[slot,visible])
                    rows.append(dict(row,panel=tag,gallery_index=len(rows),visible_alt_ids=[i for i in row["alt_ids"] if not hidden[i]],
                                     source_record_sha256=trajectories[name],initial_strict_slot=slot))
    name_map = {r["image"]:r for r in rows}
    assert len(name_map)==len(rows)==len(set(r["rgb_sha256"] for r in rows))==216
    chosen = [name_map[r["image"]] for r in screen["selected_images"]]
    assert [(r["rgb_sha256"],r["pair"]) for r in chosen] == [(s["rgb"],s["pair"]) for s in screen["selected_images"]]
    assert chosen == sorted(chosen,key=lambda r:r["rgb_sha256"])
    assert Counter(r["pair"] for r in chosen) == {p:2 for p in screen["selected_pairs"]}
    assert all({r["side"] for r in chosen if r["pair"]==p}=={0,1} for p in screen["selected_pairs"])
    np.testing.assert_array_equal([r["initial_strict_slot"] for r in chosen], [r["strict"] for r in screen["confirmation_same_draw"]])
    sim = np.array(sims)
    np.testing.assert_allclose(visible_scores(sim,gold),screen["visible_before"],rtol=0,atol=1e-14)
    # Recheck all eight non-tied changes in the released roster using only visible scores.
    trial = sim.copy()
    for case, r in zip(screen["confirmation_same_draw"],chosen):
        prev = visible_scores(trial,gold)
        item = data[r["panel"]]
        within = next(i for i,z in enumerate(item["rows"]) if z["image"]==r["image"])
        trial[r["gallery_index"]] = item["sims"][within,case["new"],visible]
        assert np.isclose(visible_scores(trial,gold)[0]-prev[0],case["gain"],rtol=0,atol=1e-14)
    np.testing.assert_allclose(visible_scores(trial,gold),screen["visible_after"],rtol=0,atol=1e-14)
    exclusions = {}
    for size,path in [(210,REPORTS/"E3-2_UCM与RSITMD独立复验_20261124/inputs/ucm.json"),
                      (164,REPORTS/"E3_视觉细节复核与RFPO_20261127/extra164/inputs/rows.json"),
                      (110,PRIOR/"independent/cohort.json"),(66,PRIOR/"independent_remaining/cohort.json")]:
        other = read(path)
        other = other["rows"] if isinstance(other,dict) else other
        hashes = {r["rgb_sha256"] for r in other}
        assert len(hashes)==size
        assert not hashes.intersection(r["rgb_sha256"] for r in rows)
        exclusions[str(size)] = {"rgb_overlap_all_216":0,"rgb_overlap_selected_24":0,"source_sha256":digest(path)}
    np.savez_compressed(HERE/"gallery.npz",images=np.array([r["image"] for r in rows]),visible_ids=visible,
                        hidden_mask=hidden,even_mask=even,sim=sim,visible_sims=sim,gold=gold,
                        strict_slots=np.array(slots),strict_visual=np.array(vectors))
    save(HERE/"rows.json",rows)
    save(HERE/"roster.json",dict(rows=chosen))
    save(HERE/"manifest.json",dict(files={p:digest(HERE/p) for p in ("rows.json","roster.json","gallery.npz","prepare.py")},
         original_sources={str(p.relative_to(REPORTS)):digest(p) for p in source_paths},adapter=lock["adapter"],
         query=lock["query"],template=lock["template"],train_arrow_sha256=arrow_hash.hexdigest(),
         bank_npz_sha256=digest(bank_path),exclusions=exclusions,visible_ids=len(visible),hidden_ids=int(hidden.sum()),
         baseline_visible_mR_R1_I2T_R1_T2I=screen["visible_before"],same_draw_visible_mR_R1_I2T_R1_T2I=screen["visible_after"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("feature_dir",type=Path)
    parser.add_argument("scores_dir",type=Path)
    parser.add_argument("train_arrow",type=Path)
    args=parser.parse_args()
    main(args.feature_dir,args.scores_dir,args.train_arrow)
