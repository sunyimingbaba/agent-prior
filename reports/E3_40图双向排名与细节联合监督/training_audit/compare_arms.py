"""Check the shared first on-policy group and trace the two applied auxiliary directions."""
import argparse
import hashlib
import json
from pathlib import Path
import math
import torch


def read(path):
    return json.loads(path.read_bytes())


def check_group(root, batch, eos):
    folders = {arm: root/"batches"/batch/"models"/arm for arm in ("rank", "joint")}
    logs = {arm: read(folder/"steps.json") for arm, folder in folders.items()}
    summaries = {}
    probes = {}
    for arm, rows in logs.items():
        folder = folders[arm]
        complete = read(folder/"complete.json")
        assert complete["steps"] == len(rows) == 40 and complete["arm"] == arm
        audit = read(root/"batches"/batch/(arm+"_audit.json"))
        bystep = audit["greedy_native_checks"]
        assert len(bystep) == len(rows)
        for row in rows:
            geom=row["margin"]
            if arm=="joint" and geom["rank_detail_cosine"] is not None:
                c=geom["rank_detail_cosine"]
                if c>-1+1e-12:
                    alignment=math.sqrt((1+c)/2)
                    assert abs(geom["rank_alignment"]-alignment)<1e-10
                    assert abs(geom["detail_alignment"]-alignment)<1e-10
        summaries[arm]=dict(updates=complete["updates"], aux_nonzero=sum(s["margin"]["grad_norm"]>0 for s in rows),
                            nonzero_rank_tangent=sum(s["margin"]["rank_tangent_norm"]>0 for s in rows),
                            nonzero_detail_tangent=sum(s["margin"]["detail_tangent_norm"]>0 for s in rows),
                            other_text_negatives_present=sum(s["negative_text_columns"]>0 for s in bystep),
                            one_eos=sum(s["tokens"]==1 and s["terminal_token"] in eos for s in bystep),
                            tool_calls=sum(s["tool_calls"] for s in bystep),
                            max_native_cup_error=max(s["native_visual_error"] for s in bystep),
                            max_direction_error=max(s["direction_absolute_error"] for s in bystep),
                            max_hidden_replay_error=max(s["margin"]["relative_hidden_error"] for s in rows))
        first=rows[0]
        path=folder/"trajectories"/(first["image"]+".greedy.pt")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==first["greedy"]
        probes[arm]=torch.load(path,map_location="cpu",weights_only=True)
    rank,joint=logs["rank"][0],logs["joint"][0]
    for field in ("before_weights","rng","trajectory","projection","scores","reward","advantage","rf_norm","zero","coefficient"):
        assert rank[field]==joint[field],field
    for field in ("ab","rank_loss","rank_i2t","rank_t2i","loss","rank_tangent_norm","detail_tangent_norm","rank_detail_cosine"):
        assert rank["margin"][field]==joint["margin"][field],field
    first,second=probes["rank"],probes["joint"]
    for field in ("hidden","replay","visual","tokens_before_terminal"):
        assert torch.equal(first[field],second[field]),field
    for field in ("actions","prefix_ids","calls"):
        assert first[field]==second[field],field
    return dict(batch=batch, first_group_same_inputs_reward_actual_greedy_and_losses=True,
                first_before_weights=rank["before_weights"],first_image=rank["image"],
                first_cosine=float(first["descent"]@second["descent"]),arms=summaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("batch",choices="abc")
    batch=parser.parse_args().batch
    root=Path(__file__).resolve().parents[1]
    conf=Path("/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct/generation_config.json")
    result=check_group(root,batch,set(read(conf)["eos_token_id"]))
    target=root/"batches"/batch/"arms_audit.json"
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
