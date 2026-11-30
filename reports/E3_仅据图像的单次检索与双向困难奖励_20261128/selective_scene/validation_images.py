"""Reproduce the frozen scene head on the original UCM development split."""
from pathlib import Path
import hashlib,io,json,sys
import torch
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'audit'))
from image_inputs import ASSETS,CUP,tables,load,sha
sys.path.insert(0,str(CUP/'CUP'))
from prompt_clip import clip
@torch.inference_mode()
def main():
    val=tables()['val'];source=ASSETS/'experiment_archive_2026-09/models_aux/ucm_scene_cls.pt'
    ck=load(source);clip_model,pre=clip.load(str(ASSETS/'models/ViT-L-14.pt'),device='cpu',jit=False)
    vis=clip_model.float().eval().visual
    head=torch.nn.Linear(ck['feat_dim'],len(ck['classes']));head.load_state_dict(ck['head']);head.eval()
    out={}
    for i in range(0,len(val),4):
        ims=[Image.open(io.BytesIO(val['image'][j].as_py())).convert('RGB') for j in range(i,min(len(val),i+4))]
        feat=vis(torch.stack([pre(im) for im in ims]),torch.zeros(len(ims),16,vis.conv1.weight.shape[0]))
        probabilities=head(torch.nn.functional.normalize(feat,dim=-1)).softmax(-1)
        for j,im in enumerate(ims):
            pr=probabilities[j];rgb=hashlib.sha256(im.tobytes()).hexdigest()
            out[rgb]=dict(image=val['path'][i+j].as_py(),pred=int(pr.argmax()),confidence=float(f'{float(pr.max()):.2f}'))
    assert len(out)==len(val)==210
    (HERE/'验证图像分类.json').write_text(json.dumps(dict(weights=sha(source),rows=out),indent=2)+'\n')
if __name__=='__main__':
    torch.set_num_threads(4);main()
