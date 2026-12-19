import sys, importlib.util
from pathlib import Path
import os
root = Path(os.environ.get("COMFYUI_ROOT", Path(__file__).resolve().parents[2]))
if not (root / "comfy" / "ldm" / "minimax" / "model.py").is_file():
    raise SystemExit("Set COMFYUI_ROOT to the root directory of your ComfyUI installation.")
sys.path.insert(0, str(root))
import torch
import comfy.model_management
import comfy.model_patcher as mp
from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout
spec=importlib.util.spec_from_file_location("h3mask",Path(__file__).with_name("__init__.py"))
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
node=mod.H3MaskAcceleration()
net=MiniMaxH3Model(hidden_size=64,num_layers=5,num_attention_heads=1,attention_head_dim=64,ffn_hidden_size=128,time_embed_dim=32,time_embed_hidden_size=32,rope_inv_freq_len=4,text_dim=64,operations=torch.nn,dtype=torch.float32,device="cpu")
net.requires_grad_(False).rope.inv_freq.fill_(1)
class Holder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model=net
model=mp.ModelPatcher(Holder(),torch.device("cpu"),torch.device("cpu"))
mask=torch.zeros(2,8,8)
mask[0,:2,:2]=1
mask[1,-2:,-2:]=1
def patch(m=mask,enabled=True):
    return node.patch(model,m,enabled,.5,0,20,80,1,False,fade_tokens=0,per_frame_mask=False)[0]
assert patch(enabled=False) is model and patch(torch.ones_like(mask)) is model
p=patch()
opts=p.model_options["transformer_options"]
opts.update(sample_sigmas=torch.tensor([1.,.5,0.]),sigmas=torch.tensor([1.]))
sizes=[]
for block in net.blocks:
    block.register_forward_pre_hook(lambda b,a:sizes.append(len(a[0])))
with torch.inference_mode():
    for t in [1,2]:
        layout=PackedLayout(4,t,16,16,2)
        s=layout.seq_len
        x=torch.randn(s,64)
        emb=torch.randn(2,32)
        mods=[(a,b,torch.arange(b-a)%3 if k=="video" else 0) for a,b,k in layout.segments]
        for sigma in [1.,.5]:
            sizes.clear()
            opts["sigmas"]=torch.tensor([sigma])
            y=net._run_blocks(x.clone(),emb,mods,layout,opts)
            print(t,sigma,sizes,y.shape)
            assert torch.isfinite(y).all() and y.shape==x.shape
            assert sizes==[s]+[s-28*t if sigma==1 else s]*3+[s]
            if sigma==.5:
                assert torch.equal(y,net._run_blocks(x.clone(),emb,mods,layout,{}))


auto=node.patch(model,margin_tokens=0,start_percent=20,end_percent=80,background_keep=.5,fade_tokens=0,per_frame_mask=False)[0]
o=dict(auto.model_options["transformer_options"],wrappers=auto.wrappers)
def run(x,timestep,context,transformer_options,**kw):
    net._run_blocks(x[0].clone(),emb,mods,layout,transformer_options)
    return [torch.zeros(1,1,2,16,16),x[1]]
net._forward=run
with torch.inference_mode():
    for m in (mask.repeat_interleave(2,1).repeat_interleave(2,2)[None,None], None, torch.ones(1,1,2,16,16)):
        sizes.clear()
        out=net([x,torch.zeros(1)],torch.ones(1),None,o,denoise_mask=m)
        print("auto",sizes)
        assert sizes==([136,80,80,80,136] if m is not None and m.min()==0 else [136]*5)
        assert "_h3_auto_mask" not in o


import comfy.model_prefetch as prefetch
from comfy.patcher_extension import WrappersMP, WrapperExecutor
assert not auto.get_all_wrappers(WrappersMP.APPLY_MODEL)
legacy=node.patch(model,compiler_mode="compatibility")[0]
wrappers=legacy.get_all_wrappers(WrappersMP.APPLY_MODEL)
assert len(wrappers)==1
def check(fail):
    assert not prefetch.malloc_graph_enabled(torch.device("cuda"))
    if fail:
        raise ValueError("test")
    return 42
old=mod.comfy_args.disable_comfy_compiler
try:
    for disabled in (True,False):
        mod.comfy_args.disable_comfy_compiler=disabled
        for fail in (True,False):
            try:
                assert WrapperExecutor.new_class_executor(check,net,wrappers).execute(fail)==42
                assert not fail
            except ValueError as e:
                assert fail and str(e)=="test"
            assert mod.comfy_args.disable_comfy_compiler==disabled
finally:
    mod.comfy_args.disable_comfy_compiler=old


moving=torch.zeros(5,1,32,48)
for j in range(5):
    moving[j,0,12:20,3+j*8:9+j*8]=1
for curve in ("cosine","linear"):
    params=(1,.25,5,curve,1,True)
    ids=mod.selection(moving,5,32,48,*params)
    keep=torch.zeros_like(moving).flatten()
    keep[ids]=1
    assert (keep.reshape_as(moving)>=moving).all()
    assert torch.equal(ids,mod.selection(moving.repeat_interleave(torch.tensor([1,4,4,4,4]),0),5,32,48,*params))
    assert torch.equal(ids,mod.auto_selection(moving.transpose(0,1).unsqueeze(0).repeat_interleave(2,-1).repeat_interleave(2,-2),5,64,96,1,.25,False,*params[2:]))
    union=mod.selection(moving,5,32,48,*params[:-1],False)
    assert len(ids)<len(union)
    print(curve,len(ids),len(union),moving.numel())
    w=mod.protection(moving[:,0].numpy()>.01,1,5,curve,1)
    assert w[0,15,9]==1 and w[0,15,10]<1 and w[1,15,3]==.5 and w[2,15,3]==0
new=node.patch(model,start_percent=20,end_percent=80)[0]
o=dict(new.model_options["transformer_options"],wrappers=new.wrappers)
with torch.inference_mode():
    sizes.clear()
    m=mask.repeat_interleave(2,1).repeat_interleave(2,2)[None,None]
    net([x,torch.zeros(1)],torch.ones(1),None,o,denoise_mask=m)
    print("gradient blocks",sizes)
    assert sizes[0]==sizes[-1]==136 and sizes[1]==sizes[2]==sizes[3]<136
from contextlib import contextmanager
from unittest.mock import patch as mock_patch
events=[]
@contextmanager
def boundary():
    events.append("pause")
    try:
        yield
    finally:
        events.append("resume")
with mock_patch.object(prefetch,"pause_malloc_graph",boundary):
    scoped=patch()
hooks=[b.register_forward_pre_hook(lambda *a: events.append("block")) for b in net.blocks]
with torch.inference_mode():
    opts=scoped.model_options["transformer_options"]
    opts.update(sample_sigmas=torch.tensor([1.,.5,0.]),sigmas=torch.tensor([1.]))
    a=net._run_blocks(x.clone(),emb,mods,layout,opts)
    assert events==["block","pause","resume","block","block","block","pause","resume","block"],events
    events.clear()
    opts["sigmas"]=torch.tensor([.5])
    net._run_blocks(x.clone(),emb,mods,layout,opts)
    assert events==["block"]*5
    compat=node.patch(model,mask,True,.5,0,20,80,1,False,fade_tokens=0,per_frame_mask=False,compiler_mode="compatibility")[0]
    b=net._run_blocks(x.clone(),emb,mods,layout,compat.model_options["transformer_options"])
    assert torch.equal(a,b)
for hook in hooks:
    hook.remove()
del auto,p,model,new,legacy,scoped,compat
print("PASS")
