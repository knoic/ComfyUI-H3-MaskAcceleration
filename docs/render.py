import sys, os
sys.path.insert(0,os.environ["COMFYUI_ROOT"])
import comfy.model_management
import __init__ as mod
import torch
from pathlib import Path
def start(h):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {h}" width="1200" height="{h}"><rect width="100%" height="100%" rx="20" fill="#111b2b"/><g font-family="Arial, sans-serif" fill="#eff6ff">'
def label(x,y,t,size=22,c="#eff6ff"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="middle">{t}</text>'
mint="#59e0bc"
gold="#ffbc6b"
blue="#82baff"
s=start(390)
def box(x,y,w,title,sub,color):
    return f'<rect x="{x}" y="{y}" width="{w}" height="92" rx="12" stroke="{color}" stroke-width="2" fill="#1a293f"/>'+label(x+w/2,y+39,title,23)+label(x+w/2,y+70,sub,17,color)
for x,y,w,a,b,c in [(32,58,222,"H3 + LoRA","MODEL",mint),(322,58,304,"H3 Mask Acceleration","MODEL  /  mask optional",mint),(695,58,200,"BasicGuider","GUIDER",mint),(965,58,202,"Sampler","GUIDER + LATENT",mint),(32,238,222,"Edit mask","MASK",gold),(322,238,304,"H3 latent + noise mask","LATENT",gold)]:
    s+=box(x,y,w,a,b,c)
for x,y,X,c in [(254,104,322,mint),(626,104,695,mint),(895,104,965,mint),(254,284,322,gold)]:
    s+=f'<path d="M{x} {y}H{X-10}" stroke="{c}" stroke-width="4"/><path d="M{X} {y}l-14 -8v16Z" fill="{c}"/>'
s+=f'<path d="M626 284H1066V162" stroke="{gold}" stroke-width="4" fill="none"/><path d="M1066 150l-8 14h16Z" fill="{gold}"/>'
s+=label(819,262,"noise_mask",20,gold)+label(474,204,"AUTO  /  denoise_mask",18,blue)
Path("docs/wiring.svg").write_text(s+"</g></svg>",encoding="utf8")
moving=torch.zeros(5,1,32,48)
for j in range(5):
    moving[j,0,12:20,3+j*8:9+j*8]=1
s=start(412)
for n,(title,fade,per) in enumerate([("Union + fade",5,False),("Per frame",0,True),("Per frame + fade",5,True)]):
    ids=mod.selection(moving,5,32,48,1,.25,fade,"cosine",1,per)
    x=40+n*384
    s+=label(x+176,49,title,24)
    kept=torch.zeros_like(moving).flatten()
    kept[ids]=1
    grid=kept.reshape_as(moving)[2,0]
    for color in ["#34465e",mint,gold]:
        path=[]
        for i in range(32):
            for j in range(48):
                if (gold if moving[2,0,i,j] else mint if grid[i,j] else "#34465e")==color:
                    path.append(f'M{x+9+7*j} {74+7*i}h5v5h-5Z')
        s+='<path fill="'+color+'" d="'+"".join(path)+'"/>'
    s+=label(x+176,333,f"{len(ids):,} / 7,680",24,blue)
for x,t,c in [(355,"Mask",gold),(600,"Kept",mint),(845,"Skipped","#a5b6cb")]:
    s+=label(x,385,t,20,c)
Path("docs/tokens.svg").write_text(s+"</g></svg>",encoding="utf8")
