#!/usr/bin/env python3
"""Hex channel causal + SAE feature-group + rank-one B alpha0.3
boro probe (Task L, boss order 2026-12-28).

Backup copy only, training touch na, promotion na, CPU 1 thread.
1. L1 ch104/226/273 + L5 ch230 (Task I hex-handoff candidate)
   alada zero/scale, group zero/scale, bottom-channel control.
   Colour hex NLL (8 colour canvas) + 15 PROBES regression NLL
   + generation exact (zero/group/control variant e).
2. SAE feature-group ablation: L0/L2/L4 top10, L2 top50,
   L2 selective top10, alive-bottom10/50 control (L2).
   SAE recipe Task I er-i (1024 feature k=12, seed, expanded
   154 prompt residual). Probe NLL + generation.
3. Rank-one B (ROME contrast, Task G) alpha=0.3 candidate
   boro scored probe (~110 prompt: chat/code/math/formula/copy)
   NLL delta + generation pass check, keep/reject verdict.
   Edited copy alada save, original hash age-pore verify.

Usage:
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
    kit/weight_hex_channel.py --json out.json
"""
import argparse, hashlib, json, math, os, sys
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
HERE=os.path.dirname(os.path.abspath(__file__)); KIT_DIR=os.path.dirname(os.path.dirname(HERE)); TINYAI_DIR=os.environ.get("WEIGHT_EDITOR_TINYAI_DIR", os.path.dirname(KIT_DIR))
sys.path.insert(0,HERE); sys.path.insert(0,KIT_DIR); sys.path.insert(0,TINYAI_DIR)
sys.path.insert(0,os.path.join(TINYAI_DIR,"torch"))
import numpy as np, torch
import torch.nn.functional as F
from model import BOS,EOS,PAD,SEP,BpeTokenizer,encode,decode_dsl
from model_v2 import ChromaMindV2
from weight_activation import target_nll
from weight_editor import PROBES, clone_model
from weight_layer0_circuit import GEN_PROMPTS,_rms
from weight_channel_sae import expanded_prompts, collect_residuals, train_sae
torch.set_num_threads(1)
BASE=os.path.join(TINYAI_DIR,"weight-editor-experiments","backup-base-v943-step3000.ccai2")

def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def _r(x,nd=4):
    x=float(x); return round(x,nd) if math.isfinite(x) else None

@torch.no_grad()
def forward_x(model,ids,mlp_scale=None,sae_remove=None):
    """mlp_scale {layer:[(chans,factor),...]};
    sae_remove [(layer,sae,feat_list),...] residual_out theke
    sum f_i*scale*Wdec[i] bad."""
    mlp_scale=mlp_scale or {}; sae_remove=sae_remove or []
    cfg,d,h=model.cfg,model.cfg.d_model,model.cfg.n_head; hd=d//h
    t=ids.shape[1]; x=model.tokEmb[ids]; cap={"layers":[]}
    for li,blk in enumerate(model.layers):
        y=_rms(x,blk.rms1w); qkv=y@blk.qkvw+blk.qkvb
        q,k,v=qkv.chunk(3,dim=-1); shp=(1,t,h,hd)
        q=model._rope(q.view(shp).transpose(1,2)); k=model._rope(k.view(shp).transpose(1,2))
        v=v.view(shp).transpose(1,2)
        scores=(q@k.transpose(-1,-2))/math.sqrt(hd)
        mask=torch.triu(torch.ones(t,t,dtype=torch.bool),1)
        attn_w=torch.softmax(scores.masked_fill(mask,float("-inf")).float(),dim=-1)
        att=(attn_w@v)[0]
        x=x+att.transpose(0,1).reshape(1,t,d)@blk.projw+blk.projb
        y=_rms(x,blk.rms2w)
        hidden=F.silu(y@blk.gatew)*(y@blk.upw)
        if li in mlp_scale:
            hidden=hidden.clone()
            for chans,factor in mlp_scale[li]:
                hidden[0,:,chans]*=factor
        x=x+hidden@blk.downw
        for layer,sae,feats in sae_remove:
            if li==layer:
                Xn=(x[0]-sae["mean"])/sae["scale"]
                pre=Xn@sae["Wenc"]+sae["benc"]
                topv,topi=torch.topk(F.relu(pre),sae["k"],dim=1)
                f=torch.zeros_like(pre).scatter(1,topi,topv)
                x=x-(f[:,feats]*sae["scale"])@sae["Wdec"][feats].unsqueeze(0)
        cap["layers"].append({"mlp_hidden":hidden.clone(),"residual_out":x.clone()})
    xf=_rms(x,model.finalRmsw)
    return xf@model.tokEmb.T+model.headb,cap

def nll_items(model,tok,items,**kw):
    losses=[]
    for prompt,target in items:
        p_ids=encode(prompt,tokenizer=tok)
        ids=encode(prompt,dsl=target,tokenizer=tok)
        logits,_=forward_x(model,torch.tensor([ids]),**kw)
        losses.append(target_nll(logits,ids,len(p_ids)))
    return losses

def probe_nll(model,tok,**kw):
    out={}
    for cat,items in PROBES.items():
        ls=nll_items(model,tok,items,**kw); out[cat]=_r(sum(ls)/len(ls))
    out["mean"]=_r(sum(out.values())/len(out)); return out

@torch.no_grad()
def generate(model,tok,prompt,max_new=60,**kw):
    ids=encode(prompt,tokenizer=tok); out=[]
    for _ in range(max_new):
        logits,_=forward_x(model,torch.tensor([ids+out]),**kw)
        row=logits[0,-1].clone(); row[PAD]=row[BOS]=row[SEP]=-1e18
        nxt=int(row.argmax())
        if nxt==EOS: break
        out.append(nxt)
    return decode_dsl(out,tok)

COLOURS=[("teal","#00897B"),("pink","#EC407A"),("coral","#FF7043"),
         ("blue","#1E88E5"),("red","#E53935"),("green","#43A047"),
         ("orange","#FB8C00"),("purple","#8E24AA")]
COLOUR_ITEMS=[(f"code:{c} canvas only, nothing else",f"canvas 512 512 {hx}")
              for c,hx in COLOURS]
GEN_COLOUR=[p for p,_ in COLOUR_ITEMS[:4]]

# ---------- 1. hex channels ----------
def hex_channel_report(model,tok,base_nll,base_colour):
    # bottom control per layer: colour prompt+target position e
    # contribution mean|hidden|*||downw row|| sobcheye choto
    bottom={}
    for li in (1,5):
        hs=[]
        for prompt,target in COLOUR_ITEMS:
            ids=encode(prompt,dsl=target,tokenizer=tok)
            _,cap=forward_x(model,torch.tensor([ids]))
            hs.append(cap["layers"][li]["mlp_hidden"][0])
        hid=torch.cat(hs,0)
        contrib=hid.abs().mean(0)*model.layers[li].downw.detach().norm(dim=-1)
        order=torch.argsort(contrib)
        bottom[li]=[int(i) for i in order[:10]]
        print("bottom L",li,bottom[li],flush=True)
    specs=[]  # (name, mlp_scale, gen?)
    for li,cs in ((1,[104,226,273]),(5,[230])):
        for c in cs:
            for f in (0.0,0.5,1.5,2.0):
                specs.append((f"L{li}-ch{c}-scale{f}",{li:[([c],f)]},f==0.0))
    specs.append(("L1-trio-zero",{1:[([104,226,273],0.0)]},True))
    specs.append(("L1-trio-scale0.5",{1:[([104,226,273],0.5)]},False))
    specs.append(("all4-zero",{1:[([104,226,273],0.0)],5:[([230],0.0)]},True))
    specs.append(("all4-scale0.5",{1:[([104,226,273],0.5)],5:[([230],0.5)]},False))
    specs.append(("all4-scale2.0",{1:[([104,226,273],2.0)],5:[([230],2.0)]},False))
    for li in (1,5):
        specs.append((f"L{li}-bottom10-zero-control",{li:[(bottom[li],0.0)]},True))
        specs.append((f"L{li}-bottom1-ch{bottom[li][0]}-zero",{li:[([bottom[li][0]],0.0)]},False))
    variants=[]
    for name,ms,gen in specs:
        nll=probe_nll(model,tok,mlp_scale=ms)
        cl=nll_items(model,tok,COLOUR_ITEMS,mlp_scale=ms)
        row={"variant":name,
             "mlp_scale":{str(k):[[list(c),f] for c,f in v] for k,v in ms.items()},
             "probe_nll":nll,"probe_delta":{c:_r(nll[c]-base_nll[c]) for c in nll},
             "colour_hex_nll_mean":_r(sum(cl)/len(cl)),
             "colour_hex_delta":_r(sum(cl)/len(cl)-base_colour),
             "colour_hex_nll_per_colour":{COLOURS[i][0]:_r(cl[i]) for i in range(len(cl))}}
        if gen:
            row["generation_colour"]={p:generate(model,tok,p,mlp_scale=ms) for p in GEN_COLOUR}
            row["generation_probe"]={p:generate(model,tok,p,mlp_scale=ms) for p in GEN_PROMPTS}
        variants.append(row)
        print(name,"colour_delta",row["colour_hex_delta"],"probe_delta",row["probe_delta"],flush=True)
    return {"bottom10_by_layer":{str(k):v for k,v in bottom.items()},
            "base_colour_hex_nll_mean":_r(base_colour),
            "base_colour_hex_nll_per_colour":{COLOURS[i][0]:_r(v) for i,v in
                enumerate(nll_items(model,tok,COLOUR_ITEMS))},
            "base_generation_colour":{p:generate(model,tok,p) for p in GEN_COLOUR},
            "base_generation_probe":{p:generate(model,tok,p) for p in GEN_PROMPTS},
            "variants":variants}

# ---------- 2. SAE feature-group ----------
def sae_group_report(model,tok,base_nll):
    rows=expanded_prompts()
    residuals,cats,prompt_idx=collect_residuals(model,tok,rows)
    cats_arr=np.array(cats)
    hold_prompts=set(range(0,len(rows),5))
    hold_mask=np.array([p in hold_prompts for p in prompt_idx])
    out={"prompts":len(rows),"positions":len(cats),"features":1024,"k":12,
         "note":"Task I recipe/seed repeat, L0/L2/L4 SAE retrain","layers":{},"groups":[]}
    saes={}
    for li in (0,2,4):
        sae=train_sae(residuals[li][torch.tensor(~hold_mask)],seed=7+li)
        saes[li]=sae
        with torch.no_grad():
            f_all,Xn=sae["encode_all"](residuals[li])
            recon=f_all@sae["Wdec"]
            m=torch.tensor(hold_mask)
            r2=1-float(((Xn[m]-recon[m])**2).sum())/float((Xn[m]**2).sum())
            mean_act=f_all.mean(0); fire=(f_all>0).float().mean(0)
            cat_names=sorted(set(cats))
            stacked=torch.stack([f_all[torch.tensor(cats_arr==c)].mean(0) for c in cat_names])
            share=stacked/stacked.sum(0).clamp_min(1e-9)
            max_share,arg=share.max(0)
        out["layers"][str(li)]={"holdout_r2":_r(r2,4),
            "dead_all":int(((f_all>0).sum(0)==0).sum()),
            "top10_features":[int(i) for i in torch.topk(mean_act,10).indices]}
        print("sae L",li,"holdout_r2",_r(r2,4),flush=True)
        # group specs
        alive=torch.where(fire>0)[0]
        alive_by_act=alive[torch.argsort(mean_act[alive])]
        cand=torch.where(fire>=0.005)[0]
        selective=[int(i) for i in cand[torch.argsort(max_share[cand],descending=True)[:10]]]
        specs=[(f"L{li}-top10-group",[int(i) for i in torch.topk(mean_act,10).indices],True)]
        if li==2:
            specs.append((f"L{li}-top50-group",[int(i) for i in torch.topk(mean_act,50).indices],True))
            specs.append((f"L{li}-selective10-group",selective,True))
            specs.append((f"L{li}-bottom10-alive-control",[int(i) for i in alive_by_act[:10]],False))
            specs.append((f"L{li}-bottom50-alive-control",[int(i) for i in alive_by_act[:50]],True))
        for name,feats,gen in specs:
            kw={"sae_remove":[(li,sae,feats)]}
            nll=probe_nll(model,tok,**kw)
            cl=nll_items(model,tok,COLOUR_ITEMS,**kw)
            row={"group":name,"layer":li,"features":feats,"n_features":len(feats),
                 "mean_act_sum":_r(mean_act[feats].sum(),4),
                 "probe_nll":nll,"probe_delta":{c:_r(nll[c]-base_nll[c]) for c in nll},
                 "colour_hex_delta":_r(sum(cl)/len(cl)-sum(nll_items(model,tok,COLOUR_ITEMS))/len(cl))}
            if gen:
                row["generation_probe"]={p:generate(model,tok,p,**kw) for p in GEN_PROMPTS}
                row["generation_colour"]={p:generate(model,tok,p,**kw) for p in GEN_COLOUR}
            out["groups"].append(row)
            print(name,"probe_delta",row["probe_delta"],"colour_delta",row["colour_hex_delta"],flush=True)
    return out

# ---------- 3. rank-one B alpha0.3 boro probe ----------
def big_probe_items():
    items={c:list(v) for c,v in PROBES.items()}
    for c,hx in COLOURS:
        items["code"].append((f"code:{c} canvas only, nothing else",f"canvas 512 512 {hx}"))
        for s in ("circle","square","triangle","star"):
            items["code"].append((f"code:{c} {s} on white canvas",
                f"canvas 512 512 #FFFFFF\n{s} 256 256 90 {hx}"))
    for a in (17,42,68,97,123,256,431,876):
        for b in (9,38,86,149):
            items["math"].append((f"chat:{a}+{b}?",f"answer {a+b}"))
            items["math"].append((f"chat:{a}x{b%10}?",f"answer {a*(b%10)}"))
    for n in (24,35,44,56,120,560):
        items["formula"].append((f"learn:formula apply: {n} percent of 640 koto, steps shoho bolo",
            f"answer {640*n//100}"))
        items["formula"].append((f"learn:formula apply: lomba {n}, chowra 36 rectangle er area koto, steps shoho bolo",
            f"answer {n*36}"))
        items["formula"].append((f"learn:formula apply: {n} squared koto, steps shoho bolo",
            f"answer {n*n}"))
    for w in ("poster","lighthouse","helicopter","banana","school","river"):
        items["copy"].append((f'learn:copy "{w}"',w))
    for a,b in ((57,83),(42,19),(91,26),(33,77),(64,58)):
        items["copy"].append((f"learn:digit copy: {a}, {b}",f"{a}, {b}"))
    for q,t in (("good morning","Good morning!"),("ki koro","Ami achi, tumi ki koro?"),
                ("tomar nam ki","Ami ChromaCode Agent.")):
        items["chat"].append((f"chat:{q}",t))
    return items

GEN_CHECK=[  # prompt, correct substring (pass check)
    ("chat:97+86?","183"),("chat:68x9?","612"),
    ("learn:formula apply: lomba 47, chowra 38 rectangle er area koto, steps shoho bolo","1786"),
    ("learn:formula apply: 45 percent of 640 koto, steps shoho bolo","288"),
    ("learn:formula apply: 27 squared koto, steps shoho bolo","729"),
    ("learn:formula apply: 14x+19=187 hole x koto, steps shoho bolo","12"),
    ("learn:formula apply: 5/8 of 296 koto, steps shoho bolo","185"),
    ("code:teal canvas only, nothing else","#00897B"),
    ("learn:digit copy: 57, 83","57, 83"),
]

def rankone_alpha03_report(model,tok,out_dir):
    def mean_hidden_resid(cats):
        hs,rs=[],[]
        for cat in cats:
            for prompt,_ in PROBES[cat]:
                ids=encode(prompt,tokenizer=tok)
                _,cap=forward_x(model,torch.tensor([ids]))
                hs.append(cap["layers"][0]["mlp_hidden"][0].mean(0))
                rs.append(cap["layers"][0]["residual_out"][0][-1])
        return torch.stack(hs).mean(0),torch.stack(rs).mean(0)
    fh,fr=mean_hidden_resid(("formula","math"))
    ch,cr=mean_hidden_resid(("chat","code"))
    key=fh-ch; val=fr-cr
    comp=torch.outer(key/key.norm(),val/val.norm())
    m2=clone_model(model)
    with torch.no_grad():
        m2.layers[0].downw.add_(0.3*comp.to(m2.layers[0].downw.dtype))
    path=os.path.join(out_dir,"layer0-rankone-B_rome_contrast-a0.3.ccai2")
    m2.save_ccai2(path)
    items=big_probe_items()
    cats={}
    tot_b=tot_e=tot_n=0
    for cat,its in items.items():
        lb=nll_items(model,tok,its); le=nll_items(m2,tok,its)
        cats[cat]={"n":len(its),"base_nll":_r(sum(lb)/len(lb)),
                   "edit_nll":_r(sum(le)/len(le)),
                   "delta":_r(sum(le)/len(le)-sum(lb)/len(lb)),
                   "items_better":int(sum(1 for a,b in zip(lb,le) if b<a)),
                   "items_worse":int(sum(1 for a,b in zip(lb,le) if b>a))}
        tot_b+=sum(lb); tot_e+=sum(le); tot_n+=len(its)
        print("rankone big",cat,cats[cat],flush=True)
    gens=[]
    for prompt,need in GEN_CHECK:
        gb=generate(model,tok,prompt); ge=generate(m2,tok,prompt)
        gens.append({"prompt":prompt,"correct_contains":need,
                     "base_generation":gb,"base_pass":need in gb,
                     "edit_generation":ge,"edit_pass":need in ge})
    gen_probe={p:{"base":generate(model,tok,p),"edit":generate(m2,tok,p)}
               for p in GEN_PROMPTS}
    overall_delta=tot_e/tot_n-tot_b/tot_n
    worst_cat=max(c["delta"] for c in cats.values())
    base_pass=sum(g["base_pass"] for g in gens); edit_pass=sum(g["edit_pass"] for g in gens)
    keep = overall_delta<0 and worst_cat<=0.02 and edit_pass>=base_pass
    return {"alpha":0.3,"key_norm":_r(key.norm()),"value_norm":_r(val.norm()),
            "key_top_channels":[int(i) for i in torch.argsort(key.abs(),descending=True)[:10]],
            "saved_copy":path,"saved_sha256":sha256(path),
            "big_probe":{"total_items":tot_n,"categories":cats,
                         "base_nll_weighted":_r(tot_b/tot_n),
                         "edit_nll_weighted":_r(tot_e/tot_n),
                         "delta_weighted":_r(overall_delta)},
            "generation_check":gens,"generation_base_pass":base_pass,
            "generation_edit_pass":edit_pass,"generation_probe_prompts":gen_probe,
            "keep_criteria":"overall delta<0 AND worst category delta<=+0.02 AND generation pass edit>=base",
            "verdict":"keep-for-study" if keep else "reject",
            "promotion":"na"}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--json",required=True)
    ap.add_argument("--ckpt",default=BASE); args=ap.parse_args()
    before=sha256(args.ckpt)
    model=ChromaMindV2.load_ccai2(args.ckpt)
    tok=BpeTokenizer.load(model.cfg.vocab)
    base_nll=probe_nll(model,tok); print("base",base_nll,flush=True)
    base_colour=sum(nll_items(model,tok,COLOUR_ITEMS))/len(COLOUR_ITEMS)
    print("base colour hex nll",_r(base_colour),flush=True)
    report={"schema":"chromamind.weight-hex-channel/1",
        "checkpoint_copy":args.ckpt,"sha256_before":before,
        "params":model.param_count(),"base_probe_nll":base_nll,
        "hex_channels":hex_channel_report(model,tok,base_nll,base_colour),
        "sae_feature_groups":sae_group_report(model,tok,base_nll),
        "rankone_b_alpha03":rankone_alpha03_report(model,tok,
            os.path.join(TINYAI_DIR,"weight-editor-experiments"))}
    report["sha256_after"]=sha256(args.ckpt)
    report["original_unchanged"]=before==report["sha256_after"]
    assert report["original_unchanged"]
    with open(args.json,"w",encoding="utf-8") as f:
        json.dump(report,f,indent=1,ensure_ascii=False)
    print("done unchanged",report["original_unchanged"],
          "rankone verdict",report["rankone_b_alpha03"]["verdict"])
if __name__=="__main__": main()
