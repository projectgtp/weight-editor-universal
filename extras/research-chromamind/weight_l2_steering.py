#!/usr/bin/env python3
"""L2 feature subset + SAE steering + covariance-whitened ROME (Task N).
Backup copy only, training touch na, promotion na, CPU 1 thread nice.
1. L2 SAE top50 subset: rank 1-10/11-20/21-30/31-40/41-50 alada,
   cumulative 20/30/40/50 ablation (residual theke feature component bad).
2. SAE steering: formula-direction feature group (L2, formula mean_act
   minus onno category max) scale factor 0/0.5/1.5/2/3 (existing f_i
   scale) + additive direction vector alpha +/-0.5/1/2, random group
   control (same size, seed fixed).
3. Covariance-whitened ROME ekbar: L0 downw, key=formula+math hidden
   mean - chat+code, value=residual contrast (Task G/L er-i), key ke
   C^-1 diye whiten (C = expanded prompt L0 mlp_hidden covariance,
   ridge), unit-Frobenius outer, alpha=0.3. Boro probe 151 item,
   criteria Task L er-i: overall delta<0 AND worst cat <=+0.02 AND
   generation pass edit>=base. Fail = direction-edit line bondho.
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
from weight_hex_channel import COLOURS,COLOUR_ITEMS,GEN_COLOUR,big_probe_items,GEN_CHECK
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
def forward_x(model,ids,sae_ops=None,steer=None):
    """sae_ops [(layer,sae,feats,factor)] factor=0 remove, 1 no-op,
    >1 amplify existing f_i component. steer [(layer,vector)] additive
    residual_out e jog (sob position)."""
    sae_ops=sae_ops or []; steer=steer or []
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
        x=x+hidden@blk.downw
        for layer,sae,feats,factor in sae_ops:
            if li==layer and factor!=1.0:
                Xn=(x[0]-sae["mean"])/sae["scale"]
                pre=Xn@sae["Wenc"]+sae["benc"]
                topv,topi=torch.topk(F.relu(pre),sae["k"],dim=1)
                f=torch.zeros_like(pre).scatter(1,topi,topv)
                x=x+((factor-1.0)*f[:,feats]*sae["scale"])@sae["Wdec"][feats].unsqueeze(0)
        for layer,vec in steer:
            if li==layer:
                x=x+vec.view(1,1,-1)
        cap["layers"].append({"mlp_hidden":hidden.clone(),"residual_out":x.clone()})
    xf=_rms(x,model.finalRmsw)
    return xf@model.tokEmb.T+model.headb,cap

def nll_items(model,tok,items,**kw):
    out=[]
    for prompt,target in items:
        p_ids=encode(prompt,tokenizer=tok)
        ids=encode(prompt,dsl=target,tokenizer=tok)
        logits,_=forward_x(model,torch.tensor([ids]),**kw)
        out.append(target_nll(logits,ids,len(p_ids)))
    return out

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

def eval_variant(model,tok,base_nll,base_colour,gen=True,**kw):
    nll=probe_nll(model,tok,**kw)
    cl=nll_items(model,tok,COLOUR_ITEMS,**kw)
    row={"probe_nll":nll,"probe_delta":{c:_r(nll[c]-base_nll[c]) for c in nll},
         "colour_hex_nll_mean":_r(sum(cl)/len(cl)),
         "colour_hex_delta":_r(sum(cl)/len(cl)-base_colour)}
    if gen:
        row["generation_colour"]={p:generate(model,tok,p,**kw) for p in GEN_COLOUR}
        row["generation_probe"]={p:generate(model,tok,p,**kw) for p in GEN_PROMPTS}
        row["generation_check"]={p:generate(model,tok,p,**kw) for p,_ in GEN_CHECK}
    return row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--json",required=True)
    ap.add_argument("--ckpt",default=BASE); args=ap.parse_args()
    before=sha256(args.ckpt)
    model=ChromaMindV2.load_ccai2(args.ckpt)
    tok=BpeTokenizer.load(model.cfg.vocab)
    base_nll=probe_nll(model,tok)
    base_colour=sum(nll_items(model,tok,COLOUR_ITEMS))/len(COLOUR_ITEMS)
    print("base",base_nll,"colour",_r(base_colour),flush=True)
    report={"schema":"chromamind.weight-l2-steering/1","checkpoint_copy":args.ckpt,
            "sha256_before":before,"params":model.param_count(),
            "base_probe_nll":base_nll,"base_colour_hex_nll_mean":_r(base_colour),
            "base_generation_colour":{p:generate(model,tok,p) for p in GEN_COLOUR},
            "base_generation_probe":{p:generate(model,tok,p) for p in GEN_PROMPTS},
            "base_generation_check":{p:generate(model,tok,p) for p,_ in GEN_CHECK}}

    # SAE L2 retrain Task I/L recipe seed 7+2=9
    rows=expanded_prompts()
    residuals,cats,prompt_idx=collect_residuals(model,tok,rows)
    cats_arr=np.array(cats)
    hold_mask=np.array([p in set(range(0,len(rows),5)) for p in prompt_idx])
    sae=train_sae(residuals[2][torch.tensor(~hold_mask)],seed=9)
    with torch.no_grad():
        f_all,Xn=sae["encode_all"](residuals[2])
        recon=f_all@sae["Wdec"]; m=torch.tensor(hold_mask)
        r2=1-float(((Xn[m]-recon[m])**2).sum())/float((Xn[m]**2).sum())
        mean_act=f_all.mean(0); fire=(f_all>0).float().mean(0)
        cat_names=sorted(set(cats))
        cat_mean={c:f_all[torch.tensor(cats_arr==c)].mean(0) for c in cat_names}
    top50=[int(i) for i in torch.topk(mean_act,50).indices]
    print("L2 sae holdout_r2",_r(r2),"top10",top50[:10],flush=True)
    report["sae_l2"]={"holdout_r2":_r(r2),"dead_all":int(((f_all>0).sum(0)==0).sum()),
                      "prompts":len(rows),"positions":len(cats),"top50_features":top50,
                      "top50_mean_act":[_r(mean_act[i]) for i in top50]}

    # 1. subset ablation
    subsets=[]
    specs=[("rank1-10",top50[0:10]),("rank11-20",top50[10:20]),
           ("rank21-30",top50[20:30]),("rank31-40",top50[30:40]),
           ("rank41-50",top50[40:50]),
           ("cumulative20",top50[:20]),("cumulative30",top50[:30]),
           ("cumulative40",top50[:40]),("cumulative50",top50[:50])]
    for name,feats in specs:
        row={"subset":name,"features":feats,"n_features":len(feats),
             "mean_act_sum":_r(mean_act[feats].sum())}
        row.update(eval_variant(model,tok,base_nll,base_colour,
                                sae_ops=[(2,sae,feats,0.0)]))
        subsets.append(row)
        print(name,"probe_delta",row["probe_delta"],"colour_delta",
              row["colour_hex_delta"],flush=True)
    report["l2_subset_ablation"]=subsets

    # 2. steering: formula direction group
    others=torch.stack([cat_mean[c] for c in cat_names if c!="formula"])
    formula_score=cat_mean["formula"]-others.max(0).values
    cand=torch.where(fire>=0.005)[0]
    group=[int(i) for i in cand[torch.argsort(formula_score[cand],descending=True)[:10]]]
    # random control: alive feature theke seed 123, group baad
    alive=[int(i) for i in torch.where(fire>0)[0] if int(i) not in group]
    rng=np.random.RandomState(123)
    random_group=sorted(int(i) for i in rng.choice(alive,size=10,replace=False))
    # additive direction: score-weighted decoder sum, unit norm
    w=formula_score[group].clamp_min(0)
    direction=(w.unsqueeze(1)*sae["Wdec"][group]).sum(0)
    direction=direction/direction.norm()
    wr=torch.ones(10)
    rand_direction=(wr.unsqueeze(1)*sae["Wdec"][random_group]).sum(0)
    rand_direction=rand_direction/rand_direction.norm()
    # L2 residual norm scale reference
    resid_norm=float(residuals[2].norm(dim=1).mean())
    steer_out={"formula_group_features":group,
        "formula_group_score":[_r(formula_score[i]) for i in group],
        "formula_group_cat_mean_act":{c:[_r(cat_mean[c][i]) for i in group] for c in cat_names},
        "random_control_features":random_group,
        "l2_residual_mean_norm":_r(resid_norm,3),
        "direction_cosine_random":_r(float(direction@rand_direction)),
        "variants":[]}
    print("formula group",group,"random",random_group,"resid_norm",_r(resid_norm,3),flush=True)
    steer_specs=[]
    for factor in (0.0,0.5,1.5,2.0,3.0):
        steer_specs.append((f"formula-group-scale{factor}",
                            {"sae_ops":[(2,sae,group,factor)]}))
    for alpha in (-2.0,-1.0,-0.5,0.5,1.0,2.0):
        steer_specs.append((f"formula-direction-add{alpha:+.1f}",
                            {"steer":[(2,alpha*direction)]}))
    for factor in (0.0,2.0,3.0):
        steer_specs.append((f"random-group-scale{factor}-control",
                            {"sae_ops":[(2,sae,random_group,factor)]}))
    for alpha in (-2.0,2.0):
        steer_specs.append((f"random-direction-add{alpha:+.1f}-control",
                            {"steer":[(2,alpha*rand_direction)]}))
    for name,kw in steer_specs:
        row={"variant":name}
        row.update(eval_variant(model,tok,base_nll,base_colour,**kw))
        # generation pass count GEN_CHECK
        row["generation_check_pass"]=int(sum(
            need in row["generation_check"][p] for p,need in GEN_CHECK))
        steer_out["variants"].append(row)
        print(name,"probe_delta",row["probe_delta"],"colour_delta",
              row["colour_hex_delta"],"gen_pass",row["generation_check_pass"],flush=True)
    report["sae_steering"]=steer_out

    # 3. covariance-whitened ROME ekbar alpha 0.3
    def mean_hidden_resid(cat_list):
        hs,rs=[],[]
        for cat in cat_list:
            for prompt,_ in PROBES[cat]:
                ids=encode(prompt,tokenizer=tok)
                _,cap=forward_x(model,torch.tensor([ids]))
                hs.append(cap["layers"][0]["mlp_hidden"][0].mean(0))
                rs.append(cap["layers"][0]["residual_out"][0][-1])
        return torch.stack(hs).mean(0),torch.stack(rs).mean(0)
    fh,fr=mean_hidden_resid(("formula","math"))
    ch,cr=mean_hidden_resid(("chat","code"))
    key=fh-ch; val=fr-cr
    # covariance: expanded prompt L0 mlp_hidden sob position
    hs=[]
    for cat,prompt,target in rows:
        ids=encode(prompt,dsl=target,tokenizer=tok) if target else encode(prompt,tokenizer=tok)
        _,cap=forward_x(model,torch.tensor([ids]))
        hs.append(cap["layers"][0]["mlp_hidden"][0])
    H=torch.cat(hs,0).double()
    Hc=H-H.mean(0,keepdim=True)
    C=(Hc.T@Hc)/(H.shape[0]-1)
    ridge=float(torch.trace(C)/C.shape[0])*0.01
    C_reg=C+ridge*torch.eye(C.shape[0],dtype=torch.float64)
    evals=torch.linalg.eigvalsh(C_reg)
    whitened=torch.linalg.solve(C_reg,key.double()).float()
    comp=torch.outer(whitened/whitened.norm(),val/val.norm())
    m2=clone_model(model)
    with torch.no_grad():
        m2.layers[0].downw.add_(0.3*comp.to(m2.layers[0].downw.dtype))
    out_path=os.path.join(TINYAI_DIR,"weight-editor-experiments",
                          "layer0-rankone-C_whitened-a0.3.ccai2")
    m2.save_ccai2(out_path)
    items=big_probe_items(); cats_out={}
    tot_b=tot_e=tot_n=0
    for cat,its in items.items():
        lb=nll_items(model,tok,its); le=nll_items(m2,tok,its)
        cats_out[cat]={"n":len(its),"base_nll":_r(sum(lb)/len(lb)),
            "edit_nll":_r(sum(le)/len(le)),
            "delta":_r(sum(le)/len(le)-sum(lb)/len(lb)),
            "items_better":int(sum(1 for a,b in zip(lb,le) if b<a)),
            "items_worse":int(sum(1 for a,b in zip(lb,le) if b>a))}
        tot_b+=sum(lb); tot_e+=sum(le); tot_n+=len(its)
        print("whitened big",cat,cats_out[cat],flush=True)
    gens=[]
    for prompt,need in GEN_CHECK:
        gb=generate(model,tok,prompt); ge=generate(m2,tok,prompt)
        gens.append({"prompt":prompt,"correct_contains":need,
                     "base_generation":gb,"base_pass":need in gb,
                     "edit_generation":ge,"edit_pass":need in ge})
    overall=tot_e/tot_n-tot_b/tot_n
    worst=max(c["delta"] for c in cats_out.values())
    base_pass=sum(g["base_pass"] for g in gens); edit_pass=sum(g["edit_pass"] for g in gens)
    keep=overall<0 and worst<=0.02 and edit_pass>=base_pass
    report["whitened_rome"]={
        "alpha":0.3,"cov_positions":int(H.shape[0]),"cov_dim":int(H.shape[1]),
        "ridge":_r(ridge,6),"cov_eig_min":_r(evals.min(),6),
        "cov_eig_max":_r(evals.max(),4),
        "key_norm":_r(key.norm()),"value_norm":_r(val.norm()),
        "whitened_key_norm":_r(whitened.norm()),
        "cosine_key_whitened":_r(float(F.cosine_similarity(key,whitened,dim=0))),
        "key_top_channels":[int(i) for i in torch.argsort(key.abs(),descending=True)[:10]],
        "whitened_top_channels":[int(i) for i in torch.argsort(whitened.abs(),descending=True)[:10]],
        "saved_copy":out_path,"saved_sha256":sha256(out_path),
        "big_probe":{"total_items":tot_n,"categories":cats_out,
                     "base_nll_weighted":_r(tot_b/tot_n),
                     "edit_nll_weighted":_r(tot_e/tot_n),
                     "delta_weighted":_r(overall),"worst_category_delta":_r(worst)},
        "generation_check":gens,"generation_base_pass":base_pass,
        "generation_edit_pass":edit_pass,
        "keep_criteria":"overall delta<0 AND worst category delta<=+0.02 AND generation pass edit>=base (Task L criteria)",
        "verdict":"keep-for-study" if keep else "reject-direction-edit-line-bondho",
        "promotion":"na"}
    print("whitened verdict",report["whitened_rome"]["verdict"],
          "overall",_r(overall),"worst",_r(worst),
          "gen",base_pass,edit_pass,flush=True)

    report["sha256_after"]=sha256(args.ckpt)
    report["original_unchanged"]=before==report["sha256_after"]
    assert report["original_unchanged"]
    with open(args.json,"w",encoding="utf-8") as f:
        json.dump(report,f,indent=1,ensure_ascii=False)
    print("done unchanged",report["original_unchanged"])
if __name__=="__main__": main()
