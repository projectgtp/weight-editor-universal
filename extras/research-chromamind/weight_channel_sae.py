#!/usr/bin/env python3
"""Channel/feature deep-dive (Task I, boss order 2026-12-28).

Backup copy only, training touch na, promotion na, CPU 1 thread.
1. L0 MLP ch123/35/91 individual ablation + scale sweep,
   bottom-channel control, probe NLL + generation exact.
2. H1 colour->MLP hex handoff: colour pair e corrupt run e
   clean L0H1 prompt head_out patch, tarpor per-layer MLP
   channel diff (patched-corrupt vs clean-corrupt) + logit lens
   pre-hex position e hex token rank/prob clean/corrupt/patched.
3. Choto TopK SAE (1024 feature, k=12) L0/L2/L4 residual_out e,
   expanded deterministic probe prompt activation diye train
   (torch, minibatch), holdout R2, dead feature %, category
   selectivity (label hint matro), top feature ablation causal
   check probe NLL + generation, control feature shoho.
Original hash age-pore verify.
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
from weight_activation import forward_capture,target_nll,token_text
from weight_editor import PROBES
from weight_layer0_circuit import forward_int,probe_nll_int,generate_int,GEN_PROMPTS,_rms
torch.set_num_threads(1)
BASE=os.path.join(TINYAI_DIR,"weight-editor-experiments","backup-base-v943-step3000.ccai2")

def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def _r(x,nd=4):
    x=float(x); return round(x,nd) if math.isfinite(x) else None

# ---------- expanded probe prompts for SAE ----------
def expanded_prompts():
    rows=[]  # (cat,prompt,target_or_None)
    for cat,items in PROBES.items():
        for p,t in items: rows.append((cat,p,t))
    colours=[("teal","#00897B"),("pink","#EC407A"),("coral","#FF7043"),
             ("blue","#1E88E5"),("red","#E53935"),("green","#43A047"),
             ("orange","#FB8C00"),("purple","#8E24AA")]
    shapes=["circle","square","triangle","star","house","tree","sun","moon"]
    for c,hx in colours:
        rows.append(("code",f"code:{c} canvas only, nothing else",f"canvas 512 512 {hx}"))
        for s in shapes[:4]:
            rows.append(("code",f"code:{c} {s} on white canvas",f"canvas 512 512 #FFFFFF\n{s} 256 256 90 {hx}"))
    for a in (17,42,68,97,123,256,431,876):
        for b in (9,38,86,149):
            rows.append(("math",f"chat:{a}+{b}?",None))
            rows.append(("math",f"chat:{a}x{b%10}?",None))
    for n in (24,35,44,56,120,560):
        rows.append(("formula",f"learn:formula apply: {n} percent of 640 koto, steps shoho bolo",None))
        rows.append(("formula",f"learn:formula apply: lomba {n}, chowra 36 rectangle er area koto, steps shoho bolo",None))
        rows.append(("formula",f"learn:formula apply: {n} squared koto, steps shoho bolo",None))
    for w in ("poster","lighthouse","helicopter","banana","school","river"):
        rows.append(("copy",f'learn:copy "{w}"',w))
    for a,b in ((57,83),(42,19),(91,26),(33,77),(64,58)):
        rows.append(("copy",f"learn:digit copy: {a}, {b}",f"{a}, {b}"))
    for q in ("hi","tumi ke","how is your day","good morning","ki koro","tomar nam ki"):
        rows.append(("chat",f"chat:{q}",None))
    return rows

# ---------- 1. channel individual ----------
def channel_report(model,tok,base_nll):
    # contribution ranking (math+copy prompt, Task G same method)
    hiddens=[]
    for cat in ("math","copy"):
        for prompt,target in PROBES[cat]:
            ids=encode(prompt,tokenizer=tok)
            _,cap=forward_int(model,torch.tensor([ids]))
            hiddens.append(cap["layers"][0]["mlp_hidden"][0])
    hid=torch.cat(hiddens,0)
    down_norm=model.layers[0].downw.detach().norm(dim=-1)
    contrib=hid.abs().mean(0)*down_norm
    order=torch.argsort(contrib,descending=True)
    bottom=[int(i) for i in order[-10:]]
    # category mean_abs hidden, prompt+target positions
    cat_hid={}
    for cat,items in PROBES.items():
        hs=[]
        for prompt,target in items:
            ids=encode(prompt,dsl=target,tokenizer=tok)
            _,cap=forward_int(model,torch.tensor([ids]))
            hs.append(cap["layers"][0]["mlp_hidden"][0])
        cat_hid[cat]=torch.cat(hs,0)
    chans=[123,35,91]
    info=[]
    for c in chans+bottom[:3]:
        info.append({"channel":c,"contrib_rank":int((order==c).nonzero()[0])+1,
            "contrib":_r(contrib[c],6),"downw_row_norm":_r(down_norm[c]),
            "gatew_row_norm":_r(model.layers[0].gatew.detach()[:,c].norm()),
            "upw_row_norm":_r(model.layers[0].upw.detach()[:,c].norm()),
            "cat_mean_abs_hidden":{cat:_r(cat_hid[cat][:,c].abs().mean(),4) for cat in PROBES},
            "cat_max_abs_hidden":{cat:_r(cat_hid[cat][:,c].abs().max(),3) for cat in PROBES}})
    variants=[]
    specs=[]
    for c in chans:
        for f in (0.0,0.5,1.5,2.0): specs.append((f"ch{c}-scale{f}",[c],f))
    specs.append(("ch123+35+91-zero",chans,0.0))
    specs.append(("bottom10-zero-control",bottom,0.0))
    specs.append((f"bottom1-ch{bottom[-1]}-zero",[bottom[-1]],0.0))
    for name,cs,f in specs:
        nll=probe_nll_int(model,tok,mlp_scale={0:(cs,f)})
        variants.append({"variant":name,"channels":cs,"factor":f,"nll":nll,
            "delta":{c:_r(nll[c]-base_nll[c]) for c in nll}})
        print(name,variants[-1]["delta"],flush=True)
    gens={}
    for name,cs,f in [("base",[],1.0)]+[(f"ch{c}-zero",[c],0.0) for c in chans]+[
            ("ch123-scale2.0",[123],2.0),("bottom10-zero-control",bottom,0.0)]:
        kw={} if name=="base" else {"mlp_scale":{0:(cs,f)}}
        gens[name]={p:generate_int(model,tok,p,**kw) for p in GEN_PROMPTS}
    return {"selection_positions":int(hid.shape[0]),"bottom10":bottom,
            "channel_info":info,"variants":variants,"generation":gens}

# ---------- 2. H1 colour -> hex handoff ----------
COLOUR_PAIRS=[
    # clean, corrupt, clean hex (token length check script e)
    ("teal","pink","#00897B"),("pink","teal","#EC407A"),
    ("coral","teal","#FF7043"),("blue","pink","#1E88E5"),
]
def lens_at(model,resid,pos,token_id):
    xf=_rms(resid,model.finalRmsw)
    lg=(xf@model.tokEmb.T+model.headb)[0,pos]
    lp=torch.log_softmax(lg.float(),-1)
    rank=int((lp>lp[token_id]).sum())+1
    top=torch.topk(lp,3)
    return {"rank":rank,"prob":_r(math.exp(float(lp[token_id])),6),
            "top3":[{"text":token_text_cache[i],"prob":_r(math.exp(float(v)),4)}
                    for v,i in zip(top.values,top.indices.tolist())]}
token_text_cache={}
def handoff_report(model,tok):
    global token_text_cache
    token_text_cache={i:token_text(tok,i) for i in range(model.cfg.vocab)}
    out=[]
    for clean_c,corrupt_c,hexv in COLOUR_PAIRS:
        cp=f"code:{clean_c} canvas only, nothing else"
        xp=f"code:{corrupt_c} canvas only, nothing else"
        target=f"canvas 512 512 {hexv}"
        c_ids=encode(cp,dsl=target,tokenizer=tok)
        x_ids=encode(xp,dsl=target,tokenizer=tok)
        plen=len(encode(cp,tokenizer=tok)); xplen=len(encode(xp,tokenizer=tok))
        row={"clean_colour":clean_c,"corrupt_colour":corrupt_c,"hex":hexv,
             "clean_prompt":cp,"corrupt_prompt":xp,"target":target,
             "clean_tokens":len(c_ids),"corrupt_tokens":len(x_ids),
             "prompt_tokens":plen}
        if len(c_ids)!=len(x_ids) or plen!=xplen:
            row["skipped"]="token length mile nai"; out.append(row); continue
        # hex first token position in target: decode cumulative
        hex_pos=None; hex_tok=None
        for i,tid in enumerate(c_ids):
            if hexv[:3] in decode_dsl(c_ids[:i+1],tok) or \
               decode_dsl(c_ids[:i+1],tok).rstrip().endswith(hexv[:2]):
                hex_pos=i; hex_tok=tid; break
        if hex_pos is None:  # fallback: token containing '#'
            for i,tid in enumerate(c_ids):
                if "#" in token_text_cache[tid]: hex_pos,hex_tok=i,tid;break
        row["hex_token_pos"]=hex_pos; row["hex_token_id"]=hex_tok
        row["hex_token_text"]=token_text_cache[hex_tok]
        row["pre_hex_pos"]=hex_pos-1
        c_logits,c_cap=forward_int(model,torch.tensor([c_ids]))
        x_logits,x_cap=forward_int(model,torch.tensor([x_ids]))
        # patch L0H1 prompt positions clean -> corrupt
        repl=x_cap["layers"][0]["head_out"][1].clone()
        repl[:plen]=c_cap["layers"][0]["head_out"][1][:plen]
        p_logits,p_cap=forward_int(model,torch.tensor([x_ids]),
                                   head_patch={(0,1):repl})
        cn=target_nll(c_logits,c_ids,plen); xn=target_nll(x_logits,x_ids,plen)
        pn=target_nll(p_logits,x_ids,plen)
        row.update({"clean_nll":_r(cn),"corrupt_nll":_r(xn),"patched_nll":_r(pn),
                    "recovery":_r((xn-pn)/(xn-cn)) if abs(xn-cn)>1e-9 else None})
        # generation patched: head_patch prottek step e lagbe -- prompt-only
        # patch generation e position shift hoy, tai teacher-forcing-i proof;
        # generation clean/corrupt base matro
        row["generation_clean"]=generate_int(model,tok,cp)
        row["generation_corrupt"]=generate_int(model,tok,xp)
        layers=[]
        for li in range(model.cfg.n_layer):
            ch=c_cap["layers"][li]["mlp_hidden"][0]
            xh=x_cap["layers"][li]["mlp_hidden"][0]
            ph=p_cap["layers"][li]["mlp_hidden"][0]
            # prompt position channel diff
            d_clean=(ch[:plen]-xh[:plen]).abs().mean(0)
            d_patch=(ph[:plen]-xh[:plen]).abs().mean(0)
            cos=float(F.cosine_similarity(d_clean,d_patch,dim=0))
            top=torch.topk(d_patch,5)
            # pre-hex position diff
            d_pre=(ph[hex_pos-1]-xh[hex_pos-1]).abs()
            top_pre=torch.topk(d_pre,5)
            layers.append({"layer":li,
                "mlp_hidden_diff_norm_prompt":_r((ph[:plen]-xh[:plen]).norm(dim=-1).mean()),
                "mlp_hidden_clean_diff_norm_prompt":_r((ch[:plen]-xh[:plen]).norm(dim=-1).mean()),
                "channel_diff_cosine_patch_vs_clean":_r(cos),
                "top_channels_prompt":[{"channel":int(i),"mean_abs_diff":_r(v,4),
                    "clean_mean_abs_diff":_r(d_clean[i],4)} for v,i in zip(top.values,top.indices)],
                "top_channels_pre_hex":[{"channel":int(i),"abs_diff":_r(v,4)}
                    for v,i in zip(top_pre.values,top_pre.indices)],
                "residual_diff_norm_pre_hex":_r((p_cap["layers"][li]["residual_out"][0,hex_pos-1]
                    -x_cap["layers"][li]["residual_out"][0,hex_pos-1]).norm()),
                "lens_hex_clean":lens_at(model,c_cap["layers"][li]["residual_out"],hex_pos-1,hex_tok),
                "lens_hex_corrupt":lens_at(model,x_cap["layers"][li]["residual_out"],hex_pos-1,hex_tok),
                "lens_hex_patched":lens_at(model,p_cap["layers"][li]["residual_out"],hex_pos-1,hex_tok)})
        row["layers"]=layers
        out.append(row)
        print("handoff",clean_c,corrupt_c,"recovery",row["recovery"],
              "lens patched rank",[l["lens_hex_patched"]["rank"] for l in layers],flush=True)
    return out

# ---------- 3. SAE ----------
def collect_residuals(model,tok,rows):
    data={li:[] for li in (0,2,4)}; cats=[]; prompt_idx=[]
    for pi,(cat,prompt,target) in enumerate(rows):
        ids=encode(prompt,dsl=target,tokenizer=tok) if target else encode(prompt,tokenizer=tok)
        _,cap=forward_capture(model,torch.tensor([ids]))
        for li in data: data[li].append(cap["layers"][li]["residual_out"][0])
        cats += [cat]*len(ids); prompt_idx += [pi]*len(ids)
    return {li:torch.cat(v,0) for li,v in data.items()},cats,prompt_idx

def train_sae(X,seed=7,features=1024,k=12,steps=1200,batch=256):
    g=torch.Generator().manual_seed(seed)
    mean=X.mean(0,keepdim=True); Xc=X-mean
    scale=float(Xc.pow(2).mean().sqrt())  # per-element RMS
    Xn=Xc/scale
    d=X.shape[1]
    Wdec=torch.randn(features,d,generator=g)*0.05
    Wdec=F.normalize(Wdec,dim=1)
    Wenc=(Wdec.T.clone()*0.5).requires_grad_(True)
    benc=torch.zeros(features,requires_grad=True)
    Wdec_p=Wdec.clone().requires_grad_(True)
    opt=torch.optim.Adam([Wenc,benc,Wdec_p],lr=2e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps)
    n=Xn.shape[0]
    for step in range(steps):
        idx=torch.randint(0,n,(batch,),generator=g)
        x=Xn[idx]
        pre=x@Wenc+benc
        topv,topi=torch.topk(F.relu(pre),k,dim=1)
        f=torch.zeros_like(pre).scatter(1,topi,topv)
        dec=F.normalize(Wdec_p,dim=1)
        recon=f@dec
        loss=((recon-x)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        dec=F.normalize(Wdec_p,dim=1)
        def encode_all(Z):
            Zn=(Z-mean)/scale
            pre=Zn@Wenc+benc
            topv,topi=torch.topk(F.relu(pre),k,dim=1)
            f=torch.zeros_like(pre).scatter(1,topi,topv)
            return f,Zn
        f,Xn_all=encode_all(X)
        recon=f@dec
        ss_res=float(((Xn_all-recon)**2).sum()); ss_tot=float((Xn_all**2).sum())
        r2=1-ss_res/ss_tot
        active=(f>0)
        dead=int((active.sum(0)==0).sum())
        l0=float(active.float().sum(1).mean())
    return {"mean":mean,"scale":scale,"Wenc":Wenc.detach(),"benc":benc.detach(),
            "Wdec":dec.detach(),"k":k,"features":features,
            "train_r2":r2,"dead":dead,"l0":l0,"encode_all":encode_all}

def sae_report(model,tok,base_nll):
    rows=expanded_prompts()
    residuals,cats,prompt_idx=collect_residuals(model,tok,rows)
    cats_arr=np.array(cats); pidx=np.array(prompt_idx)
    # holdout: every 5th prompt
    hold_prompts=set(range(0,len(rows),5))
    hold_mask=np.array([p in hold_prompts for p in prompt_idx])
    print("sae positions",len(cats),"prompts",len(rows),"holdout pos",int(hold_mask.sum()),flush=True)
    out={"prompts":len(rows),"positions":len(cats),
         "positions_by_category":{c:int((cats_arr==c).sum()) for c in sorted(set(cats))},
         "holdout_prompts":len(hold_prompts),"holdout_positions":int(hold_mask.sum()),
         "features":1024,"k":12,"steps":1200,"batch":256,"layers":{}}
    saes={}
    for li in (0,2,4):
        X=residuals[li]
        train_mask=~hold_mask
        sae=train_sae(X[torch.tensor(train_mask)],seed=7+li)
        saes[li]=sae
        with torch.no_grad():
            f_all,Xn=sae["encode_all"](X)
            recon=f_all@sae["Wdec"]
            def r2(mask):
                m=torch.tensor(mask)
                return 1-float(((Xn[m]-recon[m])**2).sum())/float((Xn[m]**2).sum())
            dead_all=int(((f_all>0).sum(0)==0).sum())
            mean_act=f_all.mean(0); fire=(f_all>0).float().mean(0)
            # category selectivity
            cat_names=sorted(set(cats)); cat_mean={}
            for c in cat_names:
                m=torch.tensor(cats_arr==c); cat_mean[c]=f_all[m].mean(0)
            stacked=torch.stack([cat_mean[c] for c in cat_names])  # [C,F]
            share=stacked/stacked.sum(0).clamp_min(1e-9)
            max_share,arg=share.max(0)
            top=torch.topk(mean_act,10)
            top_feats=[]
            for v,i in zip(top.values,top.indices):
                i=int(i)
                top_feats.append({"feature":i,"mean_act":_r(v,4),
                    "fire_frac":_r(fire[i],4),
                    "top_category":cat_names[int(arg[i])],
                    "top_category_share":_r(max_share[i],3),
                    "cat_mean_act":{c:_r(cat_mean[c][i],4) for c in cat_names}})
            # most selective among features firing >=0.5%
            cand=torch.where(fire>=0.005)[0]
            sel_order=cand[torch.argsort(max_share[cand],descending=True)[:5]]
            selective=[{"feature":int(i),"top_category":cat_names[int(arg[i])],
                "share":_r(max_share[i],3),"fire_frac":_r(fire[i],4),
                "mean_act":_r(mean_act[i],4)} for i in sel_order]
        out["layers"][str(li)]={
            "residual_rms_per_element":_r(sae["scale"],4),
            "train_r2":_r(sae["train_r2"],4),"holdout_r2":_r(r2(hold_mask),4),
            "all_r2":_r(r2(np.ones(len(cats),bool)),4),
            "dead_features_train":sae["dead"],"dead_features_all":dead_all,
            "dead_frac_all":_r(dead_all/1024,4),"mean_l0":_r(sae["l0"],2),
            "top_features":top_feats,"most_selective":selective}
        print("sae layer",li,out["layers"][str(li)]["train_r2"],
              out["layers"][str(li)]["holdout_r2"],"dead",dead_all,flush=True)
    # causal feature ablation at L2: top3 mean_act + control low-fire feature
    li=2; sae=saes[li]
    with torch.no_grad():
        f_all,_=sae["encode_all"](residuals[li])
        mean_act=f_all.mean(0); fire=(f_all>0).float().mean(0)
        top3=[int(i) for i in torch.topk(mean_act,3).indices]
        # control: feature firing rarely but non-dead, mean_act near median of alive
        alive=torch.where(fire>0)[0]
        med=float(mean_act[alive].median())
        control=int(alive[torch.argmin((mean_act[alive]-med).abs())])
    abl=[]
    for feat in top3+[control]:
        nll=probe_nll_sae(model,tok,li,sae,feat)
        gens={p:generate_sae(model,tok,p,li,sae,feat) for p in GEN_PROMPTS}
        abl.append({"feature":feat,"role":"top" if feat in top3 else "control_median",
            "mean_act":_r(mean_act[feat],4),"fire_frac":_r(fire[feat],4),
            "nll":nll,"delta":{c:_r(nll[c]-base_nll[c]) for c in nll},
            "generation":gens})
        print("sae ablate",feat,abl[-1]["delta"],flush=True)
    out["feature_ablation_layer"]=li; out["feature_ablation"]=abl
    out["generation_base"]={p:generate_int(model,tok,p) for p in GEN_PROMPTS}
    return out

@torch.no_grad()
def forward_sae(model,ids,layer,sae,feat):
    """forward_int + residual_out[layer] theke SAE feature component
    f_feat * scale * Wdec[feat] bad (f topk encoding theke)."""
    cfg,d,h=model.cfg,model.cfg.d_model,model.cfg.n_head; hd=d//h
    t=ids.shape[1]; x=model.tokEmb[ids]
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
        if li==layer:
            Xn=(x[0]-sae["mean"])/sae["scale"]
            pre=Xn@sae["Wenc"]+sae["benc"]
            topv,topi=torch.topk(F.relu(pre),sae["k"],dim=1)
            f=torch.zeros_like(pre).scatter(1,topi,topv)
            x=x-(f[:,feat:feat+1]*sae["scale"])@sae["Wdec"][feat:feat+1].unsqueeze(0)
    xf=_rms(x,model.finalRmsw)
    return xf@model.tokEmb.T+model.headb

def probe_nll_sae(model,tok,layer,sae,feat):
    out={}
    for cat,items in PROBES.items():
        losses=[]
        for prompt,target in items:
            p_ids=encode(prompt,tokenizer=tok)
            ids=encode(prompt,dsl=target,tokenizer=tok)
            logits=forward_sae(model,torch.tensor([ids]),layer,sae,feat)
            losses.append(target_nll(logits,ids,len(p_ids)))
        out[cat]=_r(sum(losses)/len(losses))
    out["mean"]=_r(sum(out.values())/len(out)); return out

@torch.no_grad()
def generate_sae(model,tok,prompt,layer,sae,feat,max_new=60):
    ids=encode(prompt,tokenizer=tok); out=[]
    for _ in range(max_new):
        logits=forward_sae(model,torch.tensor([ids+out]),layer,sae,feat)
        row=logits[0,-1].clone(); row[PAD]=row[BOS]=row[SEP]=-1e18
        nxt=int(row.argmax())
        if nxt==EOS: break
        out.append(nxt)
    return decode_dsl(out,tok)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--json",required=True)
    ap.add_argument("--ckpt",default=BASE); args=ap.parse_args()
    before=sha256(args.ckpt)
    model=ChromaMindV2.load_ccai2(args.ckpt)
    tok=BpeTokenizer.load(model.cfg.vocab)
    base_nll=probe_nll_int(model,tok); print("base",base_nll,flush=True)
    report={"schema":"chromamind.weight-channel-sae/1",
        "checkpoint_copy":args.ckpt,"sha256_before":before,
        "params":model.param_count(),"base_probe_nll":base_nll,
        "channel_individual":channel_report(model,tok,base_nll),
        "h1_colour_hex_handoff":handoff_report(model,tok),
        "sae":sae_report(model,tok,base_nll)}
    report["sha256_after"]=sha256(args.ckpt)
    report["original_unchanged"]=before==report["sha256_after"]
    assert report["original_unchanged"]
    with open(args.json,"w",encoding="utf-8") as f:
        json.dump(report,f,indent=1,ensure_ascii=False)
    print("done unchanged",report["original_unchanged"])
if __name__=="__main__": main()
