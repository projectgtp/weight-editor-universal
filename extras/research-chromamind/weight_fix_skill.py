#!/usr/bin/env python3
"""Task T4: (1) feature-label confidence (logit proj + causal ablation
+ activation example, held-out jachai, fake nischit label na);
(2) structured multi-layer low-rank (LoRA-type) delta edit sudhu
backup copy te, choto formula lesson theke gradient -- eta
training-like, clear bola. Original hash safe, promotion na."""
import hashlib, json, math, os, random, sys
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
HERE=os.path.dirname(os.path.abspath(__file__)); KIT=os.path.dirname(os.path.dirname(HERE)); TINY=os.environ.get("WEIGHT_EDITOR_TINYAI_DIR", os.path.dirname(KIT))
sys.path.insert(0,HERE); sys.path.insert(0,KIT); sys.path.insert(0,TINY)
sys.path.insert(0,os.path.join(TINY,"torch"))
import torch, torch.nn.functional as F
from model import BOS,EOS,PAD,SEP,BpeTokenizer,encode,decode_dsl
from model_v2 import ChromaMindV2
from weight_activation import target_nll, _rms
from weight_editor import PROBES
torch.set_num_threads(1)
BASE=os.path.join(TINY,"weight-editor-experiments","backup-base-v943-step3000.ccai2")
OUT=os.path.join(TINY,"weight-editor-experiments","fix-skill-lora-r8.ccai2")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def r(x,n=4): return round(float(x),n)

def forward(model,ids,zero=None,lora=None):
    """zero=(layer,channel) mlp_hidden zero; lora={(layer,name):(A,B)}"""
    cfg,d,h=model.cfg,model.cfg.d_model,model.cfg.n_head; hd=d//h
    t=ids.shape[1]; x=model.tokEmb[ids]; cap=[]
    for li,blk in enumerate(model.layers):
        y=_rms(x,blk.rms1w); qkv=y@blk.qkvw+blk.qkvb
        q,k,v=qkv.chunk(3,dim=-1); shp=(ids.shape[0],t,h,hd)
        q=model._rope(q.view(shp).transpose(1,2)); k=model._rope(k.view(shp).transpose(1,2))
        v=v.view(shp).transpose(1,2)
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+att.transpose(1,2).reshape(ids.shape[0],t,d)@blk.projw+blk.projb
        y=_rms(x,blk.rms2w)
        gw,uw,dw=blk.gatew,blk.upw,blk.downw
        if lora:
            if (li,"gatew") in lora: A,B=lora[(li,"gatew")]; gw=gw+A@B
            if (li,"upw") in lora: A,B=lora[(li,"upw")]; uw=uw+A@B
            if (li,"downw") in lora: A,B=lora[(li,"downw")]; dw=dw+A@B
        hidden=F.silu(y@gw)*(y@uw)
        if zero and zero[0]==li:
            hidden=hidden.clone(); hidden[:,:,zero[1]]=0
        cap.append(hidden.detach().clone())
        x=x+hidden@dw
    xf=_rms(x,model.finalRmsw)
    return xf@model.tokEmb.T+model.headb,cap

@torch.no_grad()
def gen(model,tok,prompt,max_new=70):
    ids=encode(prompt,tokenizer=tok); out=[]
    for _ in range(max_new):
        logits,_=forward(model,torch.tensor([ids+out]))
        row=logits[0,-1].clone(); row[PAD]=row[BOS]=row[SEP]=-1e18
        nxt=int(row.argmax())
        if nxt==EOS: break
        out.append(nxt)
    return decode_dsl(out,tok)

def nll_cat(model,tok,items,zero=None):
    vals=[]
    for prompt,target in items:
        p=encode(prompt,tokenizer=tok); ids=encode(prompt,dsl=target,tokenizer=tok)
        with torch.no_grad():
            logits,_=forward(model,torch.tensor([ids]),zero=zero)
        vals.append(target_nll(logits,ids,len(p)))
    return sum(vals)/len(vals)

# ---------- Part 1: label confidence ----------
TRAIN={
 "chat":[("chat:hello","Hello! What shall we draw today?"),("chat:good morning","Good morning! What shall we draw today?"),("chat:thank you","You are welcome!"),("chat:bye","Bye! See you soon.")],
 "code":[("code:green square on white canvas","canvas 512 512 #FFFFFF\nsquare 200 200 80 #43A047"),("code:pink canvas only","canvas 512 512 #EC407A"),("code:blue circle on black canvas","canvas 512 512 #000000\ncircle 256 256 90 #1E88E5"),("code:yellow triangle on teal canvas","canvas 512 512 #00897B\ntriangle 256 160 120 #FDD835")],
 "math":[("chat:45+38?","45+38: ones 5+8=13, write 3 carry 1; tens 4+3+1=8; = 83; answer 83"),("chat:72-49?","72-49: ones 2<9 borrow 1: 12-9=3; tens 7-1-4=2; = 23; answer 23"),("chat:23x4?","23x4: ones 3x4=12, write 2 carry 1; tens 2x4+1=9; = 92; answer 92"),("chat:56+27?","56+27: ones 6+7=13, write 3 carry 1; tens 5+2+1=8; = 83; answer 83")],
 "formula":[("learn:formula apply: lomba 31, chowra 24 rectangle er area koto, steps shoho bolo","lomba 31, chowra 24; area = 31x24 = 31x20 + 31x4 = 620 + 124; area = 744; answer 744"),("learn:formula apply: 20 percent of 450 koto, steps shoho bolo","20 percent of 450: 450x20=9000; 9000/100=90; 20 percent of 450 = 90"),("learn:formula apply: 18 squared koto, steps shoho bolo","18 squared = 18x18 = 18x10 + 18x8 = 180 + 144; = 324; answer 324"),("learn:formula apply: lomba 52, chowra 17 rectangle er area koto, steps shoho bolo","lomba 52, chowra 17; area = 52x17 = 52x10 + 52x7 = 520 + 364; area = 884; answer 884")],
 "copy":[("learn:digit copy: 41, 96","41, 96"),("learn:copy \"garden\"","garden"),("learn:digit copy: 708, 315","708, 315"),("learn:copy \"window\"","window")],
}
HELD={
 "chat":[("chat:hi there","Hello! What shall we draw today?"),("chat:how are you","I am doing well, thanks! And you?"),("chat:see you later","Bye! See you soon."),("chat:nice work","Thank you!")],
 "code":[("code:orange circle on purple canvas","canvas 512 512 #8E24AA\ncircle 256 256 90 #FB8C00"),("code:black canvas only","canvas 512 512 #000000"),("code:teal square on pink canvas","canvas 512 512 #EC407A\nsquare 200 200 80 #00897B"),("code:white triangle on blue canvas","canvas 512 512 #1E88E5\ntriangle 256 160 120 #FFFFFF")],
 "math":[("chat:64+59?","64+59: ones 4+9=13, write 3 carry 1; tens 6+5+1=12, write 2 carry 1; hundreds 0+0+1=1; = 123; answer 123"),("chat:91-37?","91-37: ones 1<7 borrow 1: 11-7=4; tens 9-1-3=5; = 54; answer 54"),("chat:34x6?","34x6: ones 4x6=24, write 4 carry 2; tens 3x6+2=20; = 204; answer 204"),("chat:48+75?","48+75: ones 8+5=13, write 3 carry 1; tens 4+7+1=12, write 2 carry 1; hundreds 0+0+1=1; = 123; answer 123")],
 "formula":[("learn:formula apply: lomba 47, chowra 29 rectangle er area koto, steps shoho bolo","lomba 47, chowra 29; area = 47x29 = 47x20 + 47x9 = 940 + 423; area = 1363; answer 1363"),("learn:formula apply: 45 percent of 620 koto, steps shoho bolo","45 percent of 620: 620x45=27900; 27900/100=279; 45 percent of 620 = 279"),("learn:formula apply: 27 squared koto, steps shoho bolo","27 squared = 27x27 = 27x20 + 27x7 = 540 + 189; = 729; answer 729"),("learn:formula apply: lomba 63, chowra 28 rectangle er area koto, steps shoho bolo","lomba 63, chowra 28; area = 63x28 = 63x20 + 63x8 = 1260 + 504; area = 1764; answer 1764")],
 "copy":[("learn:digit copy: 62, 17","62, 17"),("learn:copy \"planet\"","planet"),("learn:digit copy: 429, 806","429, 806"),("learn:copy \"silver\"","silver")],
}

def channel_act(model,tok,data):
    """per category per layer mean |mlp_hidden| [mlp]"""
    out={}
    for cat,items in data.items():
        acc=None; n=0
        for prompt,target in items:
            ids=encode(prompt,dsl=target,tokenizer=tok)
            with torch.no_grad(): _,cap=forward(model,torch.tensor([ids]))
            cur=[c[0].abs().mean(0) for c in cap]
            acc=cur if acc is None else [a+b for a,b in zip(acc,cur)]; n+=1
        out[cat]=[a/n for a in acc]
    return out

def label_part(model,tok):
    cats=list(TRAIN)
    act_tr=channel_act(model,tok,TRAIN); act_he=channel_act(model,tok,HELD)
    base_tr={c:nll_cat(model,tok,TRAIN[c]) for c in cats}
    base_he={c:nll_cat(model,tok,HELD[c]) for c in cats}
    # candidate: top selectivity channel per layer per category (layers 0,2,5)
    cands=[]
    for li in (0,2,5):
        for cat in cats:
            mine=act_tr[cat][li]
            other=torch.stack([act_tr[c][li] for c in cats if c!=cat]).max(0).values
            sel=mine/(other+1e-6)
            ch=int(sel.argmax())
            cands.append((li,ch,cat,float(sel[ch]),float(mine[ch])))
    # dedup keep best sel
    seen={}
    for li,ch,cat,sel,ma in cands:
        if (li,ch) not in seen or sel>seen[(li,ch)][3]: seen[(li,ch)]=(li,ch,cat,sel,ma)
    rows=[]
    for li,ch,cat,sel,ma in sorted(seen.values(),key=lambda x:-x[3])[:12]:
        # direct logit projection: downw row -> tokEmb
        direction=model.layers[li].downw.detach()[ch]
        scores=direction@model.tokEmb.detach().T
        top=torch.topk(scores,5); bot=torch.topk(-scores,3)
        top_toks=[decode_dsl([int(i)],tok) for i in top.indices]
        bot_toks=[decode_dsl([int(i)],tok) for i in bot.indices]
        # causal ablation train + held
        abl_tr={c:r(nll_cat(model,tok,TRAIN[c],zero=(li,ch))-base_tr[c]) for c in cats}
        abl_he={c:r(nll_cat(model,tok,HELD[c],zero=(li,ch))-base_he[c]) for c in cats}
        act_he_cat={c:r(act_he[c][li][ch]) for c in cats}
        held_act_pred=max(act_he_cat,key=act_he_cat.get)
        held_abl_pred=max(abl_he,key=abl_he.get)
        # confidence: selectivity + ablation specificity + proj strength
        abl_spec=abl_tr[cat]-max(v for c,v in abl_tr.items() if c!=cat)
        conf=r(min(1.0,0.4*min(sel,3)/3+0.4*max(0,min(abl_spec,0.5))/0.5
                 +0.2*min(float(scores.abs().max()),1.0)),3)
        rows.append({"layer":li,"channel":ch,"label_candidate":cat,
          "confidence":conf,"train_selectivity":r(sel,3),"train_mean_abs":r(ma),
          "direct_logit_top_tokens":top_toks,"direct_logit_top_scores":[r(v,3) for v in top.values],
          "direct_logit_suppressed_tokens":bot_toks,
          "ablation_delta_train":abl_tr,"ablation_delta_heldout":abl_he,
          "heldout_act_by_cat":act_he_cat,
          "heldout_act_matches_label":held_act_pred==cat,
          "heldout_ablation_matches_label":held_abl_pred==cat,
          "label_status":"candidate-hint, nischit na"})
        print("label",rows[-1],flush=True)
    n=len(rows)
    return {"candidates":rows,
      "heldout_act_match":f"{sum(x['heldout_act_matches_label'] for x in rows)}/{n}",
      "heldout_ablation_match":f"{sum(x['heldout_ablation_matches_label'] for x in rows)}/{n}",
      "mean_confidence":r(sum(x['confidence'] for x in rows)/n,3)}

# ---------- Part 2: LoRA delta ----------
def formula_lessons(rng,n=240):
    out=[]
    for _ in range(n):
        kind=rng.randrange(4)
        if kind==0:
            a=rng.randint(21,89); b=rng.randint(13,69)
            t=b//10*10; u=b%10
            out.append((f"learn:formula apply: lomba {a}, chowra {b} rectangle er area koto, steps shoho bolo",
              f"lomba {a}, chowra {b}; area = {a}x{b} = {a}x{t} + {a}x{u} = {a*t} + {a*u}; area = {a*b}; answer {a*b}"))
        elif kind==1:
            p=rng.choice([15,20,25,30,35,40,45,60,75]); m=rng.choice([240,320,400,480,560,640,720,800])
            out.append((f"learn:formula apply: {p} percent of {m} koto, steps shoho bolo",
              f"{p} percent of {m}: {m}x{p}={m*p}; {m*p}/100={m*p//100}; {p} percent of {m} = {m*p//100}"))
        elif kind==2:
            a=rng.randint(13,39); t=a//10*10; u=a%10
            out.append((f"learn:formula apply: {a} squared koto, steps shoho bolo",
              f"{a} squared = {a}x{a} = {a}x{t} + {a}x{u} = {a*t} + {a*u}; = {a*a}; answer {a*a}"))
        else:
            a=rng.randint(23,98); b=rng.randint(3,9)
            o=a%10*b; tn=a//10*b+o//10
            out.append((f"chat:{a}x{b}?",
              f"{a}x{b}: ones {a%10}x{b}={o}, write {o%10} carry {o//10}; tens {a//10}x{b}+{o//10}={tn}; = {a*b}; answer {a*b}"))
    return out

EVAL_FORMULA=[
 ("learn:formula apply: lomba 44, chowra 36 rectangle er area koto, steps shoho bolo","1584"),
 ("learn:formula apply: 35 percent of 560 koto, steps shoho bolo","196"),
 ("learn:formula apply: 24 squared koto, steps shoho bolo","576"),
 ("chat:68x9?","612"),
 ("learn:formula apply: lomba 47, chowra 29 rectangle er area koto, steps shoho bolo","1363"),
 ("learn:formula apply: 45 percent of 620 koto, steps shoho bolo","279"),
 ("learn:formula apply: 27 squared koto, steps shoho bolo","729"),
 ("chat:57x8?","456"),
 ("learn:formula apply: lomba 58, chowra 33 rectangle er area koto, steps shoho bolo","1914"),
 ("learn:formula apply: 65 percent of 480 koto, steps shoho bolo","312"),
 ("learn:formula apply: 31 squared koto, steps shoho bolo","961"),
 ("chat:83x7?","581"),
]

def lora_part(model,tok):
    rng=random.Random(7)
    lessons=formula_lessons(rng)
    replay=[it for c in ("chat","code","math","copy") for it in PROBES[c]]
    data=lessons+replay*8
    rank=8; lora={}
    for li,blk in enumerate(model.layers):
        for name in ("gatew","upw","downw"):
            w=getattr(blk,name)
            A=torch.nn.Parameter(torch.randn(w.shape[0],rank)*0.01)
            B=torch.nn.Parameter(torch.zeros(rank,w.shape[1]))
            lora[(li,name)]=(A,B)
    for p in model.parameters(): p.requires_grad=False
    opt=torch.optim.Adam([p for ab in lora.values() for p in ab],lr=3e-3)
    steps=400; losses=[]
    for step in range(steps):
        batch=[data[rng.randrange(len(data))] for _ in range(8)]
        opt.zero_grad(); tot=0.0
        for prompt,target in batch:
            p=encode(prompt,tokenizer=tok); ids=encode(prompt,dsl=target,tokenizer=tok)
            logits,_=forward(model,torch.tensor([ids]),lora=lora)
            lp=F.log_softmax(logits[0].float(),dim=-1)
            start=len(p)-1
            nll=-lp[start:-1].gather(-1,torch.tensor(ids[start+1:]).unsqueeze(-1)).mean()
            tot=tot+nll/8
        tot.backward(); opt.step()
        if step%50==0 or step==steps-1:
            losses.append({"step":step,"loss":r(tot)}); print("lora",losses[-1],flush=True)
    delta_norm=r(math.sqrt(sum(float((A.detach()@B.detach()).pow(2).sum()) for A,B in lora.values())))
    # merge into copy
    merged=ChromaMindV2.load_ccai2(BASE)
    with torch.no_grad():
        for (li,name),(A,B) in lora.items():
            getattr(merged.layers[li],name).add_(A.detach()@B.detach())
    merged.save_ccai2(OUT)
    return merged,{"rank":rank,"tensors":"all 6 layer gatew/upw/downw (18 tensor)",
      "trainable_params":sum(A.numel()+B.numel() for A,B in lora.values()),
      "lessons":len(lessons),"replay_rows":len(replay)*8,"steps":steps,
      "loss_curve":losses,"delta_frobenius":delta_norm,"merged_copy":OUT}

def eval_model(model,tok):
    probe={c:r(nll_cat(model,tok,PROBES[c])) for c in PROBES}
    probe["mean"]=r(sum(probe.values())/len(probe))
    gens=[]; passed=0
    for prompt,ans in EVAL_FORMULA:
        g=gen(model,tok,prompt)
        ok=(f"answer {ans}" in g) or g.rstrip().endswith(f"= {ans}")
        passed+=ok; gens.append({"prompt":prompt,"expected":ans,"gen":g,"pass":ok})
    chat=gen(model,tok,"chat:hi"); code=gen(model,tok,"code:teal canvas only, nothing else")
    return {"probe_nll":probe,"formula_pass":f"{passed}/{len(EVAL_FORMULA)}",
            "formula_gen":gens,"chat_hi":chat,"code_teal":code}

def main():
    before=sha(BASE)
    model=ChromaMindV2.load_ccai2(BASE); tok=BpeTokenizer.load(model.cfg.vocab)
    print("params",model.param_count(),"hash",before[:12],flush=True)
    base_eval=eval_model(model,tok); print("base",base_eval["probe_nll"],base_eval["formula_pass"],flush=True)
    labels=label_part(model,tok)
    merged,info=lora_part(model,tok)
    edit_eval=eval_model(merged,tok); print("edit",edit_eval["probe_nll"],edit_eval["formula_pass"],flush=True)
    after=sha(BASE)
    rep={"schema":"weight-fix-skill/1","params":model.param_count(),
      "original_sha256_before":before,"original_sha256_after":after,
      "original_unchanged":before==after,"promotion":False,
      "label_confidence":labels,"lora":info,
      "base_eval":base_eval,"edited_eval":edit_eval}
    out=os.path.join(TINY,"..","..","docs","quality-v8","weight-editor-fix-skill.json")
    out=os.path.normpath(out)
    with open(out,"w") as f: json.dump(rep,f,indent=1,ensure_ascii=False)
    print("JSON",out)

if __name__=="__main__": main()
