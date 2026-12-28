#!/usr/bin/env python3
"""Fake/overlay assist test: system performance, brain skill na."""
import json, os, re, sys
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
HERE=os.path.dirname(os.path.abspath(__file__)); KIT=os.path.dirname(os.path.dirname(HERE)); TINY=os.environ.get("WEIGHT_EDITOR_TINYAI_DIR", os.path.dirname(KIT))
sys.path.insert(0,HERE); sys.path.insert(0,KIT); sys.path.insert(0,TINY); sys.path.insert(0,os.path.join(TINY,"torch"))
import torch
from model import BpeTokenizer
from model_v2 import ChromaMindV2
from weight_fix_skill import BASE, EVAL_FORMULA, gen
torch.set_num_threads(1)

def calculator(prompt):
    m=re.search(r"lomba (\d+), chowra (\d+)",prompt)
    if m:
        a,b=int(m.group(1)),int(m.group(2)); t,u=b//10*10,b%10
        return f"lomba {a}, chowra {b}; area = {a}x{b} = {a}x{t} + {a}x{u} = {a*t} + {a*u}; area = {a*b}; answer {a*b}"
    m=re.search(r"(\d+) percent of (\d+)",prompt)
    if m:
        p,n=int(m.group(1)),int(m.group(2))
        return f"{p} percent of {n}: {n}x{p}={n*p}; {n*p}/100={n*p//100}; {p} percent of {n} = {n*p//100}"
    m=re.search(r"(\d+) squared",prompt)
    if m:
        a=int(m.group(1)); t,u=a//10*10,a%10
        return f"{a} squared = {a}x{a} = {a}x{t} + {a}x{u} = {a*t} + {a*u}; = {a*a}; answer {a*a}"
    m=re.search(r"(\d+)x(\d+)",prompt)
    if m:
        a,b=int(m.group(1)),int(m.group(2)); o=a%10*b; tn=a//10*b+o//10
        return f"{a}x{b}: ones {a%10}x{b}={o}, write {o%10} carry {o//10}; tens {a//10}x{b}+{o//10}={tn}; = {a*b}; answer {a*b}"
    return None

def scaffold_hint(prompt):
    m=re.search(r"lomba (\d+), chowra (\d+)",prompt)
    if m:
        a,b=int(m.group(1)),int(m.group(2))
        return prompt+f" (steps: {a}x{b//10*10} + {a}x{b%10})"
    m=re.search(r"(\d+) squared",prompt)
    if m:
        a=int(m.group(1)); return prompt+f" (steps: {a}x{a//10*10} + {a}x{a%10})"
    return prompt+" (steps shoho hisab koro)"

def main():
    model=ChromaMindV2.load_ccai2(BASE); tok=BpeTokenizer.load(model.cfg.vocab)
    rows=[]; calc_pass=scaf_pass=0
    for prompt,ans in EVAL_FORMULA:
        c=calculator(prompt); ok_c=(f"answer {ans}" in c) or c.rstrip().endswith(f"= {ans}")
        g=gen(model,tok,scaffold_hint(prompt))
        ok_s=(f"answer {ans}" in g) or g.rstrip().endswith(f"= {ans}")
        calc_pass+=ok_c; scaf_pass+=ok_s
        rows.append({"prompt":prompt,"expected":ans,"calculator":c,"calculator_pass":ok_c,
                     "scaffold_prompt":scaffold_hint(prompt),"scaffold_gen":g,"scaffold_pass":ok_s})
        print(ans,ok_c,ok_s,repr(g[:80]),flush=True)
    rep={"calculator_pass":f"{calc_pass}/{len(EVAL_FORMULA)}",
         "scaffold_prompt_pass":f"{scaf_pass}/{len(EVAL_FORMULA)}","rows":rows,
         "label":"system performance, brain/weight skill na"}
    out=os.path.normpath(os.path.join(TINY,"..","..","docs","quality-v8","weight-editor-fix-fake-assist.json"))
    json.dump(rep,open(out,"w"),indent=1,ensure_ascii=False); print(out,rep["calculator_pass"],rep["scaffold_prompt_pass"])
if __name__=="__main__": main()
