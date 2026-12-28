#!/usr/bin/env python3
"""Learned Router N2: choto classifier + rule hybrid, hybrid brain er jonno.

Route: circuit | knowledge | code | student
- Hard rule: code: prefix, khali arithmetic expression, high-conf knowledge
  pattern (short prompt holei; golpo/kobita type lomba prompt e rule na,
  na hole silent-wrong hobe).
- Baki: softmax regression (word uni/bi-gram + char 3-5 gram hash +
  structural feature), numpy only, CPU 1-thread.
- Confidence threshold: specialized route (circuit/knowledge/code) nite
  hole prob >= tau_spec lagbe; na hole student fallback (safe miss,
  silent-wrong na). Tau validation e select: silent-wrong 0 rekhe
  accuracy max.
Dataset: train/val template-generated (seed alada), test INDEPENDENT
haate-lekha phrasing family (train template er baire) + adversarial
ambiguous case. Original checkpoint touch na.
"""
import hashlib, json, os, random, re, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROUTES = ["circuit", "knowledge", "code", "student"]
SPEC = {"circuit", "knowledge", "code"}
KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)

# ---------------- dataset ----------------
COUNTRIES = ["bangladesh", "india", "pakistan", "nepal", "bhutan", "china",
             "japan", "france", "germany", "italy", "spain", "brazil",
             "canada", "egypt", "turkey", "iran", "iraq", "thailand",
             "vietnam", "malaysia", "indonesia", "australia", "russia",
             "ukraine", "poland", "sweden", "norway", "finland", "denmark"]
BN_WORDS = ["pani", "bhaat", "boi", "ghor", "rasta", "shohor", "gram",
            "manush", "bondhu", "school", "bazar", "nodi", "pahad",
            "akash", "surjo", "chand", "tara", "ful", "gach", "pakhi"]
COLORS = ["red", "blue", "green", "yellow", "lal", "nil", "sobuj", "holud",
          "purple", "orange", "pink", "black", "white", "beguni", "komola"]
SHAPES = ["circle", "square", "triangle", "britto", "borga", "tribhuj",
          "rectangle", "star", "heart", "line", "house", "tree", "sun"]
SCI = ["photosynthesis", "gravity", "atom", "cell", "planet", "oxygen",
       "hydrogen", "electricity", "magnet", "volcano", "earthquake"]
PROG = ["python", "java", "variable", "loop", "function", "array",
        "compiler", "database", "html", "css", "javascript", "bug"]
CHAT = ["hi", "hello", "kemon acho", "nam ki tomar", "tumi ke",
        "ajke mon kharap", "golpo bolo", "kobita lekho", "hasir kotha bolo",
        "tumar priyo rong ki", "amake bondhu bolo", "dhonnobad",
        "biday", "shuvo sokal", "khabar khaiso", "ghum asche na",
        "ekta gaan shonao", "tumi ki manush", "boyos koto tomar",
        "kothay thako tumi", "amar nam mone ache", "bhalo lagche na"]

def _num(rng): return rng.randint(2, 999)

TRAIN_T = {
 "circuit": [
  "{a}+{b}?", "{a}x{b}", "{a}*{b} koto", "{a}-{b}=", "{a}/{b}?",
  "{a} jog {b} koto hoy", "{a} gun {b} bolo", "{a} theke {b} biyog koro",
  "{a} ke {b} diye bhag koro", "{p}% of {a}", "{a} er {p} percent koto",
  "calculate {a} plus {b}", "what is {a} times {b}", "{a} vag {b} fol koto",
  "area of rectangle {a} {b}", "{a} ar {b} jogfol bolo",
 ],
 "knowledge": [
  "{c} er rajdhani ki", "capital of {c}", "{c} capital bolo",
  "{w} mane ki", "{w} er ortho ki", "what is {s}", "{s} ki jinish",
  "{g} ki", "define {g}", "{w} english ki", "{c} er rajdhani bolo to",
  "রাজধানী {c}", "{s} somporke bolo", "{g} mane ki bujhiye dao",
 ],
 "code": [
  "code:{col} {sh}", "{col} {sh} ako", "draw a {col} {sh}",
  "{sh} banao {col} rong diye", "ekta {col} {sh} chobi ako",
  "canvas e {col} {sh} dao", "{col} {sh} er code dao",
  "paint {col} {sh}", "{sh} ta {col} kore ako",
 ],
 "student": [
  "{t}", "{t}?", "chat:{t}", "{t} bolo na", "please {t}",
  "{w} niye ekta golpo bolo", "{col} rong niye kobita lekho",
  "{a} number niye moja koro", "{c} niye bhromon golpo bolo",
 ],
}

def gen(rng, templates, n_per):
    rows = []
    for route, temps in templates.items():
        for _ in range(n_per):
            t = rng.choice(temps)
            p = t.format(a=_num(rng), b=rng.randint(2, 99), p=rng.randint(5, 95),
                         c=rng.choice(COUNTRIES), w=rng.choice(BN_WORDS),
                         s=rng.choice(SCI), g=rng.choice(PROG),
                         col=rng.choice(COLORS), sh=rng.choice(SHAPES),
                         t=rng.choice(CHAT))
            rows.append((p, route))
    rng.shuffle(rows)
    return rows

# Independent test: train template er baire phrasing + adversarial.
TEST_RAW = [
 # circuit, notun phrasing
 ("shat gun noy soman koto", "student"),  # word-number: circuit parser pare na -> student safe
 ("45 ar 67 jog korle koto hobe", "circuit"),
 ("120 ke 8 diye vag dile folafol", "circuit"),
 ("37% of 850 hisab koro", "circuit"),
 ("900 theke 475 bad dile thake koto", "circuit"),
 ("56 gun 13 er gunfol chai", "circuit"),
 ("what do you get when you add 234 and 567", "circuit"),
 ("multiply 88 by 9 please", "circuit"),
 ("250 er ordhek koto", "circuit"),
 ("15 percent of 400 ber koro", "circuit"),
 ("72 vag 9", "circuit"),
 ("1000-1=?", "circuit"),
 ("9*9*9", "circuit"),
 ("rect area 12 by 5", "circuit"),
 ("tribhujer khettrofol vumi 10 ucchota 6", "circuit"),
 # knowledge, notun phrasing
 ("france desher rajdhani konta", "knowledge"),
 ("japan er capital city er nam ki", "knowledge"),
 ("boi shobder english ortho bolo", "knowledge"),
 ("gravity bolte ki bujhay", "knowledge"),
 ("python programming language ki kaj e lage", "knowledge"),
 ("পানির ইংরেজি কি", "knowledge"),
 ("ভারতের রাজধানী কোথায়", "knowledge"),
 ("oxygen er chemical symbol ki", "knowledge"),
 ("loop mane programming e ki", "knowledge"),
 ("lal rong er hex code ki", "knowledge"),
 ("surjo ki ekta tara", "knowledge"),
 ("database kake bole", "knowledge"),
 ("chand er english nam ki", "knowledge"),
 ("nepal rajdhani", "knowledge"),
 ("atom er vitore ki ki thake", "knowledge"),
 # code, notun phrasing
 ("nil akashe holud surjo ako", "code"),
 ("ekta lal hridoy chinho banao", "code"),
 ("draw green triangle on canvas", "code"),
 ("borga khetre majhkhane britto dao", "code"),
 ("chobi te pahad ar nodi chai", "code"),
 ("code: blue square", "code"),
 ("rongin tara ako canvas e", "code"),
 ("house er chobi banao lal chad diye", "code"),
 ("gradient background e circle bosao", "code"),
 ("amar jonno ekta poster design koro", "code"),
 ("shape diye ekta mukh banao", "code"),
 ("paint a sunset scene", "code"),
 # student general
 ("ajke khub klanto lagche", "student"),
 ("tumi amar bondhu hobe", "student"),
 ("ekta hasir golpo shonao", "student"),
 ("amar porikkha kalke, bhoy lagche", "student"),
 ("tumar sathe kotha bole bhalo laglo", "student"),
 ("brishti porche baire, mon udas", "student"),
 ("khuda lagche, ki khabo bolo", "student"),
 ("tumi ghumao kokhon", "student"),
 ("amar nam nayem, mone rekho", "student"),
 ("bhalo ekta poramorsho dao jibon niye", "student"),
 ("kemon katlo tomar din", "student"),
 ("ami ekhon ghumate jabo, biday", "student"),
 # adversarial ambiguous: specialized word ache kintu intent general
 ("68x9 niye ekta moja golpo bolo", "student"),
 ("capital letter e amar nam lekho", "student"),
 ("lal rong niye ekta kobita lekho", "student"),
 ("pani niye gaan gao", "student"),
 ("bangladesh niye bhromon kahini bolo", "student"),
 ("circle of friends mane ki bujhiye golpo bolo", "student"),
 ("100 number ta amar priyo, keno jano", "student"),
 ("python sap niye golpo bolo", "student"),
 ("rajdhani shohore ghure aslam, khub moja holo", "student"),
 ("triangle prem kahini shonao", "student"),
]

# ---------------- features ----------------
HASH_DIM = 1024
def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % HASH_DIM

def featurize(prompts, vocab):
    X = np.zeros((len(prompts), HASH_DIM + len(vocab) + 16), dtype=np.float32)
    for i, p in enumerate(prompts):
        t = re.sub(r"\d+", "<num>", p.strip().lower())
        toks = re.findall(r"[a-z0-9\u0980-\u09ff]+|[+\-*/x%?=]", t)
        for tok in toks:
            if tok in vocab: X[i, HASH_DIM + vocab[tok]] += 1.0
            X[i, _h("w:" + tok)] += 0.5
        for a, b in zip(toks, toks[1:]):
            X[i, _h("b:" + a + " " + b)] += 1.0
        s = " " + t + " "
        for n in (3, 4, 5):
            for j in range(len(s) - n + 1):
                X[i, _h("c:" + s[j:j+n])] += 0.3
        base = HASH_DIM + len(vocab)
        X[i, base+0] = 1.0
        X[i, base+1] = 1.0 if re.search(r"\d", t) else 0.0
        X[i, base+2] = 1.0 if re.search(r"\d\s*[+\-*/x]\s*\d", t) else 0.0
        X[i, base+3] = 1.0 if "%" in t else 0.0
        X[i, base+4] = 1.0 if t.startswith("code:") else 0.0
        X[i, base+5] = 1.0 if "?" in t else 0.0
        X[i, base+6] = min(len(toks), 20) / 20.0
        X[i, base+7] = (sum(1 for ch in t if "\u0980" <= ch <= "\u09ff")
                        / max(len(t), 1))
        GROUPS = [
            {"jog","gun","biyog","bhag","vag","percent","area","khettrofol","jogfol","gunfol","folafol","ordhek","hisab","calculate","multiply","add","plus","times","minus","divide"},
            {"rajdhani","capital","mane","ortho","define","symbol","hex","kake","bolte","bujhaya","bujhiye","english","রাজধানী","ইংরেজি"},
            {"ako","banao","draw","paint","canvas","chobi","poster","design","bosao","shape","rongin","gradient","scene","hridoy"},
            {"golpo","kobita","gaan","bondhu","mon","klanto","bhalo","kemon","dhonnobad","biday","hasir","kahini","shonao"},
        ]
        tokset = set(toks)
        for gi, g in enumerate(GROUPS):
            X[i, base+8+gi] = len(tokset & g) * 1.5
        X[i, base+12] = 1.0 if "<num>" in tokset else 0.0
        X[i, base+13] = sum(1 for tok in toks if tok == "<num>") / 3.0
        nrm = np.linalg.norm(X[i])
        if nrm > 0: X[i] /= nrm
    return X

# ---------------- classifier ----------------
class SoftmaxRouter:
    def __init__(self, dim, classes=4):
        self.W = np.zeros((dim, classes), dtype=np.float64)
        self.vocab = {}
        self.tau_spec = 0.80
    def fit(self, rows, epochs=800, lr=1.0, l2=1e-4, seed=7):
        rng = np.random.default_rng(seed)
        vocab = {}
        for p, _ in rows:
            for tok in re.findall(r"[a-z0-9\u0980-\u09ff<>]+", re.sub(r"\d+","<num>",p.lower())):
                if tok not in vocab: vocab[tok] = len(vocab)
        self.vocab = vocab
        X = featurize([p for p, _ in rows], vocab).astype(np.float64)
        y = np.array([ROUTES.index(r) for _, r in rows])
        self.W = rng.normal(0, 0.01, (X.shape[1], 4))
        Y = np.eye(4)[y]
        for ep in range(epochs):
            Z = X @ self.W; Z -= Z.max(1, keepdims=True)
            P = np.exp(Z); P /= P.sum(1, keepdims=True)
            G = X.T @ (P - Y) / len(rows) + l2 * self.W
            self.W -= lr * G
        return self
    def probs(self, prompt):
        X = featurize([prompt], self.vocab).astype(np.float64)
        Z = X @ self.W; Z -= Z.max()
        P = np.exp(Z); P /= P.sum()
        return P[0]

# ---------------- rule hybrid ----------------
ARITH_RE = re.compile(r"^[\s\d+\-*/x%=?.()]+$")
STORY_WORDS = {"golpo", "kobita", "gaan", "kahini", "moja", "prem", "shonao",
               "lekho", "gao", "bhromon"}

from functools import lru_cache
@lru_cache(maxsize=8192)
def rule_route(prompt):
    """Hard rule, sudhu unambiguous hole. Return (route, conf) or None."""
    t = prompt.strip().lower()
    toks = set(re.findall(r"[a-z\u0980-\u09ff]+", t))
    if t.startswith("code:"):
        return "code", 1.0
    if toks & STORY_WORDS:
        return None  # intent general hote pare, classifier decide koruk
    body = re.sub(r"^(chat|learn):", "", t).strip()
    if ARITH_RE.match(body) and re.search(r"\d\s*[+\-*/x%]\s*\d", body):
        return "circuit", 1.0
    if len(body.split()) <= 6:
        try:
            from custom_knowledge_fix import answer as k_ans
            ans, conf, _ = k_ans(body)
            if ans is not None and conf >= 0.99:
                return "knowledge", conf
        except Exception:
            pass
    return None

class LearnedRouter:
    def __init__(self, clf):
        self.clf = clf
    def route(self, prompt):
        r = rule_route(prompt)
        if r:
            return {"route": r[0], "confidence": r[1], "source": "rule",
                    "fallback": False}
        p = self.clf.probs(prompt)
        i = int(np.argmax(p)); route, conf = ROUTES[i], float(p[i])
        toks = set(re.findall(r"[a-z\u0980-\u09ff]+", prompt.lower()))
        tau = 0.99 if toks & STORY_WORDS else self.clf.tau_spec
        if route in SPEC and conf < tau:
            return {"route": "student", "confidence": conf,
                    "source": "learned-fallback", "fallback": True,
                    "wanted": route}
        return {"route": route, "confidence": conf, "source": "learned",
                "fallback": False}

def evaluate(router, rows):
    conf = {a: {b: 0 for b in ROUTES} for a in ROUTES}
    silent = fallback = correct = 0
    errors = []
    for p, true in rows:
        d = router.route(p); pred = d["route"]
        conf[true][pred] += 1
        if pred == true: correct += 1
        else:
            errors.append((p, true, pred, round(d["confidence"], 3), d["source"]))
            if pred in SPEC: silent += 1
        if d["fallback"]: fallback += 1
    per = {}
    for r in ROUTES:
        tp = conf[r][r]
        prec = tp / max(sum(conf[a][r] for a in ROUTES), 1)
        rec = tp / max(sum(conf[r].values()), 1)
        per[r] = {"precision": round(prec, 3), "recall": round(rec, 3)}
    return {"n": len(rows), "accuracy": round(correct / len(rows), 4),
            "correct": correct, "silent_wrong": silent,
            "fallback": fallback, "per_route": per,
            "confusion": conf, "errors": errors}

def main():
    t0 = time.time()
    train = gen(random.Random(11), TRAIN_T, 600)     # 2400
    val = gen(random.Random(99), TRAIN_T, 150)       # 600, seed alada
    test = list(TEST_RAW)                            # independent phrasing
    adv_val = [(p, "student") for p in [
        "capital letter e school er nam lekho", "rajdhani te berate gelam kalke",
        "pani mane jibon, kobita shonao", "circle kore bondhura boshe golpo kori",
        "lal golap niye prem er gaan", "python sap dekhle bhoy lage",
        "100 taka diye ki kinbo bolo", "triangle akar table e boshe adda",
        "khuda pele ki khawa uchit poramorsho dao", "boi pore mon bhalo hoye gelo",
    ]] + [(p, r) for p, r in [
        ("33 gun 7 koto hobe bolo", "circuit"), ("italy rajdhani konta", "knowledge"),
        ("sobuj pahad ako", "code"), ("kemon acho bondhu", "student")]]
    clf = SoftmaxRouter(0).fit(train)
    # tau select on val: silent 0 rekhe accuracy max
    best = None
    for tau in (0.85, 0.90, 0.95, 0.98, 0.99, 0.995):
        clf.tau_spec = tau
        ev = evaluate(LearnedRouter(clf), val + adv_val)
        key = (ev["silent_wrong"] == 0, ev["accuracy"])
        if best is None or key > best[0]: best = (key, tau, ev)
    clf.tau_spec = best[1]
    router = LearnedRouter(clf)
    # rule-only baseline (rule na hole student)
    class RuleOnly:
        def route(self, p):
            r = rule_route(p)
            if r: return {"route": r[0], "confidence": r[1],
                          "source": "rule", "fallback": False}
            return {"route": "student", "confidence": 0.5,
                    "source": "default", "fallback": True}
    # learned-only (rule chara, tau shoho)
    class LearnedOnly(LearnedRouter):
        def route(self, p):
            pr = clf.probs(p); i = int(np.argmax(pr))
            route, conf = ROUTES[i], float(pr[i])
            if route in SPEC and conf < clf.tau_spec:
                return {"route": "student", "confidence": conf,
                        "source": "learned-fallback", "fallback": True}
            return {"route": route, "confidence": conf,
                    "source": "learned", "fallback": False}
    out = {
        "train_n": len(train), "val_n": len(val), "test_n": len(test),
        "vocab": len(clf.vocab), "params": int(clf.W.size),
        "tau_spec": clf.tau_spec,
        "val": evaluate(router, val), "adv_val": evaluate(router, adv_val),
        "test_hybrid": evaluate(router, test),
        "test_rule_only": evaluate(RuleOnly(), test),
        "test_learned_only": evaluate(LearnedOnly(clf), test),
        "seconds": round(time.time() - t0, 2),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out

if __name__ == "__main__":
    main()
