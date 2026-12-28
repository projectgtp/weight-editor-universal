#!/usr/bin/env python3
"""Paraphrase fix for knowledge cartridge: synonym normalization
(Roman Bangla / Bangla script / English), question patterns, entity
extract, fuzzy typo match, confidence threshold -> fallback (None),
never silent-wrong guess. Plus meaningful knowledge expansion into
remaining slot budget (systematic tables + own facts, no padding;
generated-rule entries counted separately and honestly)."""
import difflib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_knowledge import KB, lookup as exact_lookup

# ---------- normalization ----------
BN_SCRIPT = {
 "রাজধানী":"rajdhani","বাংলাদেশ":"bangladesh","ভারত":"india","পাকিস্তান":"pakistan",
 "জাপান":"japan","চীন":"china","আমেরিকা":"usa","ইংল্যান্ড":"uk","ফ্রান্স":"france",
 "জার্মানি":"germany","ইতালি":"italy","রাশিয়া":"russia","মিশর":"egypt","নেপাল":"nepal",
 "পানি":"pani","বই":"boi","মাছ":"mach","ভাত":"bhat","দুধ":"dudh","চা":"cha",
 "সূর্য":"surjo","চাঁদ":"chand","আকাশ":"akash","নদী":"nodi","গাছ":"gach","ফুল":"fol",
 "মানে":"mane","অর্থ":"ortho","কি":"ki","কী":"ki","এর":"er","ইংরেজি":"english",
 "বাংলা":"bangla","নাম":"nam","কোথায়":"kothay","কত":"koto","কে":"ke",
 "ঢাকা":"dhaka","রং":"rong","লাল":"lal","নীল":"nil","সবুজ":"sobuj",
 "স্কুল":"school","বাজার":"bajar","রাস্তা":"rasta","গাড়ি":"gari","মানুষ":"manush",
 "বন্ধু":"bondhu","শিক্ষক":"shikkhok","ছাত্র":"chatro","মা":"ma","বাবা":"baba",
 "ভাই":"bhai","বোন":"bon","দিন":"din","রাত":"rat","বছর":"bochor","মাস":"mash",
 "জাতীয়":"national","ফুলের":"flower","ফল":"fol","পশু":"animal","পাখি":"bird",
 "মুদ্রা":"currency","ভাষা":"language","দেশ":"country","শহর":"city",
}
SYNONYM = {
 "rajdhani":"capital","rajdhanii":"capital","capitalcity":"capital",
 "ortho":"meaning","mane":"meaning","meaning":"meaning","means":"meaning",
 "english":"english","ingreji":"english","bangla":"bangla","banglay":"bangla",
 "bengali":"bangla","ki":"what","kothay":"where","koto":"howmuch","ke":"who",
 "er":"of","the":"the","please":"please","bolo":"tell","bolto":"tell","janaw":"tell",
 "hexcode":"hex","hex":"hex","rong":"colour","color":"colour","colour":"colour",
 "formula":"formula","sutro":"formula","songket":"symbol","symbol":"symbol",
 "jatiyo":"national","national":"national","mudra":"currency","currency":"currency",
}
STOP = {"what","is","the","of","a","an","in","please","tell","me","ki","er","bolo",
        "howmuch","where","who","name","nam","called","known","as","do","you","know"}

def normalize(q):
    q = q.strip().lower()
    for bn, rom in BN_SCRIPT.items():
        q = q.replace(bn, " " + rom + " ")
    q = re.sub(r"[^a-z0-9#+\- ]", " ", q)
    toks = [SYNONYM.get(t, t) for t in q.split()]
    return " ".join(toks)

# ---------- indexes ----------
CAPITALS = {k: v for (c, k), v in KB.items() if c == "capital"}
BN_EN = {k: v for (c, k), v in KB.items() if c == "bn-en"}
EN_BN = {k: v for (c, k), v in KB.items() if c == "en-bn"}
ENTITY_CATS = ["qa", "science", "programming", "colour-dsl", "element"]
ENTITY_KEYS = sorted({k for (c, k) in KB if c in ENTITY_CATS and len(k) >= 4},
                     key=len, reverse=True)
# full fact phrases only (value == key, longest form), token sets for overlap
_facts = {v for (c, k), v in KB.items() if c in ENTITY_CATS and k == v.lower()}
FACTS = [(f, {t for t in f.split() if t not in STOP}) for f in _facts]

def fuzzy(word, vocab, thresh=0.84):
    """Best fuzzy match with margin; ambiguous -> None (no silent wrong)."""
    if word in vocab:
        return word, 1.0
    cand = difflib.get_close_matches(word, vocab, n=3, cutoff=thresh)
    if not cand:
        return None, 0.0
    scores = [(difflib.SequenceMatcher(None, word, c).ratio(), c) for c in cand]
    scores.sort(reverse=True)
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.03 and scores[0][1] != scores[1][1]:
        return None, scores[0][0]  # ambiguous
    return scores[0][1], scores[0][0]

def answer(query):
    """Return (answer, confidence, route). answer None = fallback to student."""
    nq = normalize(query)
    toks = nq.split()
    if not toks:
        return None, 0.0, "empty"

    # 1) capital pattern: rajdhani/capital anywhere + country entity (fuzzy ok)
    if "capital" in toks:
        rest = [t for t in toks if t not in STOP and t != "capital"]
        # try multiword country first
        for span in (3, 2, 1):
            for i in range(len(rest) - span + 1):
                cand = " ".join(rest[i:i+span])
                if cand in CAPITALS:
                    return CAPITALS[cand], 0.99, "capital-pattern"
        for t in rest:
            m, s = fuzzy(t, list(CAPITALS), 0.80)
            if m and s >= 0.82:
                return CAPITALS[m], round(0.9 * s, 3), "capital-fuzzy"
        return None, 0.0, "capital-unknown-fallback"

    # 2) dictionary pattern: meaning / english / bangla marker + word entity
    if "meaning" in toks or "english" in toks or "bangla" in toks:
        rest = [t for t in toks if t not in STOP and t not in
                ("meaning", "english", "bangla")]
        for t in rest:
            if "bangla" in toks and t in EN_BN:
                return EN_BN[t], 0.99, "dict-en-bn"
            if t in BN_EN:
                return BN_EN[t], 0.99, "dict-bn-en"
            if t in EN_BN:
                return EN_BN[t], 0.99, "dict-en-bn"
        for t in rest:
            for vocab in (BN_EN, EN_BN):
                m, s = fuzzy(t, list(vocab), 0.84)
                if m and s >= 0.88:
                    return vocab[m], round(0.9 * s, 3), "dict-fuzzy"
        # dict fail -> entity fact try (variable mane ki type), na hole fallback

    # 3) entity extract: fact-phrase token overlap, >=2 distinctive tokens
    #    and clear margin; single generic word match = silent-wrong risk, na.
    content = {t for t in toks if t not in STOP and t not in
               ("meaning", "english", "bangla", "capital", "konta", "which")}
    scored = []
    for fact in FACTS:
        ov = len(content & fact[1])
        if ov >= 2:
            scored.append((ov, fact[0]))
    if not scored and "programming" in toks:
        # category-hinted: distinctive single token in programming facts
        for fact in FACTS:
            ov = content & fact[1] - {"programming"}
            if len(ov) == 1 and list(ov)[0] in {
                    "variable","function","loop","array","class","algorithm",
                    "recursion","stack","queue","pointer","compiler","debug"}:
                scored.append((1, fact[0]))
    if scored:
        scored.sort(reverse=True)
        if len(scored) == 1 or scored[0][0] > scored[1][0]:
            return scored[0][1], 0.90, "entity-fact-overlap"
        # tie-break: fact whose subject (first word) is in query wins
        subj = [s for s in scored if s[0] == scored[0][0]
                and s[1].split()[0].lower() in content]
        if len(subj) == 1:
            return subj[0][1], 0.88, "entity-subject-tiebreak"
        # tie: only if top facts agree on answer value tail, else fallback
        return None, 0.0, "entity-ambiguous-fallback"
    # single-token dictionary fallback only if query is just the word
    if len(toks) == 1:
        t = toks[0]
        if t in BN_EN: return BN_EN[t], 0.95, "word-bn-en"
        if t in EN_BN: return EN_BN[t], 0.95, "word-en-bn"
        if t in CAPITALS: return CAPITALS[t], 0.95, "word-capital"
    return None, 0.0, "fallback-student"

# ---------- knowledge expansion (meaningful, budget-capped) ----------
BUDGET = 638990
def slot(c, k, v): return len(c) + len(k) + len(str(v)) + 2

def expansion():
    """Priority-ordered meaningful tables. Returns dict, generated flag per cat."""
    out = {}
    def add(cat, k, v):
        k = str(k).lower().strip()
        if (cat, k) not in KB and (cat, k) not in out:
            out[(cat, k)] = str(v)
    # own facts: antonyms, synonyms, irregular verbs, comparatives
    antonyms = "hot cold|big small|fast slow|happy sad|good bad|easy hard|rich poor|young old|new old|high low|long short|wide narrow|heavy light|strong weak|bright dark|full empty|open closed|early late|near far|inside outside|up down|left right|true false|safe dangerous|quiet loud|clean dirty|soft hard|wet dry|deep shallow|thick thin|brave afraid|kind cruel|polite rude|busy free|hungry full|awake asleep|alive dead|same different|more less|first last|always never|everyone nobody|everything nothing|begin end|win lose|buy sell|give take|come go|ask answer|laugh cry|love hate|remember forget|arrive leave|push pull|rise fall"
    for p in antonyms.split("|"):
        a, b = p.split(); add("antonym", a, b); add("antonym", b, a)
    irregular = "go went|come came|see saw|eat ate|drink drank|write wrote|read read|speak spoke|take took|give gave|find found|think thought|buy bought|bring brought|teach taught|catch caught|run ran|swim swam|sing sang|begin began|break broke|choose chose|drive drove|fall fell|feel felt|forget forgot|get got|grow grew|know knew|leave left|lose lost|make made|meet met|pay paid|say said|sell sold|send sent|sit sat|sleep slept|stand stood|tell told|understand understood|win won|wear wore|build built|keep kept|let let|put put|cut cut|hit hit|set set|shut shut|cost cost|hurt hurt"
    for p in irregular.split("|"):
        a, b = p.split(); add("verb-irregular-past", a, b)
    # Bangladesh districts (64) -> division (own fact list)
    districts = {
     "dhaka":"Dhaka","gazipur":"Dhaka","narayanganj":"Dhaka","tangail":"Dhaka","kishoreganj":"Dhaka","manikganj":"Dhaka","munshiganj":"Dhaka","narsingdi":"Dhaka","faridpur":"Dhaka","gopalganj":"Dhaka","madaripur":"Dhaka","rajbari":"Dhaka","shariatpur":"Dhaka",
     "chattogram":"Chattogram","coxs bazar":"Chattogram","cumilla":"Chattogram","feni":"Chattogram","brahmanbaria":"Chattogram","rangamati":"Chattogram","noakhali":"Chattogram","chandpur":"Chattogram","lakshmipur":"Chattogram","khagrachhari":"Chattogram","bandarban":"Chattogram",
     "rajshahi":"Rajshahi","bogura":"Rajshahi","pabna":"Rajshahi","sirajganj":"Rajshahi","naogaon":"Rajshahi","natore":"Rajshahi","joypurhat":"Rajshahi","chapainawabganj":"Rajshahi",
     "khulna":"Khulna","jashore":"Khulna","kushtia":"Khulna","satkhira":"Khulna","bagerhat":"Khulna","chuadanga":"Khulna","jhenaidah":"Khulna","magura":"Khulna","meherpur":"Khulna","narail":"Khulna",
     "barishal":"Barishal","bhola":"Barishal","patuakhali":"Barishal","pirojpur":"Barishal","barguna":"Barishal","jhalokati":"Barishal",
     "sylhet":"Sylhet","moulvibazar":"Sylhet","habiganj":"Sylhet","sunamganj":"Sylhet",
     "rangpur":"Rangpur","dinajpur":"Rangpur","kurigram":"Rangpur","gaibandha":"Rangpur","nilphamari":"Rangpur","panchagarh":"Rangpur","thakurgaon":"Rangpur","lalmonirhat":"Rangpur",
     "mymensingh":"Mymensingh","jamalpur":"Mymensingh","netrokona":"Mymensingh","sherpur":"Mymensingh"}
    for d, div in districts.items():
        add("bd-district-division", d, div)
    # unit conversion factors (own)
    units = {"km to m":1000,"m to cm":100,"cm to mm":10,"kg to g":1000,"g to mg":1000,
             "litre to ml":1000,"hour to minute":60,"minute to second":60,"day to hour":24,
             "week to day":7,"year to day":365,"mile to km":1.609,"inch to cm":2.54,
             "foot to inch":12,"yard to foot":3,"pound to kg":0.454,"tonne to kg":1000,
             "acre to sqm":4047,"hectare to sqm":10000,"sqkm to sqm":1000000}
    for k, v in units.items(): add("unit-factor", k, v)
    # ASCII code table (systematic)
    for code in range(32, 127):
        add("ascii-code", chr(code) if chr(code).isalnum() else f"char{code}", code)
        add("code-ascii", code, chr(code))
    # systematic generated tables (counted as generated-rule knowledge)
    ones = ["zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"]
    tens = ["","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"]
    def words(n):
        if n < 20: return ones[n]
        if n < 100: return tens[n//10] + (("-"+ones[n%10]) if n % 10 else "")
        if n < 1000:
            r = n % 100
            return ones[n//100] + " hundred" + ((" " + words(r)) if r else "")
        return words(n//1000) + " thousand" + ((" " + words(n % 1000)) if n % 1000 else "")
    for n in range(1000, 10000):
        add("number-word", n, words(n)); add("word-number", words(n), n)
    # roman numerals 1-3999
    roman_table = [(1000,"m"),(900,"cm"),(500,"d"),(400,"cd"),(100,"c"),(90,"xc"),
                   (50,"l"),(40,"xl"),(10,"x"),(9,"ix"),(5,"v"),(4,"iv"),(1,"i")]
    for n in range(1, 4000):
        x, r = n, ""
        for v, s in roman_table:
            while x >= v: r += s; x -= v
        add("roman", n, r.upper()); add("roman-value", r, n)
    # squares / cubes / sqrt table 1-2000
    for n in range(1, 2001):
        add("square", n, n*n); add("cube", n, n*n*n)
    # prime table to 20000 (sieve, systematic)
    N = 20000; sieve = bytearray(b"\x01") * (N+1); sieve[0:2] = b"\x00\x00"
    for i in range(2, int(N**0.5)+1):
        if sieve[i]: sieve[i*i::i] = b"\x00" * len(sieve[i*i::i])
    for n in range(2, N+1):
        if sieve[n]: add("prime", n, "prime")
    # calendar: month days, weekday of Jan 1 per year 2000-2050 (computed)
    import datetime
    for y in range(2000, 2051):
        add("jan1-weekday", y, datetime.date(y, 1, 1).strftime("%A"))
        add("leap-year", y, "yes" if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else "no")
    return out

GENERATED_CATS = {"number-word","word-number","roman","roman-value","square","cube",
                  "prime","ascii-code","code-ascii","jan1-weekday","leap-year"}

def fill_budget():
    exp = expansion()
    kept, used = {}, 0
    # diversity first: own facts, then roman/square/cube/prime/ascii/calendar;
    # number-word pairs last (both directions atomically) to fill remainder
    order = {"antonym":0,"verb-irregular-past":0,"bd-district-division":0,
             "unit-factor":0,"roman":1,"roman-value":1,"square":2,"cube":2,
             "prime":3,"ascii-code":4,"code-ascii":4,"jan1-weekday":5,
             "leap-year":5,"number-word":9,"word-number":9}
    items = [(kv) for kv in exp.items() if kv[0][0] not in ("number-word","word-number")]
    items.sort(key=lambda kv: order.get(kv[0][0], 6))
    for (c, k), v in items:
        s = slot(c, k, v)
        if used + s > BUDGET: continue
        kept[(c, k)] = v; used += s
    for n in range(1000, 10000):
        pair = [(("number-word", str(n)), exp.get(("number-word", str(n))))]
        w = pair[0][1]
        if w is None: continue
        pair.append((("word-number", w), str(n)))
        s = sum(slot(c, k, v) for (c, k), v in pair)
        if used + s > BUDGET: break
        for (c, k), v in pair: kept[(c, k)] = v
        used += s
    return kept, used

if __name__ == "__main__":
    kept, used = fill_budget()
    from collections import Counter
    gen = sum(1 for c, _ in kept if c in GENERATED_CATS)
    print(f"expansion entries {len(kept)} slots {used}/{BUDGET} remaining {BUDGET-used}")
    print(f"own-fact entries {len(kept)-gen} generated-rule entries {gen}")
    print(dict(Counter(c for c, _ in kept)))
    for q in ["bangladesh er rajdhani ki", "বাংলাদেশের রাজধানী কি", "capital of japan?",
               "pani mane ki", "water er bangla ki", "bangldesh er rajdhani",
               "red hex ki", "capital of atlantis", "xyzqq mane ki"]:
        print(q, "->", answer(q))
    data = {f"{c}\t{k}": v for (c, k), v in sorted(kept.items())}
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "weight-editor-experiments", "custom-knowledge-expansion.json")
    open(p, "w").write(json.dumps(data, ensure_ascii=False, sort_keys=True))
    print("saved", os.path.normpath(p), os.path.getsize(p))
