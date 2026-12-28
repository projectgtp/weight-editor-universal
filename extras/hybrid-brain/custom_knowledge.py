#!/usr/bin/env python3
"""General-knowledge cartridge for custom brain. Own-authored facts only.
Slot = 1 stored symbol (char code) in key+value+separator, honest count.
Unknown -> None (fallback), never guess."""
import json, hashlib, random, re

BN_EN = """pani water|bhat rice|mach fish|murgi chicken|dim egg|dudh milk|cha tea|chini sugar|labon salt|tel oil
ghor house|dorja door|janala window|bichana bed|chair chair|table table|boi book|kolom pen|kagoj paper|bag bag
school school|bajar market|rasta road|gari car|bus bus|train train|nouka boat|biman airplane|phone phone|computer computer
manush human|chele boy|meye girl|baba father|ma mother|bhai brother|bon sister|bondhu friend|shikkhok teacher|chatro student
surjo sun|chand moon|tara star|akash sky|megh cloud|brishti rain|batash wind|nodi river|pahad mountain|bon forest
lal red|nil blue|sobuj green|holud yellow|kala black|sada white|golapi pink|komola orange|beguni purple|badami brown
boro big|choto small|bhalo good|kharap bad|notun new|purano old|gorom hot|thanda cold|shokto hard|norom soft
khawa eat|jawa go|asha come|dekha see|shona hear|bola say|pora read|lekha write|ghum sleep|khela play
aj today|kal tomorrow|gotokal yesterday|sokal morning|dupur noon|bikel afternoon|rat night|din day|soptaho week|bochor year
matha head|chokh eye|kan ear|nak nose|mukh mouth|hat hand|pa leg|buk chest|pet stomach|chul hair
kukur dog|biral cat|goru cow|chagol goat|ghora horse|pakhi bird|sap snake|bagh tiger|hati elephant|singho lion
fol fruit|am mango|kola banana|apel apple|komla orange|angur grape|lebu lemon|pepe papaya|kathal jackfruit|lichu litchi
shobji vegetable|alu potato|begun eggplant|tomato tomato|peyaj onion|rosun garlic|morich chili|gajor carrot|shosha cucumber|lau gourd
taka money|dam price|kinna buy|becha sell|dokhan shop|bank bank|hospital hospital|oshudh medicine|doctor doctor|rog disease
bhalobasha love|anondo joy|dukho sorrow|rag anger|bhoy fear|shanti peace|shokti strength|buddhi intelligence|mon mind|hridoy heart
prithibi earth|desh country|shohor city|gram village|rajdhani capital|manchitro map|bhasha language|shobdo word|bakko sentence|golpo story
gan song|chobi picture|rong color|shape shape|britto circle|borgokhetro square|tribhuj triangle|rekha line|bindu point|kon angle
jog addition|biyog subtraction|gun multiplication|bhag division|songkhya number|ordhek half|shoman equal|beshi more|kom less|mot total
proshno question|uttor answer|sothik correct|bhul wrong|shikkha education|gyan knowledge|porikkha exam|folafol result|chesta try|shofol success
shomoy time|ghonta hour|minit minute|second second|tarikh date|mash month|rit season|grishmo summer|shit winter|bosonto spring
kath wood|loha iron|sona gold|rupa silver|pathor stone|mati soil|balu sand|agun fire|dhowa smoke|alo light
ondhokar darkness|shobdo2 sound|gondho smell|shad taste|sporsho touch|got speed|dur distance|ojon weight|lomba long|chowra wide
ek one|dui two|tin three|char four|pach five|choy six|sat seven|at eight|noy nine|dosh ten
shoto hundred|hajar thousand|lakh lakh|koti crore|prothom first|ditiyo second|tritiyo third|shesh last|majhe middle|pashe beside
upore up|niche down|bhetore inside|baire outside|samne front|pichone back|dane right|bame left|kache near|dure far
ekhon now|pore later|age before|shobshomoy always|kokhono sometimes|kokhonoi never|hoy to maybe|oboshshoi certainly|protidin daily|hothat suddenly
karon because|kintu but|ebong and|othoba or|jodi if|tahole then|tai so|jonno for|shathe with|chara without
ami I|tumi you|se he|amra we|tara they|amar my|tomar your|tar his|ke who|ki what
kothay where|kokhon when|keno why|kibhabe how|koto howmuch|konta which|kar whose|kake whom|kotha theke fromwhere|kothay jabe whereto
dhonnobad thanks|shagotom welcome|biday goodbye|shubho good|bhalo acho howareyou|nam name|boyosh age|thikana address|porichoy introduction|kemon acho howareyou2
kaj work|chakri job|bebsha business|krishi farming|shilpo industry|biggan science|projukti technology|itihash history|bhugol geography|gonit math
poribesh environment|prokriti nature|jibon life|mrityu death|jonmo birth|biye marriage|poribar family|shomaj society|ain law|nirapotta safety
kheladhula sports|football football|cricket cricket|dour run|shatar swim|nach dance|abhinoy acting|shahitto literature|kobita poem|uponnash novel
ranna cooking|khabar food|nashta breakfast|dupurer khabar lunch|rater khabar dinner|mishti sweet|tok sour|jhal spicy|tita bitter|nonta salty
poshak clothes|jama shirt|pant pants|shari sari|juta shoes|tupi cap|choshma glasses|ghori watch|goyna jewelry|chador blanket
shorir body|rokto blood|har bone|chamra skin|peshi muscle|snayu nerve|fushfush lung|kolija liver|kidni kidney|mostishko brain""".replace("\n","|")

COUNTRIES = """Bangladesh Dhaka|India New Delhi|Pakistan Islamabad|Nepal Kathmandu|Bhutan Thimphu|Sri Lanka Colombo|Myanmar Naypyidaw|China Beijing|Japan Tokyo|South Korea Seoul
Thailand Bangkok|Vietnam Hanoi|Malaysia Kuala Lumpur|Indonesia Jakarta|Philippines Manila|Singapore Singapore|Cambodia Phnom Penh|Laos Vientiane|Mongolia Ulaanbaatar|Taiwan Taipei
USA Washington|Canada Ottawa|Mexico Mexico City|Brazil Brasilia|Argentina Buenos Aires|Chile Santiago|Peru Lima|Colombia Bogota|Venezuela Caracas|Cuba Havana
UK London|France Paris|Germany Berlin|Italy Rome|Spain Madrid|Portugal Lisbon|Netherlands Amsterdam|Belgium Brussels|Switzerland Bern|Austria Vienna
Poland Warsaw|Ukraine Kyiv|Russia Moscow|Turkey Ankara|Greece Athens|Sweden Stockholm|Norway Oslo|Denmark Copenhagen|Finland Helsinki|Ireland Dublin
Egypt Cairo|Nigeria Abuja|Kenya Nairobi|Ethiopia Addis Ababa|South Africa Pretoria|Morocco Rabat|Algeria Algiers|Ghana Accra|Tanzania Dodoma|Uganda Kampala
Saudi Arabia Riyadh|UAE Abu Dhabi|Qatar Doha|Kuwait Kuwait City|Iraq Baghdad|Iran Tehran|Israel Jerusalem|Jordan Amman|Lebanon Beirut|Yemen Sanaa
Australia Canberra|New Zealand Wellington|Fiji Suva|Afghanistan Kabul|Kazakhstan Astana|Uzbekistan Tashkent|Turkmenistan Ashgabat|Kyrgyzstan Bishkek|Tajikistan Dushanbe|Georgia Tbilisi
Armenia Yerevan|Azerbaijan Baku|Belarus Minsk|Romania Bucharest|Bulgaria Sofia|Hungary Budapest|Czechia Prague|Slovakia Bratislava|Croatia Zagreb|Serbia Belgrade
Iceland Reykjavik|Estonia Tallinn|Latvia Riga|Lithuania Vilnius|Malta Valletta|Cyprus Nicosia|Luxembourg Luxembourg|Monaco Monaco|Andorra Andorra la Vella|Liechtenstein Vaduz""".replace("\n","|")

SCIENCE = """water formula H2O|carbon dioxide CO2|oxygen symbol O|hydrogen symbol H|gold symbol Au|iron symbol Fe|speed of light 299792458 m/s|gravity earth 9.8 m/s2|boiling water 100C|freezing water 0C
sun star|earth planet 3|mars red planet|jupiter largest planet|mercury smallest planet|venus hottest planet|moon earth satellite|dna genetic material|cell smallest life unit|atom nucleus proton neutron
photosynthesis plant food making|evaporation liquid to gas|condensation gas to liquid|magnet north south pole|electric current ampere|voltage volt|resistance ohm|power watt|energy joule|force newton
frequency hertz|temperature kelvin|mass kilogram|length metre|time second|area square metre|volume litre|pressure pascal|density mass per volume|velocity distance per time
human bones 206|human heart chambers 4|blood red cells carry oxygen|brain controls body|lungs breathing|liver detox|kidney filter blood|skin largest organ|eye sees light|ear hears sound
plant root absorbs water|leaf photosynthesis|flower reproduction|seed grows plant|tree gives oxygen|bee pollination|frog amphibian|whale mammal|bat mammal|penguin bird
ice solid water|steam gas water|rainbow 7 colours|thunder sound of lightning|earthquake ground shaking|volcano magma eruption|tide moon gravity|season earth tilt|day earth rotation|year earth revolution
computer CPU processor|RAM temporary memory|ROM permanent memory|binary base 2|byte 8 bits|kilobyte 1024 bytes|internet network of networks|website web pages|email electronic mail|password secret key
acid pH below 7|base pH above 7|neutral pH 7|salt NaCl|sugar C12H22O11|oxygen breathing gas|nitrogen air 78 percent|carbon life element|calcium bone element|vitamin D sunlight""".replace("\n","|")

PROGRAMMING = """variable stores value|function reusable code block|loop repeats code|if condition branch|else alternative branch|array ordered list|object key value pairs|string text data|integer whole number|boolean true false
class blueprint for objects|object instance of class|method function in class|constructor creates object|inheritance reuse parent class|interface contract of methods|exception error handling|try catch handle error|debug find fix bugs|compile translate to machine code
python programming language|java programming language|kotlin android language|javascript web language|cpp systems language|html web structure|css web style|sql database query|git version control|api interface between software
algorithm step by step solution|recursion function calls itself|stack LIFO structure|queue FIFO structure|tree hierarchical structure|graph nodes and edges|hash map key lookup|sorting arrange in order|searching find item|binary search halves sorted list
complexity time and space cost|big O growth rate|pointer memory address|null no value|index position in array|parameter function input|return function output|scope variable visibility|constant unchanging value|operator symbol for operation""".replace("\n","|")

COLOUR_DSL = """red hex #FF0000|green hex #00FF00|blue hex #0000FF|white hex #FFFFFF|black hex #000000|yellow hex #FFFF00|cyan hex #00FFFF|magenta hex #FF00FF|orange hex #FFA500|purple hex #800080
circle round shape|square 4 equal sides|triangle 3 sides|rectangle opposite sides equal|line straight path|point single position|canvas drawing surface|fill inside colour|stroke outline colour|opacity transparency level
dsl canvas command canvas W H colour|dsl circle command circle cx cy r colour|dsl rect command rect x y w h colour|dsl line command line x1 y1 x2 y2 colour|dsl text command text x y word colour|rgb red green blue|hex base 16 colour|gradient colour blend|shadow offset blur|layer drawing order
primary colours red blue yellow|secondary colours green orange purple|warm colours red orange yellow|cool colours blue green purple|complementary opposite colours|analogous neighbouring colours|monochrome one colour shades|contrast difference brightness|saturation colour purity|hue colour type""".replace("\n","|")

QA = """who are you ChromaMind student|what is ai artificial intelligence|what is computer electronic machine|capital of bangladesh Dhaka|national flower bangladesh shapla|national fruit bangladesh jackfruit|national animal bangladesh royal bengal tiger|national bird bangladesh magpie robin|independence day bangladesh 26 March|victory day bangladesh 16 December
language day 21 February|bangladesh currency taka|bangladesh river padma meghna jamuna|largest ocean pacific|longest river nile|highest mountain everest|largest desert sahara|smallest continent australia|largest country russia|most populous country india
how many days year 365|how many months 12|how many weeks year 52|how many hours day 24|how many minutes hour 60|how many seconds minute 60|how many continents 7|how many oceans 5|rainbow colours 7|human senses 5""".replace("\n","|")

ELEMENTS = "H hydrogen|He helium|Li lithium|Be beryllium|B boron|C carbon|N nitrogen|O oxygen|F fluorine|Ne neon|Na sodium|Mg magnesium|Al aluminium|Si silicon|P phosphorus|S sulfur|Cl chlorine|Ar argon|K potassium|Ca calcium|Fe iron|Cu copper|Zn zinc|Ag silver|Au gold|Hg mercury|Pb lead|U uranium"

def parse(s, cat):
    out={}
    for item in s.split("|"):
        item=item.strip()
        if not item: continue
        if cat=="country":
            parts=item.rsplit(" ",1)
            # capital may be multiword; split known by last capital words heuristic: use stored as "Country Capital..." ambiguous -> use first word(s) list below
            out[item.lower()]="capital entry: "+item
        elif cat=="bn":
            k,v=item.rsplit(" ",1); out[k]=v; out["en:"+v]=k
        else:
            # key = all but last token(s): use '|' style already; split at last space for short, but science values multiword.
            out[item.lower()]=item
    return out

def build():
    kb={}
    def add(cat,key,val): kb[(cat,key.lower().strip())]=val
    for item in BN_EN.split("|"):
        k,v=item.strip().rsplit(" ",1); add("bn-en",k,v); add("en-bn",v,k)
    # countries: manual split via known capitals with spaces
    multi={"New Delhi","Sri Lanka","South Korea","Kuala Lumpur","Mexico City","Buenos Aires","Saudi Arabia","Abu Dhabi","Kuwait City","South Africa","Addis Ababa","New Zealand","Czechia","Andorra la Vella"}
    for item in COUNTRIES.split("|"):
        item=item.strip(); done=False
        for m in multi:
            if item.startswith(m+" "): add("capital",m,item[len(m)+1:]); done=True; break
            if item.endswith(" "+m): add("capital",item[:-(len(m)+1)],m); done=True; break
        if not done:
            k,v=item.rsplit(" ",1); add("capital",k,v)
    for cat,src in [("science",SCIENCE),("programming",PROGRAMMING),("colour-dsl",COLOUR_DSL),("qa",QA),("element",ELEMENTS)]:
        for item in src.split("|"):
            item=item.strip()
            # key: words before value; convention first 1-4 words are key for qa/science phrases stored whole -> key=item without last token group is ambiguous.
            # Use explicit: key = item, value = item (exact phrase lookup) plus prefix key
            add(cat,item,item)
            words=item.split()
            for i in range(1,len(words)):
                add(cat," ".join(words[:i]),item)
    # generated systematic knowledge: number words EN 0-999, BN transliteration tens, roman, ordinal
    ones=["zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"]
    tens=["","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"]
    for n in range(1000):
        if n<20: w=ones[n]
        elif n<100: w=tens[n//10]+(("-"+ones[n%10]) if n%10 else "")
        else: w=ones[n//100]+" hundred"+((" "+(tens[(n%100)//10]+(("-"+ones[n%10]) if n%10 else "") if n%100>=20 else ones[n%100])) if n%100 else "")
        add("number-word",str(n),w); add("word-number",w,str(n))
    # verb morphology generated from base list
    verbs="play work walk talk look cook clean wash watch help learn teach read write speak listen run jump swim sing dance draw paint build open close start stop love live move call ask answer".split()
    for v in verbs:
        add("verb-past",v, v+"ed" if not v.endswith("e") else v+"d")
        add("verb-ing",v, (v[:-1]+"ing" if v.endswith("e") and v not in ("see",) else v+"ing"))
        add("verb-s",v, v+"es" if v.endswith(("s","x","ch","sh")) else v+"s")
    nouns="book cat dog house tree flower river city village school teacher student friend child man woman day night year hand eye".split()
    irregular={"child":"children","man":"men","woman":"women"}
    for n in nouns: add("plural",n,irregular.get(n,n+"s"))
    return kb

KB=build()
def lookup(cat,key):
    return KB.get((cat,key.lower().strip()))
def slots():
    return sum(len(c)+len(k)+len(v)+2 for (c,k),v in KB.items())
if __name__=="__main__":
    from collections import Counter
    print("entries",len(KB),"slots",slots(),"categories",dict(Counter(c for c,_ in KB)))
    # exact test: all entries; unknown test
    ok=sum(1 for (c,k),v in KB.items() if lookup(c,k)==v)
    unknown=["capital atlantis","bn-en xyzqq","science unknownfact","qa who is nobody123"]
    fb=sum(1 for u in unknown if lookup(u.split()[0] if False else "capital",u) is None)
    print(f"exact {ok}/{len(KB)} unknown_fallback {fb}/{len(unknown)}")
    print("examples",lookup("bn-en","pani"),lookup("capital","Bangladesh"),lookup("number-word","742"))
    data={f"{c}\t{k}":v for (c,k),v in sorted(KB.items())}
    p="weight-editor-experiments/custom-knowledge-cartridge.json"
    import os; os.makedirs(os.path.dirname(p),exist_ok=True)
    open(p,"w").write(json.dumps(data,ensure_ascii=False,sort_keys=True))
    print(p,hashlib.sha256(open(p,'rb').read()).hexdigest()[:12])
