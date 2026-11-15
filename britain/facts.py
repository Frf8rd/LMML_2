import re, unicodedata
from collections import Counter

def norm(t):
    t = unicodedata.normalize('NFKD', t).encode('ascii','ignore').decode().lower()
    return t.replace('\u2019',"'")

ENT = {  # canonical -> regex (on accent-stripped lowercase)
 'aromi':r'aromi','alimentum':r'alimentum','bibimbap':r'bibimbap house|bibimbap','bluespice':r'blue spice',
 'brownscam':r'browns cambridge|browns','clowns':r'clowns','cocum':r'cocum','cotto':r'cotto',
 'fitz':r'fitzbillies','giraffe':r'giraffe','greenman':r'green man','lochfyne':r'loch fyne',
 'midsummer':r'midsummer house|midsummer','strada':r'strada','tasteofcam':r'taste of cambridge',
 'cambblue':r'(?:the )?cambridge blue','cricketers':r'(?:the )?cricketers','dumpling':r'(?:the )?dumpling tree',
 'eagle':r'(?:the )?eagle','goldcurry':r'(?:the )?golden curry','goldpalace':r'(?:the )?golden palace',
 'mill':r'(?:the )?mill\b','olivegrove':r'(?:the )?olive grove','phoenix':r'(?:the )?phoenix','plough':r'(?:the )?plough',
 'punter':r'(?:the )?punter','riceboat':r'(?:the )?rice boat','twentytwo':r'(?:the )?twenty two|(?:the )?22\b',
 'vaults':r'(?:the )?vaults','waterman':r'(?:the )?waterman','wrestlers':r'(?:the )?wrestlers',
 'travellers':r'travellers rest beefeater|travellers rest|beefeater','wildwood':r'wildwood','zizzi':r'zizzi',
 'allbarone':r'all bar one','avalon':r'avalon','burgerking':r'burger king','adriatic':r'(?:cafe )?adriatic',
 'brazil':r'(?:cafe )?brazil','rouge':r'(?:cafe )?rouge','sicilia':r'(?:cafe )?sicilia','clarehall':r'clare hall',
 'crowne':r'crow?ne? plaza(?: hotel)?','holidayinn':r'express by holiday inn|holiday inn express|holiday inn',
 'raja':r'raja indian cuisine|raja','rainbow':r'rainbow vegetarian cafe|rainbow','ranch':r'(?:the )?ranch',
 'bakers':r'(?:the )?bakers','portland':r'(?:the )?portland arms|portland arms','sorrento':r'(?:the )?sorrento',
 'yippee':r'yippee noodle bar|yippee',
}
ENT_RE = sorted(((k,re.compile(r'\b(?:'+v+r')')) for k,v in ENT.items()), key=lambda kv:-len(kv[1].pattern))
NEARCTX = re.compile(r'(?:near|nearby|next to|close to|beside|by|around|neighbou?r|opposite|close by|along side|alongside|adjacent to|not far from|walking distance (?:of|from|to))\s*(?:the\s*)?$')

def entities(text):
    """return (placeholder text, list of (canon,start,end))"""
    t = norm(text); hits=[]; taken=[False]*len(t)
    for k,rx in ENT_RE:
        for m in rx.finditer(t):
            if any(taken[m.start():m.end()]): continue
            for i in range(m.start(),m.end()): taken[i]=True
            hits.append((k,m.start(),m.end()))
    hits.sort(key=lambda h:h[1])
    out=[];last=0
    for k,s,e in hits:
        out.append(t[last:s]); out.append(' ENT ' ); last=e
    out.append(t[last:])
    return ''.join(out), hits, t

# slot patterns: (slot,value) -> regex.  Applied after entity masking.
P = {}
def add(slot,val,rx): P[(slot,val)] = re.compile(rx)
add('eat','coffee',r'coffee ?shop|coffee ?house|\bcafe\b|\bcoffee\b|\bcaf\b')
add('eat','pub',r'\bpub\b|\bbar\b')
add('eat','restaurant',r'restaurant|eatery|diner\b|dining')
for v,rx in {'chinese':r'chinese','english':r'english|british','french':r'french','indian':r'indian|curry',
  'italian':r'italian|pizza|pasta','japanese':r'japanese|sushi','fastfood':r'fast[ -]?food|burger|fries|chips'}.items():
    add('food',v,rx)
add('food','asian',r'oriental|asian')
RATE_WORDS = r'(?:customer |consumer )?(?:rating|ratings|rated|review|reviews|score|scores|satisfaction)'
add('rating','low',r'\b(?:1|one) of (?:5|five)\b|\b(?:1|one)[ -]?(?:out of (?:5|five) )?stars?\b|\b(?:1|one) out of (?:5|five)\b|\blow(?:ly)?[ -]?(?:customer )?(?:rating|ratings|rated|reviews?|scores?)\b|\blow customer\b|\bpoor(?:ly)? ?(?:customer )?(?:rated|rating|ratings|reviews?)?\b|\bbad ratings?\b')
add('rating','mid',r'\b(?:3|three) of (?:5|five)\b|\b(?:3|three)[ -]?(?:out of (?:5|five) )?stars?\b|\b(?:3|three) out of (?:5|five)\b|\baverage[ -]?(?:customer )?(?:rating|ratings|rated|reviews?|scores?)\b|\bmedium[ -]?(?:customer )?(?:rating|ratings|rated)\b|\bmoderate(?:ly)?[ -]?(?:customer )?(?:rating|ratings|rated)\b|\brated (?:as )?average\b|\baverage customer\b|\bmid[ -]?(?:customer )?(?:rating|rated)')
add('rating','high',r'\b(?:5|five) of (?:5|five)\b|\b(?:5|five)[ -]?(?:out of (?:5|five) )?stars?\b|\b(?:5|five) out of (?:5|five)\b|\bhigh(?:ly)?[ -]?(?:customer )?(?:rating|ratings|rated|reviews?|scores?)\b|\bhigh customer\b|\btop[ -]?rated\b|\bexcellent (?:customer )?(?:rating|ratings|reviews?)\b|\bgreat (?:customer )?(?:rating|ratings|reviews?)\b|\bhighly[ -]rated\b|\bhighly recommended\b|\bhighly reviewed\b|\bhigh rated\b')
add('price','low',r'\bcheap|inexpensive|low[ -]?(?:cost|price|priced|prices|pricing|price range|range)\b|affordable|budget|less than (?:\xa3|)20|under (?:\xa3|)20|below (?:\xa3|)20|(?:\xa3|)20 or (?:less|under)|\blow[ -]end\b|\breasonabl[ey]|cost[- ]friendly|bargain|(?:prices?|priced|cost\w*) (?:are |is )?low')
add('price','mid',r'(?:\xa3|)20 ?(?:-|to|and) ?(?:\xa3|)25|twenty (?:to |-)?(?:twenty[- ]five)|\bmoderate(?:ly)?\b(?! ?(?:rating|rated|ratings))|average[ -]?(?:priced|price|prices|pricing|cost|costs|range)|(?:priced|price|prices) (?:\w+ )?average|mid[ -]?(?:range|priced|price|prices)|medium[ -]?(?:range|priced|price|prices)|middle[ -]?(?:of the road|priced|range)|average (?:\w+ )?(?:food|meals?|prices?)|priced (?:\w+ )?(?:moderately|average)|fairly priced|decent (?:price|prices)|normal prices?')
add('price','high',r'expensive|pricey|pricy|high[ -]?(?:end|price|priced|prices|pricing|cost|range|price range)\b|(?:more|over|above|greater|higher) than (?:\xa3|)30|(?:over|above) (?:\xa3|)30|\bupscale|\bupmarket|costly|(?:prices?|priced|cost\w*) (?:are |is )?high|\bpremium')
add('area','river',r'river|waterfront|by the water|water\b')
add('area','city',r'city ?cent(?:re|er)|(?:cent(?:re|er)|middle|heart) of (?:the |a )?(?:city|town)|town ?cent(?:re|er)|downtown|\bcentral\b|\bcenter of\b')
FAM_NO = re.compile(r"(?:not|n't|non[- ]?|isn't|no|never)[ -]+(?:a |an |very |really |overly )?(?:\w+[ -])?(?:family|kid|kids|child|children|families)[ -]?(?:friendly|oriented|suitable|welcome|safe)|adults? only|adults?[ -]oriented|adults?[ -]friendly|(?:no|not|n't) (?:allow\w* )?(?:children|kids|families)|not (?:suitable|good|great|ideal|welcome)\w* (?:for|to) (?:the )?(?:family|families|children|kids)|(?:children|kids|families) (?:are|aren't|not) (?:not )?(?:welcome|allowed)|not (?:welcome|allow)\w*|unfriendly|(?:family|kid|child)[ -]unfriendly|for adults")
FAM_YES = re.compile(r"(?:family|families|kids?|child|children)[ -]?(?:friendly|oriented|welcome|suitable|focused)|(?:suitable|good|great|perfect|ideal|welcoming) (?:for|to) (?:the )?(?:families|family|kids|children)|welcomes? (?:\w+ )?(?:families|family|kids|children)|(?:bring|with) (?:the |your )?(?:kids|children|family)|(?:families|kids|children) (?:are )?welcome|family[ -]fun|family (?:place|setting|dining|environment|atmosphere|venue|restaurant|establishment)|friendly to (?:the )?(?:families|kids|children)|child[ -]friendly|kid[ -]friendly|(?:kids?|child(?:ren)?)[ -]friendly")


PRICE_N={'price','prices','priced','pricing','cost','costs','costing','range','ranges','pricey'}
RATE_N={'rating','ratings','rated','rate','rates','review','reviews','score','scores','customer','customers','satisfaction','star','stars'}
LV={'high':'high','higher':'high','highly':'high','low':'low','lower':'low','poor':'low','poorly':'low','bad':'low',
    'average':'mid','moderate':'mid','moderates':'mid','moderately':'mid','medium':'mid','mid':'mid','middle':'mid'}
GOOD={'good','great','excellent','best','top','amazing','fantastic','outstanding'}
NEG={'not','no',"n't",'dont','doesnt','isnt','arent','never','without'}
FAM_NO2 = re.compile(r"\b(?:not|no|n't|non|never|without)\b(?:(?!\b(?:but|and|with|that|which|while|however)\b)[^.,;]){0,28}?\b(?:famil\w*|kids?|child\w*)\b|adults? only|adults?[ -]?(?:oriented|friendly)|unfriendly|for adults|(?:famil\w*|kids?|child\w*)[ -]unfriendly|not welcome|(?:famil\w*|kids?|child\w*|ppl|people)[^.,;]{0,12}(?:not|aren't|are not) (?:allowed|welcome)")
FAM_YES2 = re.compile(r"(?:family|families|kids?|child|children)[ -]?(?:friendly|oriented|welcome|suitable|focused|style|fun|frenzied\w*|place|pub|restaurant|setting|dining|environment|atmosphere|venue|establishment|eatery|run)|(?:suitable|good|great|perfect|ideal|welcoming|open) (?:for|to) (?:the )?(?:families|family|kids|children)|welcom\w* (?:\w+ )?(?:families|family|kids|children)|(?:bring|with) (?:the |your )?(?:kids|children|family)|(?:families|kids|children|family|child) (?:are |is )?(?:also |always )?welcome|friendly to (?:the )?(?:families|kids|children)|for (?:the )?(?:whole )?(?:famil(?:y|ies)|kids|children)|famil(?:y|ies)\b|\bkids?\b|\bchild(?:ren)?\b")

def level_facts(t):
    toks=re.findall(r"[a-z0-9\xa3']+",t.replace('-',' '))
    out=[]
    for i,w in enumerate(toks):
        if w in LV or w in GOOD:
            best=None
            for j in range(max(0,i-4),min(len(toks),i+5)):
                if j==i: continue
                tw=toks[j]
                kind='price' if tw in PRICE_N else ('rating' if tw in RATE_N else None)
                if kind:
                    d=abs(j-i)+(0.4 if j<i else 0)
                    if best is None or d<best[0]: best=(d,kind)
            if not best: continue
            kind=best[1]
            if w in GOOD:
                if kind!='rating': continue
                neg=any(x in NEG for x in toks[max(0,i-3):i])
                out.append(('rating','low' if neg else 'high'))
            else:
                out.append((kind,LV[w]))
    return out

def mentions(text):
    masked,hits,raw = entities(text)
    c = Counter()
    for k,s,e in hits: c[('ent',k)] += 1
    t = masked
    fam_no = len(FAM_NO2.findall(t))
    t2 = FAM_NO2.sub(' ',t)
    fam_yes = len(FAM_YES2.findall(t2))
    if fam_no: c[('family','no')] = fam_no
    if fam_yes: c[('family','yes')] = fam_yes
    for (slot,val),rx in P.items():
        n = len(rx.findall(t2))
        if n: c[(slot,val)] += n
    seen=Counter(level_facts(t2))
    # level facts: take max of explicit-regex count and proximity count (avoid double counting)
    for f,n in seen.items():
        c[f]=max(c[f],n)
    return c, hits, raw