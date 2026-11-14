"""
Two Solitudes - antrenare model (W 9x4096, b 9) pentru seif.

Pune acest fisier in folderul cu materialele (langa corpus.csv, featurize.py etc.) si ruleaza:
    python solve.py --scan            # o data, ca sa vezi cate incidente distincte are corpusul
    python solve.py                   # antreneaza + CV + salveaza my_model.npz
    python solve.py --c 3 --proj-k 3 --synth-w 1.0 --synth-n 300   # variante

Ce rezolva (cele 3 probleme din indicii + vocabularul lipsa):
 1. Duplicate: gruparea inregistrarilor in incidente distincte (exact + aproape-duplicate TF-IDF),
    se pastreaza cate 1 (--per-cluster) reprezentant per incident.
 2. Limba confundata cu hazardul: (a) date sintetice bilingve echilibrate, generate din lexicon scris
    de mana (vocabular de domeniu, NU inregistrari reale), (b) ponderi pe celule (hazard, limba),
    (c) optional: se elimina din spatiul amprentei directiile "limba" (--proj-k).
 3. Dezechilibru intre hazarduri: ponderi pe celule + class balance.
 4. Cuvinte pe care corpusul nu le are: lexiconul include sinonime/termeni vechi (EN+FR).
Nu se foloseste nicio sursa externa de date reale.
"""
import argparse, csv, os, random, re, sys, unicodedata
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold

HAZ = ["flood", "storm", "winter", "wildfire", "drought", "ground", "industrial", "transport", "epidemic"]

# ----------------------------------------------------------------------------------------------
# Lexicon bilingv scris de mana (vocabular de domeniu, inclusiv termeni mai vechi / sinonime)
# ----------------------------------------------------------------------------------------------
LEX = {
 "flood": {
  "en": ["flooding", "flood waters", "river overflow", "a rising river", "a burst dike", "dike failure",
         "ice jam flooding", "the spring freshet", "a flash flood", "inundated streets", "a swollen creek",
         "overflowing banks", "basements under water", "a levee breach", "storm sewer backup",
         "evacuation because of high water", "sandbagging along the river", "water over the roadway",
         "a breached riverbank", "a dam overflow", "the river left its banks", "high water"],
  "fr": ["des inondations", "la crue des eaux", "le debordement de la riviere", "une riviere en crue",
         "la crue printaniere", "un embacle de glace", "la rupture d'une digue", "une crue subite",
         "des rues inondees", "un ruisseau en crue", "des berges debordees", "des sous-sols sous l'eau",
         "une breche dans la levee", "un refoulement des egouts", "une evacuation due a la montee des eaux",
         "des sacs de sable le long de la riviere", "une route submergee", "la montee des eaux",
         "le debordement d'un barrage", "la riviere est sortie de son lit", "les hautes eaux"]},
 "storm": {
  "en": ["a severe thunderstorm", "a hailstorm", "a tornado", "hurricane force winds", "a post-tropical storm",
         "a storm surge", "damaging gusts", "a funnel cloud", "a windstorm", "a lightning strike", "a downburst",
         "a derecho", "a cyclone", "gale force winds", "hail the size of golf balls", "roofs torn off by the wind",
         "trees uprooted by the gale", "power lines down after the gale", "a waterspout", "a tidal surge from the storm",
         "a violent thunderstorm"],
  "fr": ["un orage violent", "une tempete de grele", "une tornade", "des vents d'ouragan", "une tempete post-tropicale",
         "une onde de tempete", "des rafales destructrices", "un nuage en entonnoir", "une tempete de vent",
         "un coup de foudre", "une rafale descendante", "un cyclone", "des vents de tempete",
         "des grelons gros comme des balles de golf", "des toits arraches par le vent",
         "des arbres deracines par la bourrasque", "des fils electriques a terre apres la bourrasque",
         "une trombe marine", "une maree de tempete", "un orage de grele", "un ouragan"]},
 "winter": {
  "en": ["a blizzard", "heavy snowfall", "an ice storm", "freezing rain", "extreme cold", "dangerous wind chill",
         "a whiteout", "snowdrifts blocking the road", "black ice", "a cold snap", "cases of frostbite", "a snow squall",
         "frozen pipes", "glaze ice on the wires", "a snowbound town", "a roof collapse under the snow load",
         "a deep freeze", "a polar vortex", "sleet and ice", "schools closed because of the snow"],
  "fr": ["une tempete de neige", "de la poudrerie", "une forte chute de neige", "une tempete de verglas",
         "de la pluie verglacante", "un froid extreme", "un refroidissement eolien dangereux", "un blizzard",
         "des congeres sur la route", "de la glace noire", "une vague de froid", "des engelures", "une bourrasque de neige",
         "des tuyaux geles", "du verglas sur les fils", "une ville bloquee par la neige",
         "un toit effondre sous le poids de la neige", "un grand froid", "un vortex polaire", "du gresil",
         "des ecoles fermees a cause de la neige"]},
 "wildfire": {
  "en": ["a forest fire", "a wildfire", "a bush fire", "fire crowning through the trees", "smoke from the fire",
         "a fire ban", "an evacuation order because of flames", "water bombers", "firefighters battling the blaze in the timber",
         "thousands of hectares of forest burned", "a grass fire", "showers of embers", "a lightning-caused fire in the boreal forest",
         "a fire guard cut through the bush", "a peat fire", "smoke blanketing the region", "the fire jumped the ridge"],
  "fr": ["un feu de foret", "un incendie de foret", "un feu de brousse", "un feu de cime", "la fumee de l'incendie",
         "une interdiction de faire du feu", "un ordre d'evacuation a cause des flammes", "des avions-citernes",
         "des pompiers aux prises avec le brasier dans la foret", "des milliers d'hectares de foret brules",
         "un feu d'herbe", "une pluie de braises", "un feu allume par la foudre dans la foret boreale", "un coupe-feu dans le bois",
         "un feu de tourbe", "une fumee epaisse sur la region", "le feu a franchi la crete"]},
 "drought": {
  "en": ["a drought", "a dry spell", "a heat wave", "crop failure from lack of rain", "low water levels",
         "water restrictions", "scorching temperatures", "parched fields", "record heat", "a heat dome", "dried-up wells",
         "withered crops", "a poor harvest after months without rain", "a shortage of water for livestock",
         "a heat warning", "streams that ran dry", "extreme heat deaths", "months of dry weather"],
  "fr": ["une secheresse", "une periode seche", "une canicule", "une vague de chaleur", "des recoltes perdues faute de pluie",
         "de bas niveaux d'eau", "des restrictions d'eau", "une chaleur torride", "des champs dessfeches", "une chaleur record",
         "un dome de chaleur", "des puits a sec", "des cultures fletries", "une mauvaise recolte apres des mois sans pluie",
         "une penurie d'eau pour le betail", "un avertissement de chaleur", "des ruisseaux a sec", "des deces lies a la chaleur",
         "des mois de temps sec"]},
 "ground": {
  "en": ["a landslide", "a rockslide", "an avalanche", "an earthquake", "a tremor", "a tsunami", "a mudslide", "a debris flow",
         "violent ground shaking", "aftershocks", "a slope failure", "a sinkhole", "a slide that buried the road",
         "a snow slide down the mountain", "seismic activity", "a fault rupture", "a quake that damaged buildings",
         "a clay slide", "a wave generated by the quake", "a mountainside giving way"],
  "fr": ["un glissement de terrain", "un eboulement de roches", "une avalanche", "un tremblement de terre", "une secousse",
         "un tsunami", "une coulee de boue", "une coulee de debris", "de violentes secousses du sol", "des repliques",
         "une rupture de talus", "un affaissement de terrain", "un glissement qui a enseveli la route",
         "une avalanche qui a devale la montagne", "une activite sismique", "une rupture de faille",
         "un seisme qui a endommage des batiments", "un glissement d'argile", "une vague provoquee par le seisme",
         "le versant de la montagne qui s'est effondre"]},
 "industrial": {
  "en": ["a factory fire", "an explosion", "a chemical spill", "a gas leak", "an oil spill", "a warehouse fire",
         "a refinery blaze", "a pipeline rupture", "a toxic release", "an apartment building fire", "a blast",
         "a boiler explosion", "a bridge collapse", "a power plant failure", "an ammonia leak", "a fuel tank fire",
         "a chemical plant fire", "a water main break", "a structural collapse", "a grain elevator explosion",
         "a coal dust explosion in the mine", "a fire that swept a city block", "a tenement fire"],
  "fr": ["un incendie d'usine", "une explosion", "un deversement de produits chimiques", "une fuite de gaz",
         "un deversement de petrole", "un incendie d'entrepot", "un incendie de raffinerie", "une rupture de pipeline",
         "un rejet toxique", "un incendie dans un immeuble a logements", "une deflagration", "l'explosion d'une chaudiere",
         "l'effondrement d'un pont", "une panne de centrale", "une fuite d'ammoniac", "un incendie de reservoir de carburant",
         "un incendie d'usine chimique", "un bris d'aqueduc", "un effondrement de structure",
         "une explosion dans un silo a grain", "une explosion de poussiere de charbon a la mine",
         "un incendie qui a ravage un quartier"]},
 "transport": {
  "en": ["a train derailment", "a rail collision", "a plane crash", "an aircraft that went down", "a ship that sank",
         "a vessel that ran aground", "a ferry that capsized", "a highway pileup", "a bus collision",
         "a level crossing accident", "a freight train collision", "a collision on the highway", "a runway overrun",
         "a schooner lost at sea", "a tanker aground", "a car crash", "a multi-vehicle collision", "a helicopter crash",
         "a steamer wrecked on the rocks", "a locomotive that jumped the track"],
  "fr": ["un deraillement de train", "une collision ferroviaire", "un ecrasement d'avion", "un appareil qui s'est abime",
         "le naufrage d'un navire", "l'echouement d'un bateau", "le chavirement d'un traversier", "un carambolage sur l'autoroute",
         "une collision d'autobus", "un accident a un passage a niveau", "une collision de trains de marchandises",
         "une collision sur l'autoroute", "une sortie de piste", "une goelette perdue en mer", "un petrolier echoue",
         "un accident de la route", "une collision de plusieurs vehicules", "un ecrasement d'helicoptere",
         "un vapeur naufrage sur les rochers", "une locomotive sortie des rails"]},
 "epidemic": {
  "en": ["an epidemic", "an outbreak", "influenza", "cholera", "typhoid fever", "smallpox", "diphtheria",
         "many cases of illness", "a quarantine", "contagion", "an outbreak of measles", "polio", "tuberculosis",
         "a hospital overwhelmed with the sick", "the spread of the disease", "public health officials confirming cases",
         "an isolation ward", "a vaccination campaign", "a pandemic", "whooping cough", "typhus", "scarlet fever"],
  "fr": ["une epidemie", "une eclosion", "la grippe", "le cholera", "la typhoide", "la variole", "la diphterie",
         "de nombreux cas de maladie", "une quarantaine", "la contagion", "une eclosion de rougeole", "la polio",
         "la tuberculose", "un hopital deborde de malades", "la propagation de la maladie",
         "des responsables de la sante publique qui confirment des cas", "une salle d'isolement",
         "une campagne de vaccination", "une pandemie", "la coqueluche", "le typhus", "la scarlatine"]},
}

PLACES = ["Winnipeg", "Saskatoon", "Trois-Rivieres", "Halifax", "Sudbury", "Rimouski", "Edmonton", "Moncton",
          "Thunder Bay", "Chicoutimi", "Regina", "Kamloops", "Sherbrooke", "Gaspe", "Yellowknife", "Charlottetown",
          "Saint John", "Gatineau", "Lethbridge", "Timmins", "Brandon", "Rouyn-Noranda", "Victoria", "Fredericton",
          "St. John's", "Iqaluit", "Drummondville", "Red Deer", "Sept-Iles", "Kenora"]
EN_FRAMES = ["Report from {p}: {t}. {c}", "{T} was reported near {p} {w}. {c}", "Residents of {p} dealt with {t} {w}. {c}",
             "Officials described {t} in the {p} district. {c}", "According to local accounts, there was {t} {w}. {c}",
             "{T} at {p}. {c}", "The newspaper at {p} noted {t} {w}. {c}"]
FR_FRAMES = ["Rapport de {p} : {t}. {c}", "On a signale {t} pres de {p} {w}. {c}", "A {p}, la population a vecu {t} {w}. {c}",
             "Les autorites ont decrit {t} dans le secteur de {p}. {c}", "Selon les recits locaux, il y a eu {t} {w} a {p}. {c}",
             "{T} a {p}. {c}", "Le journal de {p} rapporte {t} {w}. {c}"]
W_EN = ["in 1911", "in 1927", "in 1936", "in 1948", "in 1954", "in 1963", "in 1972", "in 1988", "in 1996", "in 2003", "in 2011",
        "last week", "on Tuesday night", "yesterday afternoon", "early in the morning", "late in the evening", "over the weekend"]
W_FR = ["en 1911", "en 1927", "en 1936", "en 1948", "en 1954", "en 1963", "en 1972", "en 1988", "en 1996", "en 2003", "en 2011",
        "la semaine derniere", "mardi soir", "hier apres-midi", "tot le matin", "tard en soiree", "pendant la fin de semaine"]
C_EN = ["Several families were affected.", "Damage was estimated in the thousands of dollars.", "No deaths were recorded.",
        "Two people were killed.", "Relief was sent from the neighbouring county.", "The municipal council met in emergency session.",
        "Work crews were dispatched.", "The situation was under control by the next morning.", "Many were left homeless.",
        "Authorities asked residents to stay calm.", "Several people were injured.", "Nothing more was reported."]
C_FR = ["Plusieurs familles ont ete touchees.", "Les dommages ont ete estimes a des milliers de dollars.", "Aucun deces n'a ete signale.",
        "Deux personnes ont perdu la vie.", "Des secours ont ete envoyes du comte voisin.", "Le conseil municipal s'est reuni d'urgence.",
        "Des equipes de travail ont ete dépêchées.", "La situation etait maitrisee le lendemain matin.", "Beaucoup se sont retrouves sans abri.",
        "Les autorites ont demande a la population de rester calme.", "Plusieurs personnes ont ete blessees.", "Rien d'autre n'a ete signale."]

EN_SW = set("the of and was were in at to a an on by with for from that this had has have been is are near after during".split())
FR_SW = set("le la les des du de et est etait etaient dans au aux un une sur par avec pour que qui a ont ete sont pres apres pendant".split())


def strip_acc(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def norm(s):
    s = strip_acc(s.lower())
    s = re.sub(r"\d+", "0", s)
    s = re.sub(r"[^a-z0 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def lang_of(s):
    toks = norm(s).split()
    fr = sum(t in FR_SW for t in toks) + 2 * len(re.findall(r"[éèêàçùôâîû]", s.lower()))
    en = sum(t in EN_SW for t in toks)
    return 1 if fr > en else 0   # 0 = en, 1 = fr


def load_featurizer(d):
    sys.path.insert(0, d)
    import featurize as F
    fn = None
    for n in ("featurize", "featurise", "fingerprint", "embed", "transform", "vectorize", "encode"):
        if callable(getattr(F, n, None)):
            fn = getattr(F, n)
            print(f"[featurize] folosesc featurize.{n}")
            break
    if fn is None:
        raise SystemExit("Nu gasesc functia de amprenta. Functii in featurize.py: "
                         + str([x for x in dir(F) if not x.startswith('_')]) + " -> pune numele in load_featurizer()")

    def one(t):
        try:
            v = np.asarray(fn(t), dtype=np.float64).reshape(-1)
            if v.size == 4096:
                return v
        except Exception:
            pass
        return np.asarray(fn([t]), dtype=np.float64).reshape(-1)

    def many(texts):
        X = np.vstack([one(t) for t in texts])
        assert X.shape[1] == 4096, X.shape
        return X
    return many


def cluster(texts, labels, thr):
    """Union-find: duplicate exacte (normalizate) + aproape-duplicate (cosine TF-IDF >= thr), doar in aceeasi eticheta."""
    n = len(texts)
    nt = [norm(t) for t in texts]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    first = {}
    for i, s in enumerate(nt):
        k = (s, labels[i])
        if k in first:
            union(first[k], i)
        else:
            first[k] = i
    if thr < 1.0:
        X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(nt)
        lab = np.asarray(labels)
        for s in range(0, n, 1000):
            A = (X[s:s + 1000] @ X.T).toarray()
            for r, c in np.argwhere(A >= thr):
                i = s + r
                if c > i and lab[i] == lab[c]:
                    union(i, c)
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([ids[r] for r in roots])


_DROP = set("""january february march april may june july august september october november december
janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre
on in near the a an du au de la le les l d en pres aux
nl ab bc mb nb ns on qc sk pe nt yt nu ont alb sask man que nfld tnl tnl.
northern southern eastern western central northwest southwest northeast southeast north south east west
nord sud est ouest centre nordouest sudouest nord-est sud-est nord-ouest sud-ouest
du-nord du-sud de-l de-lest de-louest
province region provincial""".split())


def incident_key(t):
    m = re.search(r"\b(1[6-9]\d\d|20[0-2]\d)\b", t)
    if not m:
        return ("noyear", norm(t)[:40])
    year = m.group(1)
    end = re.search(r"\.\s+[A-ZÀ-Ý]", t[m.start():])
    window = t[: m.start() + (end.start() if end else 120)]
    toks = re.findall(r"[A-ZÀ-Ý][\w'’\-]+", window)
    toks = [strip_acc(x.lower()) for x in toks]
    toks = [re.sub(r"^(l|d)['’]", "", x) for x in toks]
    toks = [x for x in toks if x not in _DROP and len(x) > 1]
    return (year, frozenset(toks) if toks else frozenset(["?"]))


def cluster_key(texts):
    """Un incident = (an, nume de loc). Duplicatele aceluiasi incident difera prin formulare, format de data, cifre usor schimbate."""
    keys = [incident_key(t) for t in texts]
    ids, out = {}, []
    for k in keys:
        out.append(ids.setdefault(k, len(ids)))
    return np.array(out)


def make_synth(n, seed):
    rng = random.Random(seed)
    texts, ys, ls = [], [], []
    for h, name in enumerate(HAZ):
        for li, lg in enumerate(("en", "fr")):
            terms = LEX[name][lg]
            frames, W, C = (EN_FRAMES, W_EN, C_EN) if lg == "en" else (FR_FRAMES, W_FR, C_FR)
            for _ in range(n):
                t = rng.choice(terms)
                if rng.random() < 0.35:
                    t2 = rng.choice(terms)
                    if t2 != t:
                        t = t + (" and " if lg == "en" else " et ") + t2
                txt = rng.choice(frames).format(p=rng.choice(PLACES), t=t, T=t[0].upper() + t[1:], w=rng.choice(W), c=rng.choice(C))
                if lg == "fr" and rng.random() < 0.7:      # in real texts: with accents too
                    txt = add_accents_light(txt)
                if rng.random() < 0.15:
                    txt = txt.lower()
                texts.append(txt); ys.append(h); ls.append(li)
    return texts, np.array(ys), np.array(ls)


def add_accents_light(s):
    # restaureaza cateva accente frecvente ca sa nu invete "fara accente = sintetic"
    for a, b in [("a ", "à "), (" ete ", " été "), ("riviere", "rivière"), ("tempete", "tempête"), ("foret", "forêt"),
                 ("epidemie", "épidémie"), ("eclosion", "éclosion"), ("secheresse", "sécheresse"), ("evacuation", "évacuation"),
                 ("deraillement", "déraillement"), ("deversement", "déversement"), ("recolte", "récolte"), ("region", "région")]:
        s = s.replace(a, b) if np.random.rand() < 0.7 else s
    return s


def fit(X, y, w, lang, C, k):
    U = None
    if k > 0:
        D = []
        for h in range(len(HAZ)):
            a, b = X[(y == h) & (lang == 1)], X[(y == h) & (lang == 0)]
            if len(a) > 3 and len(b) > 3:
                D.append(a.mean(0) - b.mean(0))
        if D:
            _, _, Vt = np.linalg.svd(np.array(D), full_matrices=False)
            U = Vt[:min(k, len(D))].T                      # 4096 x k, directiile "limba"
    Xp = X - (X @ U) @ U.T if U is not None else X
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(Xp, y, sample_weight=w)
    assert list(clf.classes_) == list(range(len(HAZ))), clf.classes_
    W, b = clf.coef_.copy(), clf.intercept_.copy()
    if U is not None:
        W = W - (W @ U) @ U.T                              # W' @ x == W @ proiectie(x)
    return W, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--thr", type=float, default=0.8, help="prag cosine pentru aproape-duplicate")
    ap.add_argument("--per-cluster", type=int, default=2)
    ap.add_argument("--mode", default="key", choices=["key", "tfidf"], help="key = (an, loc); tfidf = similaritate text")
    ap.add_argument("--synth-n", type=int, default=250, help="exemple sintetice per (hazard, limba)")
    ap.add_argument("--synth-w", type=float, default=1.0)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--proj-k", type=int, default=2, help="cate directii 'limba' se elimina (0 = nu)")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--out", default="my_model.npz")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    np.random.seed(a.seed)

    rows = list(csv.DictReader(open(os.path.join(a.dir, "corpus.csv"), encoding="utf-8")))
    texts = [r["text"] for r in rows]
    y_all = np.array([HAZ.index(r["label"]) if r["label"] in HAZ else int(r["label"]) for r in rows])
    l_all = np.array([lang_of(t) for t in texts])
    print(f"corpus: {len(rows)} randuri | hazarduri (randuri): {Counter(y_all.tolist())} | limba (randuri): {Counter(l_all.tolist())}")

    if a.scan:
        ck = cluster_key(texts)
        sizes = Counter(ck.tolist())
        print(f"  cheie (an, loc): {ck.max() + 1} incidente distincte; marime cluster (min/mediu/max): "
              f"{min(sizes.values())}/{len(texts) / len(sizes):.1f}/{max(sizes.values())}")
        mixed = sum(1 for c in sizes if len(set(y_all[ck == c].tolist())) > 1)
        print(f"  clustere cu etichete amestecate: {mixed}")
        for k, c in sizes.most_common(3):
            idx = np.where(ck == k)[0][:3]
            print(f"  exemplu cluster mare ({c} randuri): {[texts[i][:70] for i in idx]}")
        return

    if a.mode == "key":
        cl = cluster_key(texts)
        # eticheta unui incident = eticheta majoritara a inregistrarilor lui
        for c in np.unique(cl):
            m = cl == c
            y_all[m] = Counter(y_all[m].tolist()).most_common(1)[0][0]
    else:
        cl = cluster(texts, y_all.tolist(), a.thr)
    print(f"incidente distincte (mode={a.mode}): {cl.max() + 1}")
    keep, seen = [], Counter()
    for i, c in enumerate(cl):
        if seen[c] < a.per_cluster:
            keep.append(i); seen[c] += 1
    keep = np.array(keep)
    texts_r = [texts[i] for i in keep]
    yr, lr, gr = y_all[keep], l_all[keep], cl[keep]
    print("Incidente distincte pe (hazard x limba) [en, fr]:")
    for h, name in enumerate(HAZ):
        print(f"  {name:11s} en={int(((yr == h) & (lr == 0)).sum()):5d}  fr={int(((yr == h) & (lr == 1)).sum()):5d}")

    feat = load_featurizer(a.dir)
    Xr = feat(texts_r)
    st, ys, ls = make_synth(a.synth_n, a.seed)
    Xs = feat(st)

    cell = Counter(zip(yr.tolist(), lr.tolist()))
    target = float(np.median(list(cell.values())))
    wr = np.array([np.clip(target / cell[(h, l)], 0.2, 5.0) for h, l in zip(yr.tolist(), lr.tolist())])
    ws = np.full(len(ys), a.synth_w)

    if not a.no_cv:
        oof = np.zeros(len(yr), dtype=int)
        for tr, te in GroupKFold(n_splits=5).split(Xr, yr, gr):
            X = np.vstack([Xr[tr], Xs]); y = np.concatenate([yr[tr], ys])
            w = np.concatenate([wr[tr], ws]); l = np.concatenate([lr[tr], ls])
            W, b = fit(X, y, w, l, a.c, a.proj_k)
            oof[te] = np.argmax(Xr[te] @ W.T + b, axis=1)
        print("\nCV (grupat pe incident) - atentie: si validarea are confuzia limba/hazard, deci e optimista")
        print(classification_report(yr, oof, target_names=HAZ, digits=3, zero_division=0))
        print("macro-F1:", round(f1_score(yr, oof, average="macro"), 4))
        for h, name in enumerate(HAZ):
            minority = 1 - int(np.bincount(lr[yr == h], minlength=2).argmax())
            m = (yr == h) & (lr == minority)
            if m.sum() > 0:
                print(f"  {name:11s} recall pe limba minoritara ({'fr' if minority else 'en'}, n={int(m.sum())}): {(oof[m] == h).mean():.3f}")

    X = np.vstack([Xr, Xs]); y = np.concatenate([yr, ys]); w = np.concatenate([wr, ws]); l = np.concatenate([lr, ls])
    W, b = fit(X, y, w, l, a.c, a.proj_k)
    np.savez(os.path.join(a.dir, a.out), W=W, b=b)
    print(f"\nsalvat {a.out}: W {W.shape}, b {b.shape}")

    sp = os.path.join(a.dir, "sealed_reports.npz")
    if os.path.exists(sp):                                  # doar sanity check: distributia predictiilor modelului tau
        z = np.load(sp)
        n, dim = int(z["shape"][0]), int(z["shape"][1])
        S = np.zeros((n, dim), dtype=np.float32)
        S[np.repeat(np.arange(n), np.diff(z["indptr"])), z["indices"]] = z["data"]
        sc = S @ W.T + b
        pred = np.argmax(sc, axis=1)
        print(f"seif: {n} rapoarte | distributia predictiilor (sanity check):", {HAZ[i]: int((pred == i).sum()) for i in range(9)})
        srt = np.sort(sc, axis=1)
        print("seif: margine medie intre prima si a doua clasa:", round(float((srt[:, -1] - srt[:, -2]).mean()), 3))
    print("Acum ruleaza open_vault.py cu fisierul", a.out, "(vezi baseline_solution.py pentru formatul/numele asteptat).")


if __name__ == "__main__":
    main()
