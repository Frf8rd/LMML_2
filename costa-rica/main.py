import json, os, re, unicodedata

# ---------- helpers ----------
VOW = {"a": "aáàâäÁÀÂÄ", "e": "eéèêëÉÈÊË", "i": "iíìîïÍÌÎÏ", "o": "oóòôöÓÒÔÖ",
       "u": "uúùûüÚÙÛÜ", "n": "nñÑ"}


def fold(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn").lower()


def flex(token):
    out = []
    for ch in token:
        b = fold(ch)
        if b in VOW:
            out.append("[" + VOW[b] + "]")
        else:
            out.append(re.escape(ch))
    return "".join(out)


UP = "A-ZÁÉÍÓÚÜÑ"
LOW = "a-záéíóúüñ"
TOK = "[%s][%s'’-]+" % (UP, LOW)
NAME = "%s(?:\\s+(?:(?:de|del|la|los|las)\\s+)?%s){0,3}" % (TOK, TOK)

STOP = set(x.lower() for x in """pura vida voyages team the and please hello hi dear regards name
my you your our thanks thank sir madam best kind sincerely cheers monday tuesday wednesday thursday friday
saturday sunday january february march april may june july august september october november december
mr mrs ms miss dr sr sra srta don doña dona costa rica san jose cédula cedula booking itinerary refund account""".split())

MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december|"
          "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
          "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre")

# lexicon (capitalised standalone occurrences are redacted too)
FIRST = """Carlos Isabella Luis Gabriel Lucía Lucia Valeria Mauricio Fernanda Rodrigo Javier Sofía Sofia Esteban
Ignacio Álvaro Alvaro Emilio Diego Adriana Rocío Rocio Natalia Tatiana Gabriela Pilar María Maria Juan
Pedro Andrés Andres Daniel David Miguel Jorge Ricardo Roberto Marco Marcos Kevin Kenneth Mariana Camila Daniela
Paola Andrea Laura Ana Karla Carolina Melissa Priscilla Alejandra Alejandro Fabián Fabian Randall Diana Elena
Marta Silvia Mónica Monica Jimena Paula Sara Sarah Michael John James Robert William Mary Jennifer Emma Olivia
Oscar Óscar Sebastián Sebastian Felipe Santiago Mateo Adrián Adrian Hugo Víctor Victor Francisco Eduardo
Gerardo Gustavo Heiner Allan Steven Jonathan Cristian Christian Mario Rafael Ramón Ramon Tomás Tomas Verónica
Veronica Gloria Rebeca Beatriz Claudia Patricia Susana Teresa Vanessa Yorleny Yendry Marisol Rosa""".split()
LAST = """Solano Hernández Hernandez Araya Quesada Hidalgo Jiménez Jimenez Obando Guzmán Guzman Ureña Urena Vargas
Zúñiga Zuniga Cordero Segura Fonseca Castro Núñez Nunez Chaves Brenes Mena Paniagua Rodríguez Rodriguez Pérez
Perez González Gonzalez Ramírez Ramirez Mora Rojas Salas Soto Vega Alvarado Campos Cruz Jiménez Sánchez Sanchez
López Lopez Martínez Martinez Morales Ortiz Calderón Calderon Chacón Chacon Madrigal Valverde Villalobos
Barrantes Ulate Arias Aguilar Acuña Acuna Badilla Bonilla Camacho Carvajal Cascante Céspedes Cespedes Corrales
Delgado Esquivel Fallas Gamboa Garita Herrera Leiva Lizano Matamoros Monge Montero Murillo Naranjo Oviedo
Picado Porras Quirós Quiros Ramos Rivera Rodriguez Sandí Sandi Smith Johnson Brown Miller Davis Wilson""".split()
LEX = set(FIRST) | set(LAST)


def collect_names(text):
    names = set()
    pats = [
        r"(?i:my name is|i am|i'm|this is|name:|nombre:|me llamo|mi nombre es|soy)\s+(%s)" % NAME,
        r"(?i:regards|best regards|kind regards|sincerely|thanks|thank you|cheers|saludos|atentamente|"
        r"best|warmly|cordially),?[ \t]*\n+[ \t]*(%s)" % NAME,
        r"(?i:my|our|mi)\s+(?i:son|daughter|wife|husband|partner|brother|sister|mother|father|friend|mom|dad|"
        r"hijo|hija|esposa|esposo|hermano|hermana|madre|padre|amigo|amiga|cousin|nephew|niece|uncle|aunt|"
        r"girlfriend|boyfriend|colleague|spouse)\s+(%s)" % NAME,
        r"\b(?:Hi|Hello|Dear|Hola|Estimado|Estimada)\s+(?!Pura\b|Team\b|Sir\b|Madam\b)(%s)" % NAME,
        r"\b(?:Mr|Mrs|Ms|Miss|Dr|Sr|Sra|Srta|Don|Doña|Dona)\.?\s+(%s)" % NAME,
        r"(?i:traveling with|travelling with|travel with|accompanied by|together with|with my \w+,)\s+(%s)" % NAME,
    ]
    for p in pats:
        for m in re.finditer(p, text):
            names.add(m.group(1).strip())
    return names


def clean_names(names):
    out = set()
    for n in names:
        toks = re.findall(TOK, n)
        toks = [t for t in toks if fold(t) not in STOP]
        if not toks:
            continue
        out.add(" ".join(toks))
        for t in toks:
            if len(t) >= 3:
                out.add(t)
    return out


def sub_literal(text, s, repl):
    parts = [flex(p) for p in re.split(r"\s+", s.strip()) if p]
    pat = r"(?<![\w])" + r"\s+".join(parts) + r"(?![\w])"
    return re.sub(pat, repl, text, flags=re.I)


# ---------- main redaction ----------
PV = re.compile(r"\bPV[-\s]?[A-Z0-9]{5}\b", re.I)
IBAN = re.compile(r"(?<![A-Za-z0-9])CR\s?\d{2}(?:[\s-]?\d){18}(?!\d)", re.I)
IBAN_LOOSE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]){11,30}(?![A-Za-z0-9])")
EMAIL = re.compile(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_INTL = re.compile(r"(?<![\w])(?:\+|00)\s?\d{1,3}[\s.-]?\(?\d{2,4}\)?(?:[\s.-]?\d{2,4}){1,3}(?!\d)")
CEDULA = re.compile(r"(?<![\d-])\d[-\s]\d{4}[-\s]\d{4}(?![\d-])|(?<![\d-])\d{9}(?![\d-])|(?<![\d-])\d{2}[-\s]\d{3}[-\s]\d{6}(?![\d-])")
DOB = re.compile(
    r"(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})(?!\d)"
    r"|\b(?:%s)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:de\s+)?(?:%s)\.?,?\s+(?:de\s+)?\d{4}\b" % (MONTHS, MONTHS), re.I)
PHONE = re.compile(r"(?<![\w-])\d{4}[\s.-]?\d{4}(?![\w-])")

STREET = r"(?:Avenida|Calle|Av\.|Ave\.|Paseo|Carretera|Ruta|Boulevard|Bulevar|Barrio|Urbanización|Residencial|Callejón)"
CITYW = "[%s][%s]+" % (UP, LOW)
ADDR_STRUCT = re.compile(
    STREET + r"\s+(?:\d+|[%s][%s]+)(?:\s*(?:#|No\.?)\s*\d+)?,[^,\n]+(?:,\s*" % (UP, LOW) + CITYW +
    r"(?:\s+(?:de\s+|del\s+)?" + CITYW + r")*)?")
ADDR_CUE = re.compile(
    r"(?i:(?:pickup at|pick-up at|pick up at|paperwork to|written reply to|mail to|deliver(?:ed)? to|"
    r"ship(?:ped)? to|send (?:it |them )?to|my address is|i live at|located at|address:)\s+)"
    r"(?!\[)(.+?)(?=\.(?:\s|$)|\s+to our\b|\s+and keep\b|\n|$)")


def redact(text):
    names = clean_names(collect_names(text))

    # protect booking references
    keep = []
    def prot(m):
        keep.append(m.group(0))
        return "\x00%d\x00" % (len(keep) - 1)
    text = PV.sub(prot, text)

    locals_ = set()
    for m in EMAIL.finditer(text):
        loc = m.group(0).split("@")[0]
        if len(loc) >= 3:
            locals_.add(loc)
    text = EMAIL.sub("[EMAIL]", text)

    text = IBAN.sub("[ACCOUNT]", text)
    text = IBAN_LOOSE.sub(lambda m: "[ACCOUNT]" if re.search(r"\d{8}", re.sub(r"[\s-]", "", m.group(0))) else m.group(0), text)
    text = PHONE_INTL.sub("[PHONE]", text)
    text = CEDULA.sub("[ID]", text)
    text = DOB.sub("[DOB]", text)
    text = PHONE.sub("[PHONE]", text)

    text = ADDR_STRUCT.sub("[ADDRESS]", text)
    text = ADDR_CUE.sub("[ADDRESS]", text)

    for loc in sorted(locals_, key=len, reverse=True):
        text = sub_literal(text, loc, "[EMAIL]")

    # names: cue-derived (propagated everywhere in the doc), longest first
    for n in sorted(names, key=len, reverse=True):
        text = sub_literal(text, n, "[NAME]")
    # lexicon names, capitalised standalone
    def lex(m):
        return "[NAME]" if m.group(0) in LEX or any(fold(m.group(0)) == fold(x) for x in LEX) else m.group(0)
    text = re.sub(r"(?<![\w\[])[%s][%s]+(?![\w\]])" % (UP, LOW), lex, text)
    text = re.sub(r"(?:\[NAME\][ \t]+)+\[NAME\]", "[NAME]", text) if False else text

    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], text)


def main():
    inp = "test-input.json" if os.path.exists("test-input.json") else "train-input.json"
    out = "test-output.json" if inp.startswith("test") else "train-output.json"
    with open(inp, encoding="utf-8") as f:
        data = json.load(f)
    res = {}
    for d in data["documents"]:
        try:
            r = redact(d["text"])
        except Exception:
            r = "[REDACTED]"
        res[d["id"]] = r if r.strip() else "[REDACTED]"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"redacted_documents": res}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
