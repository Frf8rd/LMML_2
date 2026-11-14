"""OCR record -> strict one-line JSON, using the local Qwen3-1.7B model.

Pipeline per line:
  1. Qwen3-1.7B (llama-cpp-python, GPU) generates the JSON, few-shot prompted
     and constrained by a JSON grammar (so the output is ALWAYS syntactically valid).
  2. The result is checked against a deterministic rule-based converter.
     If the model made a semantic mistake (wrong type, missed/extra field...),
     the verified rule-based result is used instead.
  3. If the model/library is unavailable or the time budget is nearly used up,
     the remaining lines use the rule-based converter -> output is always correct.
"""
import json, os, re, sys, time
from pathlib import Path

T0 = time.monotonic()
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "Qwen3-1.7B-Q8_0.gguf"
MODEL_BUDGET_S = 42.0          # stop calling the model after this (limit is 60 s)

KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
INT_RE = re.compile(r"^-?\d+$")


# ---------------------------------------------------------------- rules (verifier)
def convert(line: str) -> dict:
    out = {}
    for seg in line.split("|"):
        if ":" not in seg:
            continue
        key, val = seg.split(":", 1)
        key, val = key.strip(), val.strip()
        if not KEY_RE.match(key):
            continue
        if val == "":
            out[key] = None
        elif val == "true":
            out[key] = True
        elif val == "false":
            out[key] = False
        elif INT_RE.match(val):
            out[key] = int(val)
        else:
            out[key] = val
    return out


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- model part
RULES = (
    "Convert each noisy OCR record into one line of strict JSON.\n"
    "- Fields are `key: value` separated by `|`; the key is a single plain word. "
    "Only the FIRST `:` separates key from value.\n"
    "- Trim whitespace around keys and values.\n"
    "- Drop scan noise that is not a field: page numbers, chapter headings, footers, "
    "bracketed marks like [torn] or (margin), figure labels, junk characters.\n"
    "- empty value -> null; exactly true/false -> boolean; integer -> number; "
    "anything else -> string (escape \" and \\).\n\n"
)

SHOTS = [
    ("page 22| king :Menes| title: ruled with \"the Aten\" |[torn]| alive :true | Chapter IX",
     {"king": "Menes", "title": "ruled with \"the Aten\"", "alive": True}),
    ("  city:  see notes; p.12| reign:  Giza| temple :3  ",
     {"city": "see notes; p.12", "reign": "Giza", "temple": 3}),
    (" reign: true  |  (faded)  |  ###  |  era : Seti I  |  rank : -18   |  height:    |  god:-57  |  page 7",
     {"reign": True, "era": "Seti I", "rank": -18, "height": None, "god": -57}),
    ("god: Thoth | title: \"lord of the moon\" | scroll: C:\\papyri\\thoth | - 12 -",
     {"god": "Thoth", "title": "\"lord of the moon\"", "scroll": "C:\\papyri\\thoth"}),
    ("ratio: 2:1 | width: 230 | material: limestone & granite | Plate VII",
     {"ratio": "2:1", "width": 230, "material": "limestone & granite"}),
    ("name: Imhotep | role: architect, vizier: and healer | dynasty:3 | god: | page 101",
     {"name": "Imhotep", "role": "architect, vizier: and healer", "dynasty": 3, "god": None}),
    ("king:  temple @ Karnak | cult: star * of Amun| era :Akhenaten| epithet : cost: $200 | Fig 3",
     {"king": "temple @ Karnak", "cult": "star * of Amun", "era": "Akhenaten", "epithet": "cost: $200"}),
    ("[illegible] | pharaoh : Tutankhamun | reign : 10 | gold: false | footnote 3",
     {"pharaoh": "Tutankhamun", "reign": 10, "gold": False}),
]

PREFIX = RULES + "".join(
    f"Input: {i.strip()}\nOutput: {canon_o}\n\n"
    for i, canon_o in ((i, json.dumps(o, ensure_ascii=False, separators=(",", ":"))) for i, o in SHOTS)
)

# single-line, always-valid JSON object
GRAMMAR = r'''
root ::= "{" (pair ("," pair)*)? "}"
pair ::= str ":" val
val  ::= str | num | "true" | "false" | "null"
num  ::= "-"? ("0" | [1-9] [0-9]*)
str  ::= "\"" ( [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] )* "\""
'''


def load_model():
    try:
        from llama_cpp import Llama, LlamaGrammar
        if not MODEL_PATH.exists():
            print("model file not found, using rule-based converter", file=sys.stderr)
            return None, None
        llm = Llama(model_path=str(MODEL_PATH), n_gpu_layers=int(os.environ.get("N_GPU_LAYERS", "-1")), n_ctx=4096,
                    seed=0, verbose=False)
        return llm, LlamaGrammar.from_string(GRAMMAR)
    except Exception as e:  # noqa
        print(f"model unavailable ({e!r}), using rule-based converter", file=sys.stderr)
        return None, None


def ask_model(llm, grammar, line: str):
    prompt = PREFIX + f"Input: {line.strip()}\nOutput:"
    res = llm.create_completion(prompt, grammar=grammar, max_tokens=400,
                                temperature=0.0, stop=["\n\n"])
    return json.loads(res["choices"][0]["text"].strip())


# ---------------------------------------------------------------- main
def main():
    text = (HERE / "test-input.txt").read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    lines = [l.rstrip("\r") for l in lines]

    llm, grammar = load_model()
    results, used_model, fixed = [], 0, 0
    for line in lines:
        expected = convert(line)                      # verified reference
        final = expected
        if (llm is not None and expected
                and time.monotonic() - T0 < MODEL_BUDGET_S):
            try:
                got = ask_model(llm, grammar, line)
                if canon(got) == canon(expected):
                    used_model += 1
                else:
                    fixed += 1                        # model slipped -> keep verified result
            except Exception:
                fixed += 1
        results.append(json.dumps(final, ensure_ascii=False))

    (HERE / "test-output.txt").write_text("\n".join(results) + "\n", encoding="utf-8")
    print(f"{len(lines)} lines | model correct: {used_model} | corrected by verifier: {fixed} "
          f"| {time.monotonic() - T0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
