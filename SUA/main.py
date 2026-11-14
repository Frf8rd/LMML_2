import json, re, sys

# ---------- candidați ----------
TIKTOKEN = ["gpt2", "r50k_base", "p50k_base", "p50k_edit", "cl100k_base",
            "o200k_base", "o200k_harmony"]

HF = ["gpt2", "distilgpt2", "bert-base-uncased", "bert-base-cased",
      "bert-base-multilingual-cased", "distilbert-base-uncased",
      "roberta-base", "xlm-roberta-base", "albert-base-v2", "xlnet-base-cased",
      "t5-small", "google/flan-t5-small", "google/mt5-small",
      "facebook/bart-base", "facebook/opt-125m", "microsoft/deberta-v3-base",
      "EleutherAI/gpt-neox-20b", "EleutherAI/gpt-j-6B",
      "bigscience/bloom-560m", "microsoft/phi-2",
      "mistralai/Mistral-7B-v0.1", "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
      "Qwen/Qwen2-0.5B", "google/gemma-2b", "openai-community/gpt2"]

SP_FILES = []  


def load_all():
    """Generator: (tokenizer_id, encode_fn_list, decode_fn_list)"""
    try:
        import tiktoken
        for name in TIKTOKEN:
            try:
                enc = tiktoken.get_encoding(name)
            except Exception:
                continue
            encs = [lambda t, e=enc: e.encode(t, allowed_special="all"),
                    lambda t, e=enc: e.encode(t, disallowed_special=())]
            decs = [lambda ids, e=enc: e.decode(ids)]
            yield name, encs, decs
    except ImportError:
        pass

    try:
        from transformers import AutoTokenizer
        for name in HF:
            try:
                tok = AutoTokenizer.from_pretrained(name)
            except Exception:
                continue
            encs = [lambda t, k=tok: k.encode(t, add_special_tokens=True),
                    lambda t, k=tok: k.encode(t, add_special_tokens=False)]
            decs = [lambda ids, k=tok: k.decode(ids, skip_special_tokens=False),
                    lambda ids, k=tok: k.decode(ids, skip_special_tokens=True),
                    lambda ids, k=tok: k.decode(ids, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False),
                    lambda ids, k=tok: k.decode(ids, skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)]
            yield name, encs, decs
    except ImportError:
        pass

    try:
        import sentencepiece as spm
        for path in SP_FILES:
            try:
                sp = spm.SentencePieceProcessor(model_file=path)
            except Exception:
                continue
            yield path, [lambda t, s=sp: s.encode(t)], [lambda ids, s=sp: s.decode(ids)]
    except ImportError:
        pass


def pick_decoding(decs, ids):
    outs = []
    for d in decs:
        try:
            outs.append(d(ids))
        except Exception:
            pass
    for o in outs:
        if re.search(r"SIGMOID_[A-Za-z0-9_]+", o):
            return o
    return outs[0] if outs else ""


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "test-input.json"
    outp = sys.argv[2] if len(sys.argv) > 2 else "test-output.json"
    data = json.load(open(inp, encoding="utf-8"))
    text = data["calibration"]["text"]
    cal_ids = list(data["calibration"]["token_ids"])
    ch_ids = list(data["challenge"]["token_ids"])

    best = None  # (scor, id, decs)
    for name, encs, decs in load_all():
        for enc in encs:
            try:
                got = list(enc(text))
            except Exception:
                continue
            if got == cal_ids:
                best = (1.0, name, decs)
                break
            # scor parțial, doar ca rezervă
            n = sum(a == b for a, b in zip(got, cal_ids)) / max(len(cal_ids), 1)
            if best is None or n > best[0]:
                best = (n, name, decs)
        if best and best[0] == 1.0:
            break

    if best is None:
        raise SystemExit("Niciun tokenizer disponibil")

    _, tok_id, decs = best
    msg = pick_decoding(decs, ch_ids)
    json.dump({"tokenizer_id": tok_id, "decoded_message": msg},
              open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()