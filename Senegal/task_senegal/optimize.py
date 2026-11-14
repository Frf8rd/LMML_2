"""Pentru fiecare intrebare, alege cea mai ieftina combinatie (tier, style,
fewshot, context) care acopera toate faptele cerute; scrie routing_config.json."""
import itertools, json
import model_utils as mu

fact_bank = mu.load_fact_bank()
config = {}
for qid, q in fact_bank.items():
    best = None
    for tier, style, fewshot, context in itertools.product(
            mu.TIERS, mu.STYLES, (False, True), (False, True)):
        call = mu.build_call(q, tier, style, fewshot, context)
        if not mu.question_passes(q["slots"], call["answer"]):
            continue
        # la cost egal preferam alegerile mai simple (fara context/fewshot)
        key = (call["tokens"], context, fewshot, tier == "large")
        if best is None or key < best[0]:
            best = (key, dict(tier=tier, style=style, fewshot=fewshot, context=context))
    config[qid] = best[1]
    print(qid, best[1], best[0][0])

with open("routing_config.json", "w", encoding="utf-8") as fh:
    json.dump(config, fh, indent=2)
    fh.write("\n")
