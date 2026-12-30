"""Writes the plain-language report, and checks Gemini's version against the model's output."""
import json
import re

from . import llm

ADVICE = {
    "ap_hi": "Confirm the blood pressure with repeat readings and review its management.",
    "ap_lo": "Confirm the blood pressure with repeat readings and review its management.",
    "cholesterol": "Review the cholesterol result, and discuss diet and follow-up testing.",
    "weight": "Discuss a realistic, gradual weight plan.",
    "bmi": "Discuss a realistic, gradual weight plan.",
    "active": "Encourage regular physical activity suited to the patient.",
}
KEEP = {
    "ap_hi": "Keep blood pressure in its current range with routine checks.",
    "cholesterol": "Maintain the current cholesterol level through usual diet and checks.",
    "active": "Continue regular physical activity.",
}
CLOSING = ("This is a decision-support estimate from a prototype, not a diagnosis. "
           "Clinical judgement always takes priority.")

PROMPT = """You write a short report for a doctor about one model result. Use ONLY the data given.
The number is the estimated likelihood that cardiovascular disease is present now. It is NOT a future
or "10-year" risk. Never call it that.
Return only JSON:
{"summary": "2-3 plain sentences, quoting the percentage exactly as given",
 "drivers": [{"feature": "<feature key>", "direction": "raises" or "lowers", "text": "one plain sentence"}],
 "recommendations": [{"text": "one general, non-prescriptive sentence"}]}
Rules: copy feature and direction exactly from the data; use only listed factors; 3 to 5 drivers and
2 to 4 recommendations; no medicine names, doses or treatment plans; no other percentages; no SHAP jargon.
If lifestyle_facts says the patient smokes or drinks, you may give standard health advice about it, but
do not say it changed this score. Mention any warnings in the summary."""

BANNED = [(r"10[- ]year|ten[- ]year", "described the score as a 10-year risk"),
          (r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml)\b(?!/dl)", "contained a dose"),
          (r"\b\w+(?:statin|sartan|olol|dipine)\b|\b\w*(?:pril)\b(?<!april)|\b(?:aspirin|metformin)\b", "named a medicine")]


def pct(p: float) -> str:
    return f"{p * 100:.1f}%"


def template(result: dict, inputs: dict) -> dict:
    side = "above" if result["above_threshold"] else "below"
    summary = (f"The model puts the likelihood that cardiovascular disease is present at {pct(result['probability'])}. "
               f"This is {side} its screening threshold of {pct(result['threshold'])}.")
    if result["warnings"]:
        summary += (" Treat this score with extra caution because of: "
                    + ", ".join(w["label"].lower() for w in result["warnings"]) + ".")
    top = [f for f in result["factors"] if f["reliable"]][:5]
    drivers = [{"feature": f["feature"], "direction": f["direction"],
                "text": f"{f['label']} ({f['display']}) {f['direction']} the estimate."} for f in top]
    recs = []
    for f in top:
        t = ADVICE.get(f["feature"]) if f["direction"] == "raises" else None
        if t and t not in recs:
            recs.append(t)
    if inputs["smoke"]:
        recs.append("Offer support to stop smoking. This is standard health advice, not based on this score.")
    if inputs["gluc"] > 1:
        recs.append("Follow up the raised glucose result. The model gives glucose almost no weight.")
    if not recs:
        recs = [KEEP[f["feature"]] for f in top if f["feature"] in KEEP] or ["Continue routine check-ups."]
    return {"summary": summary, "drivers": drivers, "recommendations": [{"text": t} for t in recs], "closing": CLOSING}


def check(draft: dict, result: dict) -> list[str]:
    """Problems found when comparing an AI-written report with the model's own output."""
    problems = []
    try:
        summary, drivers, recs = draft["summary"], draft["drivers"], draft["recommendations"]
        texts = [summary] + [d["text"] for d in drivers] + [r["text"] for r in recs]
        if not (all(isinstance(t, str) and t.strip() for t in texts) and drivers and recs):
            return ["was incomplete"]
        real = {f["feature"]: f for f in result["factors"]}
        for d in drivers:
            f = real.get(d["feature"])
            if f is None:
                problems.append(f"invented a factor ({d['feature']})")
            elif not f["reliable"]:
                problems.append(f"used an unreliable factor as a reason ({f['label']})")
            elif f["direction"] != d["direction"]:
                problems.append(f"reversed the effect of {f['label'].lower()}")
    except (KeyError, TypeError, AttributeError):
        return ["was not in the expected format"]
    if pct(result["probability"]) not in summary:
        problems.append("did not state the correct percentage")
    everything = " ".join(texts)
    allowed = {pct(result["probability"]), pct(result["threshold"])}
    for n in re.findall(r"\d+(?:\.\d+)?\s?%", everything):
        if n.replace(" ", "") not in allowed:
            problems.append(f"contained an unsupported number ({n})")
    problems += [msg for pattern, msg in BANNED if re.search(pattern, everything, re.I)]
    return list(dict.fromkeys(problems))


def write(result: dict, inputs: dict) -> dict:
    base = {**template(result, inputs), "source": "built-in", "checks": []}
    if not llm.available():
        return base
    data = {"likelihood": pct(result["probability"]), "screening_threshold": pct(result["threshold"]),
            "above_threshold": result["above_threshold"], "warnings": [w["text"] for w in result["warnings"]],
            "factors": [{k: f[k] for k in ("feature", "label", "display", "direction")}
                        for f in result["factors"] if f["reliable"]][:6],
            "lifestyle_facts": {"smokes": bool(inputs["smoke"]), "drinks_alcohol": bool(inputs["alco"])}}
    try:
        draft = llm.ask_json([PROMPT, json.dumps(data)])
    except Exception as e:
        return {**base, "checks": [llm.explain(e)]}
    if problems := check(draft, result):
        return {**base, "checks": ["AI draft rejected: it " + "; it ".join(problems) + "."]}
    return {"summary": draft["summary"],
            "drivers": [{k: d[k] for k in ("feature", "direction", "text")} for d in draft["drivers"]],
            "recommendations": [{"text": r["text"]} for r in draft["recommendations"]],
            "closing": CLOSING, "source": "gemini", "checks": []}
