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

BANNED = [(r"10[- ]years?|ten[- ]years?|\bdecade\b|\b(?:next|coming) (?:\w+ )?years?\b|\bby 20\d\d\b|\bpredicts?\b|\bwill (?:happen|have|develop|suffer|occur)\b|\bfuture (?:risk|event|heart|cardio|disease)", "described the score as a future or 10-year risk"),
          (r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml)\b(?!/dl)", "contained a dose"),
          (r"\b\w*(?:statins?|sartans?|olol|dipine)\b|\b\w*(?:pril)\b(?<!april)|\b(?:aspirin|metformin|warfarin|digoxin|insulin|ezetimibe|"
           r"spironolactone|nitroglycerin|hydralazine|amiodarone|methyldopa)\b|\b\w+(?:grel|grelor|xaban|gatran|semide|tanide|thiazide|thalidone|"
           r"gliflozin|gliptin|glutide|glitazone|fibrate|fibrozil|azosin|parin)\b|\b(?:beta|calcium channel|alpha)[- ]blockers?\b|\bace inhibitors?\b|"
           r"\b(?:diuretics?|anticoagulants?|antiplatelets?|antihypertensives?|blood thinners?|nitrates?)\b|"
           r"\b(?:start|begin|add|give|take|prescribe|initiate|commence)\w*\b[^.]{0,40}\b(?:tablets?|pills?|medicines?|medications?|drugs?|capsules?)\b", "named a medicine or treatment")]

# Rules for the wording itself. The model's output can be copied correctly and still be contradicted in a sentence.
UP = r"\b(?:rais\w+|increas\w+|elevat(?:es?|ing)|push\w* (?:\w+ ){0,3}up(?:wards?)?|drives? up|adds? to|worsens?|higher|upwards?)\b"
DOWN = r"\b(?:lower(?:s|ed|ing)?|reduc\w+|decreas\w+|protect\w*|brings? (?:\w+ ){0,3}down|drops?|downwards?)\b"
CAUSE = (UP + "|" + DOWN + r"|\b(?:reasons?|causes?|caused|drivers?|driven|driving|contribut\w+|due to|because|explains?|behind|responsible|factors?|influenc\w+|"
                             r"accounts? for|push\w*|pull\w*|drives?|leads? to|led to|makes?|made|result of|thanks to|owing to)\b")
SCORE = r"\b(?:score|estimate|likelihood|result|percentage|prediction)\b"
NOT_A_REASON = (r"almost no|little (?:weight|effect)|barely|\btrue risk|\bactual risk|does not|did not|\bnot (?:be )?(?:fully |based|reflect|captur)|"
                r"accuracy|discrepanc|\bwarn|caution|underestimat|understat|independent|separate|regardless|whatever|too low")
WEAK = {"smoke": r"smok|tobacco|cigar", "alco": r"alcohol|drink", "gluc": r"glucose|sugar|diabet"}
NAMES = {"age_years": r"\bage\b|years old", "ap_hi": r"\bsystolic", "ap_lo": r"\bdiastolic", "pulse_pressure": r"pulse pressure",
         "cholesterol": r"cholesterol", "bmi": r"\bbmi\b|body mass", "weight": r"\bweight\b", "active": r"activity|exercis|inactiv", "height": r"\bheight\b"}
OUTSIDE = r"family|parent|mother|father|brother|sister|relatives?\b|inherit|genetic|heredit|\beating|\bfood|pollution|anxiety|\bjob\b|occupation|\bstress|ethnic|\bsleep|\bdiet|\bsalt\b|sodium|depress|kidney|heart rate|\bpulse rate|\becg\b"
NUMBER = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
WORDED = rf"\b{NUMBER}(?:[- ]{NUMBER})?\s+per\s?cent|\b(?:\d+|{NUMBER}) (?:in|out of) (?:every )?(?:\d+|{NUMBER})\b|\b(?:two|three)[- ](?:thirds|quarters)\b|\b(?:over|under|above|below|about|than|nearly|almost) (?:a )?half\b|\b(?:almost|virtually|nearly|practically) certain"
DIAGNOSIS = (r"\b(?:has|have|suffers? from|suffering from|confirms?|confirmed|proves?|diagnos(?:ed|is)|definitely|certainly|established|shows?|indicates?|reveals?)\b"
             r"[^.]{0,50}\b(?:cardiovascular|heart|coronary|cardiac) (?:artery )?disease\b"
             r"|\b(?:cardiovascular|heart|coronary|cardiac) (?:artery )?disease (?:is|was|has been) (?:clearly |definitely |already )?(?:present|established|confirmed|certain|proven|found)")
UNSURE = r"cannot|can't|unable|likelihood|likely|chance|probab|whether|\bif\b|\bmay\b|might|could|consider|further|evaluat|assess|\bnot\b|estimate"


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


def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I) is not None


def wording(summary: str, drivers: list, recs: list, result: dict) -> list[str]:
    """Sentences that contradict the model, even when the structured part of the report is right."""
    problems, real = [], {f["feature"]: f for f in result["factors"]}
    one_way = lambda s: "raises" if has(UP, s) and not has(DOWN, s) else "lowers" if has(DOWN, s) and not has(UP, s) else None
    for d in drivers:
        way = one_way(d["text"])
        if way and d["direction"] in ("raises", "lowers") and way != d["direction"]:
            problems.append(f"contradicted itself about {real[d['feature']]['label'].lower() if d['feature'] in real else 'a factor'}")
    texts = [summary] + [d["text"] for d in drivers] + [r["text"] for r in recs]
    for i, s in ((i, s) for i, t in enumerate(texts) for s in re.split(r"(?<=[.!?;])\s+", t)):
        # "raised glucose result" describes the patient, not an effect on the score
        s = re.sub(r"\b(?:raised|elevated|increased|higher?)\s+((?:blood )?(?:glucose|sugar))(?:\s+(?:results?|levels?|readings?))?", r"\1", s, flags=re.I)
        about_score = has(CAUSE, s) and has(SCORE, s)
        if about_score and not has(NOT_A_REASON, s):
            if any(has(p, s) for p in WEAK.values()):
                problems.append("gave smoking, alcohol or glucose as a reason for the score")
            if has(OUTSIDE, s):
                problems.append("gave a reason that is not in the data")
            named = [f for f, p in NAMES.items() if has(p, s) and f in real]
            if i == 0 and len(named) == 1 and not has("threshold", s) and one_way(s) and one_way(s) != real[named[0]]["direction"]:
                problems.append(f"contradicted the model about {real[named[0]]['label'].lower()}")
        if has(r"threshold|cut-?off", s):
            over = has(r"\b(?:above|exceed\w*|pass\w*|cross\w*|reach\w*|meets?|met|over|higher than|greater than|surpass\w*)\b", s)
            under = has(r"\b(?:below|under|short of|within|lower than|less than|beneath)\b", s)
            if has(r"\b(?:not|n't|never)\b", s):
                over, under = under, over
            if over != under and over != result["above_threshold"]:
                problems.append("put the score on the wrong side of the threshold")
        if has(WORDED, s):
            problems.append("wrote a percentage in words")
        if has(DIAGNOSIS, s) and not has(UNSURE, s):
            problems.append("stated the result as a diagnosis")
    return problems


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
    for n in re.findall(r"\d+(?:\.\d+)?\s?(?:%|per\s?cent)", everything):
        if re.sub(r"\s|per\s?cent", "", n).rstrip("%") + "%" not in allowed:
            problems.append(f"contained an unsupported number ({n})")
    problems += [msg for pattern, msg in BANNED if re.search(pattern, everything, re.I)]
    problems += wording(summary, drivers, recs, result)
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
