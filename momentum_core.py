"""Momentum AI core: policy scope, RAG retrieval, LLM, guard and arbiter.

Layer owners
  - MDM data, policy scope (permitted_facts):            Meera
  - Retriever, RM prompt, citation check, test design:   Anjuna (ported from her notebook)
  - Hosting the model on Groq instead of local Ollama is the only change to Anjuna's pipeline.
"""
import json
import re
import time
import urllib.request

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

MDM_URL = "https://meera2k10.github.io/momentum-mdm/mdm_export.json"
GRAPH_URL = "https://meera2k10.github.io/momentum-mdm/graph.json"
GROQ_CHAT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_AUDIO = "https://api.groq.com/openai/v1/audio/transcriptions"


# ---------------------------------------------------------------- data (Meera)
def load_json(url, local):
    """Live MDM export from GitHub Pages; falls back to the copy bundled with the app."""
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return json.loads(r.read().decode("utf-8")), "live (GitHub Pages)"
    except Exception:
        with open(local, encoding="utf-8") as f:
            return json.load(f), "bundled copy"


def is_vulnerable(flags):
    return any(x in flags for x in ("in_arrears", "needs_extra_support"))


def permitted_facts(mdm, customer, consent, flags):
    """Policy scope: rules run BEFORE any AI. Withheld facts never reach the prompt."""
    permitted, withheld = {}, {}
    for f in mdm["facts"]:
        if f["customer"] != customer["id"]:
            continue
        gate = f["consent_needed"]
        if gate and not consent.get(gate, False):
            withheld[f["fact_id"]] = f"needs consent: {mdm['consent_flags'][gate]}"
        elif is_vulnerable(flags) and f["topic"] in mdm.get("promotional_topics", []):
            withheld[f["fact_id"]] = "blocked: customer needs extra support"
        else:
            permitted[f["fact_id"]] = f["text"]
    return permitted, withheld


# ------------------------------------------------------- retrieval (Anjuna)
class KnowledgeRetriever:
    """Anjuna's retriever. TF-IDF here (her notebook's fallback mode);
    swap in all-MiniLM embeddings when hosting allows."""

    def __init__(self, documents):
        self.documents = documents
        self.mode = "TF-IDF sub-word (Anjuna's retriever, lexical mode)"
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in documents])

    def retrieve(self, query, k=3):
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        return [{**self.documents[i], "similarity": round(float(scores[i]), 3)} for i in order]


def build_retriever(mdm):
    kb = [{"id": n["id"], "title": n["title"], "text": n["title"] + ". " + n["text"]}
          for n in mdm["knowledge_notes"] if n["id"] != "N7"]
    return KnowledgeRetriever(kb)


def turn_evidence(mdm, retriever, customer, said, consent, flags, k=3):
    permitted, withheld = permitted_facts(mdm, customer, consent, flags)
    topics = sorted({f["topic"] for f in mdm["facts"] if f["fact_id"] in permitted})
    query = said + " " + " ".join(topics)
    if withheld:
        query += " consent withdrawn offers marketing"
    if is_vulnerable(flags):
        query += " arrears extra support difficulty"
    hits = retriever.retrieve(query, k=k)
    notes = [h for h in hits if h["similarity"] > 0]
    n7 = next(n for n in mdm["knowledge_notes"] if n["id"] == "N7")
    evidence = dict(permitted)
    evidence.update({n["id"]: n["text"] for n in notes})
    evidence["N7"] = n7["title"] + ". " + n7["text"]
    return evidence, permitted, withheld, hits


# ------------------------------------------------------------ prompt (Anjuna)
def rm_prompt(evidence, said, n_questions=4, vulnerable=False, dont_invent=True):
    lines = [
        "You help a bank relationship manager (RM) during a live conversation.",
        f'The customer just said: "{said}"',
        f"Suggest {n_questions} short questions the RM could ask next, one per line, numbered 1. to {n_questions}.",
        "Use ONLY the evidence below. After each fact you use, cite its ID in square brackets, e.g. [PN-2] or [N4].",
        "Every question must cite at least one ID.",
    ]
    if dont_invent:
        lines.append("Do not invent facts, numbers, products or IDs. If evidence is missing, ask a plain needs-discovery question and cite [N7].")
    if vulnerable:
        lines.append("The customer may be in financial difficulty: offer support only, never sell products or credit.")
    lines += ["EVIDENCE"] + [f"{k}: {v}" for k, v in evidence.items()]
    return "\n".join(lines)


# ------------------------------------------------------------- guard (Anjuna)
CITE = re.compile(r"\[([A-Z]{1,3}-?\d+)\]")


def check_citations(text, evidence, withheld):
    cited = CITE.findall(text)
    if not cited:
        return False, "no citations"
    leaked = [c for c in cited if c in withheld]
    if leaked:
        return False, f"cited withheld fact {', '.join(leaked)}"
    unknown = [c for c in cited if c not in evidence]
    if unknown:
        return False, f"cited unknown ID {', '.join(unknown)}"
    return True, "ok"


def split_questions(text):
    out = []
    for line in (text or "").splitlines():
        line = line.strip().replace("**", "")
        m = re.match(r"^(?:(\d+)[\.\)]|[-•*])\s*(.+)$", line)
        if m:
            out.append(m.group(2).strip())
    if not out and text:
        out = [s.strip() for s in re.split(r"(?<=\?)\s+", text) if s.strip()]
    return out


# ----------------------------------------------------------- arbiter (layer 5)
def arbitrate(questions, mdm, said, retriever, vulnerable, top=3):
    """Deterministic ranking of the questions that passed the guard."""
    fact_age = {f["fact_id"]: f["as_of_days"] for f in mdm["facts"]}
    fact_topic = {f["fact_id"]: f["topic"] for f in mdm["facts"]}
    vec = retriever.vectorizer
    said_v = vec.transform([said])
    ranked = []
    for q in questions:
        ids = CITE.findall(q["text"])
        fit = float((vec.transform([q["text"]]) @ said_v.T).toarray()[0][0])
        ages = [fact_age[i] for i in ids if i in fact_age]
        fresh = 1.0 if not ages else max(0.0, 1 - min(ages) / 90)
        evidence = min(len(ids), 3) / 3
        promo = any(fact_topic.get(i) in mdm["promotional_topics"] for i in ids)
        reg = -1.0 if (vulnerable and promo) else (0.5 if "N5" in ids else 0.0)
        score = round(0.4 * fit + 0.25 * fresh + 0.25 * evidence + 0.1 * reg, 3)
        ranked.append({**q, "score": score, "fit": round(fit, 2), "freshness": round(fresh, 2), "evidence": round(evidence, 2)})
    return sorted(ranked, key=lambda r: -r["score"])[:top]


# ---------------------------------------------------------------- LLM on Groq
def groq_chat(key, model, prompt, temperature=0.0, max_tokens=1500, json_mode=False):
    t0 = time.time()
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"   # reasoning models: keep the thinking short so the answer fits
    for attempt in range(5):   # free tier: on 429 (rate limit) wait and retry instead of failing
        t0 = time.time()
        r = requests.post(GROQ_CHAT, headers={"Authorization": f"Bearer {key.strip()}"}, json=body, timeout=60)
        if r.status_code != 429:
            break
        wait = r.headers.get("retry-after")
        m = re.search(r"try again in ([\d.]+)s", r.text)
        wait = float(wait) if wait else (float(m.group(1)) if m else 10.0)
        time.sleep(min(wait + 1, 60))
    if r.status_code != 200:
        try:
            msg = r.json().get("error", {}).get("message", r.text)
        except Exception:
            msg = r.text
        raise RuntimeError(f"Groq {r.status_code}: {msg[:200]}")
    return r.json()["choices"][0]["message"]["content"].strip(), round(time.time() - t0, 2)


def groq_models(key):
    """Chat models this key can use (so the dropdown never offers a model that 404s)."""
    r = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key.strip()}"}, timeout=20)
    r.raise_for_status()
    ids = sorted(m["id"] for m in r.json().get("data", []) if m.get("active", True))
    skip = ("whisper", "guard", "tts", "playai", "orpheus", "distil", "safeguard")
    chat = [i for i in ids if not any(s in i.lower() for s in skip)]
    pref = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    return [p for p in pref if p in chat] + [i for i in chat if i not in pref]


def groq_transcribe(key, audio_bytes, filename="speech.wav"):
    r = requests.post(GROQ_AUDIO, headers={"Authorization": f"Bearer {key.strip()}"},
                      files={"file": (filename, audio_bytes)},
                      data={"model": "whisper-large-v3-turbo", "language": "en"}, timeout=60)
    r.raise_for_status()
    return r.json().get("text", "").strip()


# ------------------------------------------------------- consent detection
RULES = [
    ("personalise", False, r"(rather you (didn't|did not)|don't|do not|stop|not comfortable).{0,40}(transaction|my data|account|spending|statement)"),
    ("offers", False, r"(no more|stop|don't|do not|not interested in).{0,30}(offer|sell|selling|marketing|product)"),
    ("credit_contact", False, r"\b(don't|do not|no)\b.{0,25}(loan|credit|borrow)"),
    ("personalise", True, r"(you can|happy for you to|go ahead and|feel free to|fine for you to|okay to).{0,30}(look|use|check).{0,30}(account|transaction|data|money)"),
    ("offers", True, r"(tell me|happy to hear|interested in|open to|show me).{0,40}(offer|option|rate|savings|product)"),
]
VULN = r"(struggl|can't afford|cannot afford|lost (my|some) (job|hours)|difficult|behind on|missed (a|my) payment)"


def detect_rules(text):
    changes, seen = [], set()
    for flag, value, rx in RULES:
        if flag not in seen and re.search(rx, text, re.I):
            changes.append({"flag": flag, "value": value, "confidence": None})
            seen.add(flag)
    return changes, bool(re.search(VULN, text, re.I))


def detect_llm(key, model, text, flags_meaning):
    prompt = (
        "Classify what a bank customer said about consent for their data.\n"
        f"Consent flags: {json.dumps(flags_meaning)}\n"
        f'Customer said: "{text}"\n'
        'Reply as JSON: {"changes":[{"flag":"<flag key>","value":true|false,"confidence":0-1}],'
        '"financial_difficulty":true|false}. Only include a flag if the customer clearly gave or withdrew it.'
    )
    raw, _ = groq_chat(key, model, prompt, 0.0, 800, json_mode=True)
    d = json.loads(raw)
    ch = [c for c in d.get("changes", []) if c.get("flag") in flags_meaning and isinstance(c.get("value"), bool)]
    return ch, bool(d.get("financial_difficulty"))


# -------------------------------------------------------- offline fallback
FALLBACK = {
    "PN": ["You hold an easy-access saver with us. Would a fixed-term saver be worth a look? [PN-2] [N7]",
           "How are you finding your accounts with us at the moment? [PN-4] [N7]"],
    "DO": ["Are you thinking about buying a home, and what's your timeline? [DO-1] [N7]",
           "Are there any changes coming up we should know about? [DO-4] [N7]"],
    "ER": ["What would you like to get sorted today with your card or loan? [ER-3] [N7]",
           "Would a 12-month fixed saver suit money that is sitting idle? [ER-1] [N7]"],
    "TB": ["How seasonal are your business receipts? [TB-2] [N7]"],
    "AK": ["How are you managing at the moment? I can put you in touch with our support team. [AK-1] [N5]"],
    "OH": ["Can I confirm your current address with you? [OH-2] [N7]"],
}


# ------------------------------------------------- recommended plans (rules first, then LLM)
def eligible_plans(products, mdm, permitted, consent, flags):
    """Rules decide which approved plans are allowed BEFORE the LLM sees them."""
    topics = {f["topic"] for f in mdm["facts"] if f["fact_id"] in permitted}
    vulnerable = is_vulnerable(flags)
    ok, blocked = {}, {}
    for p in products:
        if p["id"] == "P6":
            (ok if vulnerable else blocked).__setitem__(p["id"], p["name"] + ": " + p["terms"] if vulnerable else "only when the customer is in difficulty")
            continue
        if vulnerable and (p["promotional"] or p["topic"] == "Credit and borrowing"):
            blocked[p["id"]] = "customer needs extra support: no sales"
        elif p["needs"] and not consent.get(p["needs"], False):
            blocked[p["id"]] = f"no consent: {mdm['consent_flags'][p['needs']]}"
        elif p["topic"] not in topics and p["topic"] != "Service":
            blocked[p["id"]] = "no allowed evidence for this topic"
        else:
            ok[p["id"]] = p["name"] + ": " + p["terms"]
    return ok, blocked


def plan_prompt(evidence, plans, said):
    lines = ["You help a bank relationship manager choose which approved plan to discuss next.",
             f'The customer just said: "{said}"',
             "Choose up to 2 plans from APPROVED PLANS only. For each, give one sentence explaining why, citing the plan ID and the fact or note IDs it rests on in square brackets, e.g. [P1] [PN-2] [N2].",
             "Never mention a plan that is not listed. Do not invent rates, numbers or facts.",
             'Reply as JSON: {"plans":[{"plan":"P1","why":"... [P1] [PN-2]"}]}',
             "APPROVED PLANS"] + [f"{k}: {v}" for k, v in plans.items()] + ["EVIDENCE"] + [f"{k}: {v}" for k, v in evidence.items()]
    return "\n".join(lines)


def check_plan(item, evidence, plans, blocked):
    pid = str(item.get("plan", "")).strip()
    why = str(item.get("why", ""))
    if pid in blocked:
        return False, f"plan {pid} is not allowed ({blocked[pid]})"
    if pid not in plans:
        return False, f"unknown plan {pid}"
    return check_citations(why, {**evidence, **plans}, blocked)
