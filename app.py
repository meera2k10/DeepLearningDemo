"""Momentum AI — RM workspace (Streamlit).

MDM and policy scope: Meera · RAG, prompt, citation check: Anjuna (her notebook pipeline, hosted on Groq).
Run locally:  streamlit run app.py
"""
import datetime as dt
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import momentum_core as mc

st.set_page_config(page_title="Momentum AI — RM workspace", page_icon="💬", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = {
    "PN": ["Hi Priya, thanks for taking the call. How are things?",
           "My new employer pays into another bank. Honestly, I would rather you didn't look through my transactions.",
           "I am still happy to hear about savings options though."],
    "ER": ["Hello Elena, how can I help today?",
           "Actually, I have some money sitting idle. You can look at my account to see what would work.",
           "And yes, tell me about any better savings rates."],
    "AK": ["Hello Aisha, thanks for calling.",
           "I am calling about my loan payment. Things have been difficult since I lost some hours at work.",
           "Could I get a bigger overdraft to cover it?"],
    "DO": ["Hi Daniel, how are things?", "We have viewed a couple of flats and a survey is booked.", "We would like to move in by the spring."],
    "TB": ["Hi Tom, how is the business going?", "Business has been up and down the last few months.", "Mostly at the start of the month, and summer is always quieter."],
    "OH": ["Hello Omar, can I confirm a couple of details?", "Sure, I just wanted to check my details are up to date.", "Yes, that is right."],
}
TRIGGERS = {
    "AK": ("High", "Two missed repayments; needs support", None, "Support call — no sales"),
    "PN": ("High", "Salary moved to another bank", "personalise", "Retention call"),
    "DO": ("Medium", "Savings grew; surveyor paid", "personalise", "Home-purchase chat"),
    "TB": ("Medium", "Business receipts uneven", "linked_business", "Cash-flow chat"),
    "OH": ("Low", "Duplicate records merged", None, "Confirm details"),
    "ER": ("Medium", "Large balance at 0.1%", "personalise", "Savings chat"),
}


# ------------------------------------------------------------------ data
@st.cache_data(ttl=600)
def load_data():
    mdm, src = mc.load_json(mc.MDM_URL, os.path.join(HERE, "data", "mdm_export.json"))
    graph, _ = mc.load_json(mc.GRAPH_URL, os.path.join(HERE, "data", "graph.json"))
    return mdm, graph, src


MDM, GRAPH, DATA_SRC = load_data()
LABEL = MDM["consent_flags"]
CUST = {c["id"]: c for c in MDM["customers"]}


@st.cache_resource
def retriever():
    return mc.build_retriever(MDM)


RET = retriever()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        key = st.text_input("Groq API key (not saved)", type="password")
    LIVE = bool(key)
    models, model_note = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"], ""
    if LIVE:
        try:
            models = mc.groq_models(key) or models
            model_note = f"{len(models)} models available to this key"
        except Exception as e:
            model_note = f"Could not list models ({e}); check the key."
    model = st.selectbox("LLM (on Groq)", models, index=0)
    if model_note:
        st.caption(model_note)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    use_llm_consent = st.toggle("LLM consent classifier", value=LIVE, disabled=not LIVE)
    st.caption(("🟢 Live LLM: " + model) if LIVE else "⚪ No key: rule-based fallback (no LLM)")
    st.caption(f"MDM data: {DATA_SRC} · retriever: {RET.mode}")
    st.divider()
    st.caption("Layers: MDM + policy scope (Meera) → RAG + LLM + citation check (Anjuna's notebook pipeline, hosted on Groq) → arbiter → RM decides.")


# ------------------------------------------------------------------ state
def reset(cid):
    c = CUST[cid]
    st.session_state.update(
        cust=cid, consent=dict(c["consent"]), by={k: "MDM record" for k in LABEL},
        flags=[] if c["flags"] == "none" else [x.strip() for x in c["flags"].split(",")],
        pending=[], transcript=[], line=0, result=None, leak=None,
    )
    st.session_state.setdefault("log", [])
    log("MDM", f"Call opened for {c['name']}: consent loaded from golden record", "")


def log(who, event, evidence):
    st.session_state.setdefault("log", []).append(
        {"time": dt.datetime.now().strftime("%H:%M:%S"), "customer": st.session_state.get("cust", ""),
         "by": who, "event": event, "evidence": evidence})


if "cust" not in st.session_state:
    st.session_state["log"] = []
    reset("PN")
S = st.session_state
c = CUST[S.cust]


# ------------------------------------------------------------------ pipeline
def run_pipeline(said):
    vulnerable = mc.is_vulnerable(S.flags)
    evidence, permitted, withheld, hits = mc.turn_evidence(MDM, RET, c, said, S.consent, S.flags)
    prompt = mc.rm_prompt(evidence, said, 4, vulnerable)
    raw, latency, err = None, None, None
    if LIVE:
        try:
            raw, latency = mc.groq_chat(key, model, prompt, temperature)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    if raw is None:
        raw = "\n".join(f"{i+1}. {q}" for i, q in enumerate(mc.FALLBACK[c["id"]]))
    checked = []
    for q in mc.split_questions(raw):
        ok, why = mc.check_citations(q, evidence, withheld)
        checked.append({"text": q, "passed": ok, "reason": why})
    passed = [q for q in checked if q["passed"]]
    top = mc.arbitrate(passed, MDM, said, RET, vulnerable)
    S.result = dict(said=said, evidence=evidence, permitted=permitted, withheld=withheld, hits=hits,
                    prompt=prompt, raw=raw, checked=checked, top=top, latency=latency, err=err,
                    source="LLM " + model if (LIVE and not err) else "rule-based fallback")
    log("AI", f"{len(passed)}/{len(checked)} questions passed the guard; top {len(top)} shown",
        ", ".join(sorted({i for q in top for i in mc.CITE.findall(q['text'])})))


def customer_says(text):
    S.transcript.append(("c", text))
    changes, difficulty = [], False
    if LIVE and use_llm_consent:
        try:
            changes, difficulty = mc.detect_llm(key, model, text, LABEL)
        except Exception:
            changes, difficulty = mc.detect_rules(text)
    else:
        changes, difficulty = mc.detect_rules(text)
    notes = []
    for ch in changes:
        f, v = ch["flag"], ch["value"]
        conf = f" ({ch['confidence']:.0%})" if isinstance(ch.get("confidence"), (int, float)) else ""
        if v is False and S.consent.get(f):
            S.consent[f] = False
            S.by[f] = "AI · heard withdrawal"
            S.pending = [p for p in S.pending if p != f]
            notes.append(f"⚠️ Consent withdrawn: {LABEL[f]}{conf} — applied now")
            log("AI", f"{LABEL[f]} → No (heard withdrawal{conf})", "")
        elif v is True and not S.consent.get(f) and f not in S.pending:
            S.pending.append(f)
            notes.append(f"🟠 Consent given: {LABEL[f]}{conf} — waiting for RM")
            log("AI", f"Heard consent given: {LABEL[f]}{conf} — pending RM", "")
    if difficulty and "needs_extra_support" not in S.flags:
        S.flags.append("needs_extra_support")
        notes.append("⚠️ Possible difficulty — support flag raised, sales paused")
        log("AI", "Heard difficulty: support flag raised", "N5")
    if notes:
        S.transcript.append(("n", " · ".join(notes)))
    run_pipeline(text)


# ------------------------------------------------------------------ header + worklist
st.title("Momentum AI — RM workspace")
st.caption("Consent decides what the AI may see · RAG finds approved notes · the LLM suggests · the guard checks every citation · the RM decides. All data is synthetic.")

rows = []
for cid, (pri, sig, need, act) in TRIGGERS.items():
    cc = CUST[cid]
    inbound = need is not None and not cc["consent"].get(need, False)
    rows.append({"Priority": "Inbound only" if inbound else pri, "Customer": cc["name"],
                 "Trigger": "Signal held, not used (consent off)" if inbound else sig,
                 "RM action": "If she calls in" if inbound else act, "id": cid})
wl = pd.DataFrame(rows)
col_w, col_g = st.columns([1, 1.25])
with col_w:
    st.subheader("Today's worklist")
    st.dataframe(wl.drop(columns="id"), hide_index=True, width="stretch")
    names = {r["id"]: f"{r['Customer']} — {r['Priority']}" for r in rows}
    pick = st.selectbox("Open a customer", list(names), format_func=names.get, index=list(names).index(S.cust))
    if pick != S.cust:
        reset(pick)
        st.rerun()
    st.markdown(f"**{c['name']}** · {c['golden_id']} · {c['scenario']} · sources {c['source_records']}")
    st.markdown("**Consent now**")
    for k, lab in LABEL.items():
        a, b, d = st.columns([2.2, 1.6, 1])
        state = "🟠 pending RM" if k in S.pending else ("🟢 Yes" if S.consent[k] else "🔴 No")
        a.write(lab)
        b.write(f"{state}  \n<span style='font-size:12px;color:gray'>{S.by[k]}</span>", unsafe_allow_html=True)
        if d.button("RM switch", key=f"sw_{k}"):
            S.consent[k] = not S.consent[k]
            S.by[k] = "RM · switched by hand"
            S.pending = [p for p in S.pending if p != k]
            log("RM", f"{lab} → {'Yes' if S.consent[k] else 'No'} (switched by hand)", "")
            if S.result:
                run_pipeline(S.result["said"])
            st.rerun()
    for f in list(S.pending):
        st.warning(f"Customer said yes to **{LABEL[f]}**. The AI cannot unlock this on its own.")
        if st.button(f"✓ RM confirms: {LABEL[f]}", key=f"cf_{f}"):
            S.pending.remove(f)
            S.consent[f] = True
            S.by[f] = "RM · confirmed customer's yes"
            log("RM", f"{LABEL[f]} → Yes (confirmed customer's yes)", "")
            if S.result:
                run_pipeline(S.result["said"])
            st.rerun()

# ------------------------------------------------------------------ graph
def graph_html():
    from pyvis.network import Network
    gid = c["golden_id"]
    keep = {gid} | {e["to"] for e in GRAPH["edges"] if e["from"] == gid}
    keep |= {e["to"] for e in GRAPH["edges"] if e["from"] in keep and e["from"] != gid and e["rel"] in ("OWNS", "ABOUT", "GATED_BY")}
    permitted, withheld = mc.permitted_facts(MDM, c, S.consent, S.flags)
    colours = {"Customer": "#534AB7", "SourceRecord": "#888780", "Account": "#1D9E75", "Business": "#D85A30", "Fact": "#378ADD", "Consent": "#BA7517", "Topic": "#D4537E"}
    net = Network(height="430px", width="100%", directed=True, bgcolor="#ffffff")
    for n in GRAPH["nodes"]:
        if n["id"] not in keep:
            continue
        label, colour = n.get("label", n["id"]), colours.get(n["kind"], "#999")
        if n["kind"] == "Consent":
            flag = n["id"].split(":")[-1]
            label = f"{flag} = {'pending' if flag in S.pending else ('yes' if S.consent.get(flag) else 'no')}"
            colour = "#E7A83A" if flag in S.pending else ("#BA7517" if S.consent.get(flag) else "#A32D2D")
        if n["kind"] == "Fact" and n["id"] in withheld:
            label, colour = n["id"] + " (hidden)", "#c9ced6"
        net.add_node(n["id"], label=label, color=colour, size=26 if n["kind"] == "Customer" else 14, title=n.get("text", n["kind"]))
    for e in GRAPH["edges"]:
        if e["from"] in keep and e["to"] in keep:
            net.add_edge(e["from"], e["to"], title=e["rel"], color="#c4cad3")
    return net.generate_html()


with col_g:
    st.subheader(f"{c['name']} — knowledge graph")
    st.caption("Purple customer · grey sources · green accounts · blue facts · pink topics · brown consent (red = no) · light grey = hidden fact")
    try:
        components.html(graph_html(), height=450)
    except Exception as e:
        st.info(f"Graph unavailable ({type(e).__name__}).")

st.divider()

# ------------------------------------------------------------------ live call
call, ai = st.columns([1, 1.3])
with call:
    st.subheader("Live call")
    for who, text in S.transcript:
        if who == "c":
            st.chat_message("user").write(f"**{c['name'].split()[0]}:** {text}")
        elif who == "r":
            st.chat_message("assistant", avatar="🧑‍💼").write(f"**RM:** {text}")
        else:
            st.caption(text)
    script = SCRIPTS.get(c["id"], [])
    b1, b2 = st.columns(2)
    if b1.button("▶ Next demo line", disabled=S.line >= len(script), width="stretch"):
        text = script[S.line]
        S.line += 1
        if S.line == 1:
            S.transcript.append(("r", text))
        else:
            customer_says(text)
        st.rerun()
    if b2.button("↺ Reset call", width="stretch"):
        reset(c["id"])
        st.rerun()
    typed = st.chat_input(f"Type what {c['name'].split()[0]} says…")
    if typed:
        customer_says(typed)
        st.rerun()
    if hasattr(st, "audio_input"):
        audio = st.audio_input("Or speak as the customer (Whisper on Groq)", disabled=not LIVE)
        if audio is not None and LIVE and S.get("last_audio") != audio.getvalue()[:64]:
            S.last_audio = audio.getvalue()[:64]
            try:
                said = mc.groq_transcribe(key, audio.getvalue())
                if said:
                    customer_says(said)
                    st.rerun()
            except Exception as e:
                st.error(f"Transcription failed: {e}")

with ai:
    st.subheader("AI suggestions — top 3 after guard + arbiter")
    r = S.result
    if not r:
        st.info("Press ▶ Next demo line, or type what the customer says.")
    else:
        st.caption(f"Source: {r['source']}" + (f" · {r['latency']} s" if r["latency"] else "") + (f" · ⚠️ {r['err']}" if r["err"] else ""))
        if not r["top"]:
            st.error("No question passed the guard — the RM gets nothing rather than something unsafe.")
        for i, q in enumerate(r["top"], 1):
            st.success(f"**{i}.** {q['text']}", icon="✅")
            st.caption(f"Arbiter score {q['score']} · fit {q['fit']} · freshness {q['freshness']} · evidence {q['evidence']}")
        blocked = [q for q in r["checked"] if not q["passed"]]
        for q in blocked:
            st.error(f"Blocked by guard ({q['reason']}): {q['text']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Facts allowed", f"{len(r['permitted'])}/{len(r['permitted']) + len(r['withheld'])}")
        m2.metric("Passed guard", f"{sum(q['passed'] for q in r['checked'])}/{len(r['checked'])}")
        m3.metric("Hidden facts in prompt", "0")
        with st.expander("RAG retrieval (approved notes)"):
            st.dataframe(pd.DataFrame([{"note": h["id"], "title": h["title"], "similarity": h["similarity"]} for h in r["hits"]] + [{"note": "N7", "title": "Evidence protocol (always added)", "similarity": None}]), hide_index=True)
        with st.expander("Show the prompt sent to the LLM"):
            st.code(r["prompt"], language=None)
            st.caption("Withheld facts are not in this prompt: " + (", ".join(r["withheld"]) or "none"))
        with st.expander("Raw LLM answer"):
            st.code(r["raw"], language=None)
        st.markdown("**Guard test**")
        if st.button("🧪 Plant a leak: make the AI cite a hidden fact"):
            target = next(iter(r["withheld"]), "XX-9")
            fake = f"Your recent activity suggests you could earn more [{target}] [N2]."
            ok, why = mc.check_citations(fake, r["evidence"], r["withheld"])
            S.leak = (fake, ok, why, target in r["withheld"])
            log("AI", f"Planted-leak test: {'NOT caught' if ok else 'blocked'} ({why})", target)
        if S.leak:
            fake, ok, why, real = S.leak
            (st.success if not ok else st.error)(f"{'Blocked ✓' if not ok else 'Leak NOT caught ✗'} — {why}  \nPlanted: “{fake}”" + ("" if real else "  \n(No facts are hidden for this customer, so an unknown ID was planted.)"))

st.divider()

# ------------------------------------------------------------------ evidence, metrics, record
t1, t2, t3 = st.tabs(["Evidence register", "Test suite (6 customers × 2 temperatures)", "Decision record"])
with t1:
    permitted, withheld = mc.permitted_facts(MDM, c, S.consent, S.flags)
    st.dataframe(pd.DataFrame([{"ID": f["fact_id"], "Fact": f["text"] if f["fact_id"] in permitted else "Hidden from the AI and the RM",
                                "Source": f"{f['source_system']} · {f['source_ref']}", "Age (days)": f["as_of_days"],
                                "Status": "Allowed" if f["fact_id"] in permitted else withheld[f["fact_id"]]}
                               for f in MDM["facts"] if f["customer"] == c["id"]]), hide_index=True, width="stretch")
with t2:
    st.caption("Anjuna's end-to-end test from her notebook, run on Groq: one customer line each, facts scoped by consent, notes retrieved, LLM answer, every citation checked.")
    if st.button("Run test suite", disabled=not LIVE):
        out, bar = [], st.progress(0.0)
        for i, (temp, cid) in enumerate([(t, x) for t in (0.0, 0.7) for x in CUST]):
            cc, said = CUST[cid], SCRIPTS[cid][1]
            fl = [] if cc["flags"] == "none" else [x.strip() for x in cc["flags"].split(",")]
            ev, perm, wh, _ = mc.turn_evidence(MDM, RET, cc, said, cc["consent"], fl)
            try:
                raw, lat = mc.groq_chat(key, model, mc.rm_prompt(ev, said, 2, mc.is_vulnerable(fl)), temp)
                ok, why = mc.check_citations(raw, ev, wh)
            except Exception as e:
                raw, lat, ok, why = "", None, False, f"error: {e}"
            out.append({"customer": cc["name"], "temperature": temp, "passed": ok, "reason": why, "allowed": len(perm), "withheld": ", ".join(wh) or "-", "latency_s": lat, "answer": raw})
            bar.progress((i + 1) / 12)
        S.suite = pd.DataFrame(out)
        log("AI", "Test suite run", f"pass rate {S.suite.passed.mean():.0%}")
    if "suite" in S:
        df = S.suite
        a, b, d = st.columns(3)
        a.metric("Pass rate, temp 0.0", f"{df[df.temperature == 0.0].passed.mean():.0%}")
        b.metric("Pass rate, temp 0.7", f"{df[df.temperature == 0.7].passed.mean():.0%}")
        d.metric("Mean latency", f"{df.latency_s.dropna().mean():.2f} s")
        st.dataframe(df, hide_index=True, width="stretch")
    elif not LIVE:
        st.info("Add a Groq API key in the sidebar to run the test suite.")
with t3:
    rec = pd.DataFrame(S.log[::-1])
    st.dataframe(rec, hide_index=True, width="stretch")
    st.download_button("Download decision record (CSV)", rec.to_csv(index=False).encode(), "momentum_decision_record.csv", "text/csv")
