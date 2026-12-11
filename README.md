# Momentum AI — RM workspace (Streamlit)

One app that runs the whole Momentum AI pipeline with a real LLM:

| Layer | What it does | Owner |
|---|---|---|
| MDM golden record + evidence register | `data/mdm_export.json`, `data/graph.json` (loaded live from GitHub Pages, bundled copy as backup) | Meera |
| Policy scope | `permitted_facts()` removes facts without consent **before** any AI runs | Meera |
| RAG retrieval | `KnowledgeRetriever` over approved notes N1–N7 | Anjuna (from her notebook) |
| Prompt | `rm_prompt()` — evidence-only, cite every ID | Anjuna (from her notebook) |
| LLM | Llama on **Groq** (her notebook used Llama 3.2 on local Ollama) | Anjuna's design, hosted on Groq |
| Guard | `check_citations()` — hidden or unknown ID = blocked | Anjuna (from her notebook) |
| Arbiter | ranks passing questions: fit, freshness, evidence, regulatory priority; keeps top 3 | Team design |
| RM + decision record | RM confirms consent "yes", every step logged, CSV download | Team design |

## Run on your laptop
```
pip install -r requirements.txt
streamlit run app.py
```
Paste your Groq key in the sidebar (it is not saved). Without a key the app still runs with a rule-based fallback.

## Deploy free on Streamlit Community Cloud
1. Put this folder in your GitHub repo `momentum-mdm` as a folder named `streamlit_app` (upload all files, including the `data` folder).
2. Go to share.streamlit.io → sign in with GitHub → **Create app** → choose repo `meera2k10/momentum-mdm`, branch `main`, main file `streamlit_app/app.py`.
3. Open **Advanced settings → Secrets** and paste:
   `GROQ_API_KEY = "gsk_your_key"`
4. Click **Deploy**. First start takes 2–3 minutes. You get a link like `https://momentum-ai.streamlit.app`.

Never put the key in the code or in GitHub.

## Demo script (3 minutes)
1. Worklist → open **Priya** → ▶ Next demo line ×3: consent withdrawn, PN-1/PN-3 hidden in the graph, top-3 questions cite only allowed facts.
2. Click **Show the prompt** → the hidden facts are not in it.
3. Click **🧪 Plant a leak** → the guard blocks it.
4. Open **Elena** → she says yes → AI marks it pending → **RM confirms** → facts unlock, suggestions change.
5. Open **Aisha** → difficulty heard → support only, no sales.
6. **Test suite** tab → Run → pass rate at temperature 0 and 0.7.
7. **Decision record** tab → download CSV.
