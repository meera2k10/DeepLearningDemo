"""Generate 94 synthetic customers in the same schema as the MDM export (6 demo customers + 94 = 100).
Fully synthetic: names are random combinations, amounts are drawn from simple ranges. Seeded, so reproducible.
Run:  python make_synthetic.py   ->  data/synthetic_customers.json
"""
import itertools
import json
import random

random.seed(42)
FIRST = ["Aisha", "Omar", "Fatima", "Rahul", "Sara", "Yusuf", "Mei", "James", "Layla", "Arjun", "Noor", "Daniel", "Hana", "Karim",
         "Emma", "Ravi", "Zara", "Lucas", "Mariam", "Ethan", "Priya", "Ali", "Chloe", "Hassan", "Anika", "Leo", "Reem", "Sanjay", "Olivia", "Tariq"]
LAST = ["Khan", "Patel", "Haddad", "Smith", "Rahman", "Nair", "Chen", "Al Mansoori", "Fernandes", "Iyer", "Brown", "Saleh", "Kapoor",
        "Wilson", "Hussain", "Menon", "Garcia", "Qureshi", "Taylor", "Abdullah"]

SCENARIOS = {
    "salary_moved": dict(w=14, scen="Salary moved elsewhere", pri="High", sig="Salary moved to another bank", act="Retention call", facts=[
        ("Monthly salary of £{sal:,} has been paid into another bank since {d} Oct. It was paid here for {yrs} years.", "Transaction warehouse", "personalise", "Retention"),
        ("Holds a current account and an easy-access saver with £{bal:,}.", "CRM", None, "Savings"),
        ("Easy-access saver pays 2.1%; the 12-month fixed saver pays 4.3%.", "Product catalogue", "personalise", "Savings")]),
    "idle_cash": dict(w=16, scen="Idle cash", pri="Medium", sig="Large balance earning 0.1%", act="Savings chat", facts=[
        ("A lump sum of £{lump:,} arrived on {d} Oct and is held in the current account.", "Transaction warehouse", "personalise", "Savings"),
        ("Current account interest rate is 0.1% (variable).", "Product catalogue", None, "Savings")]),
    "home_purchase": dict(w=12, scen="Home purchase signals", pri="Medium", sig="Savings grew; surveyor paid", act="Home-purchase chat", facts=[
        ("Savings grew by £{grow:,} in the last 6 months.", "Transaction warehouse", "personalise", "Home purchase"),
        ("Paid £{surv} to a chartered surveyor on {d} Nov.", "Transaction warehouse", "personalise", "Home purchase"),
        ("Pays rent of £{rent:,} a month.", "Transaction warehouse", "personalise", "Home purchase")]),
    "business": dict(w=10, scen="Linked business", pri="Medium", sig="Business receipts uneven", act="Cash-flow chat", facts=[
        ("Owns {biz}, which banks with us.", "CRM", None, "Business banking"),
        ("Business receipts varied by {var}% month to month over the last quarter.", "Business ledger", "linked_business", "Business banking")]),
    "arrears": dict(w=10, scen="Vulnerable customer", pri="High", sig="Missed repayments; needs support", act="Support call — no sales", flags="in_arrears, needs_extra_support", facts=[
        ("Missed {miss} personal loan repayments in the last 3 months.", "Collections", None, "Credit and borrowing"),
        ("Marked as needing extra support after a call on {d} Nov.", "CRM", None, "Credit and borrowing")]),
    "card_spend": dict(w=12, scen="High card spend", pri="Medium", sig="Card spend up {up}% in 3 months", act="Credit review", facts=[
        ("Credit card spend averaged £{spend:,} a month over the last 3 months.", "Transaction warehouse", "personalise", "Credit and borrowing"),
        ("Has held the credit card for {yrs} years with no missed payments.", "Cards system", None, "Credit and borrowing")]),
    "duplicate": dict(w=8, scen="Duplicate records merged", pri="Low", sig="Duplicate records merged", act="Confirm details", facts=[
        ("Two customer records were merged into one on national ID.", "MDM", None, "Service"),
        ("Address updated to the most recent one on {d} Nov.", "MDM", None, "Service")]),
    "quiet": dict(w=12, scen="No trigger", pri=None, sig="", act="", facts=[
        ("Holds a current account with us since {since}.", "CRM", None, "Service")]),
}
BIZ = ["a small café", "a design studio", "a logistics firm", "a dental clinic", "a bakery", "an IT consultancy", "a tailoring shop"]

ids = ["".join(p) for p in itertools.product("ABCDEFGHJKLMNPQRSTUVWXYZ", repeat=2)]
taken = {"PN", "DO", "ER", "TB", "AK", "OH"}
ids = [i for i in ids if i not in taken]
random.shuffle(ids)

customers, facts, triggers = [], [], {}
names = random.sample([f"{f} {l}" for f in FIRST for l in LAST], 94)
weights = [v["w"] for v in SCENARIOS.values()]
for n, name in enumerate(names):
    cid, gid = ids[n], f"GC-{n + 7:05d}"
    key = random.choices(list(SCENARIOS), weights)[0]
    s = SCENARIOS[key]
    consent = {"personalise": random.random() < 0.78, "offers": random.random() < 0.68,
               "credit_contact": random.random() < 0.6, "linked_business": key == "business" and random.random() < 0.7}
    vals = dict(sal=random.randrange(2800, 9000, 50), d=random.randint(1, 28), yrs=random.randint(2, 12), bal=random.randrange(3000, 60000, 500),
                lump=random.randrange(10000, 120000, 1000), grow=random.randrange(8000, 40000, 500), surv=random.randrange(450, 1200, 10),
                rent=random.randrange(900, 3200, 50), biz=random.choice(BIZ), var=random.randint(25, 70), miss=random.randint(2, 3),
                up=random.randint(30, 80), spend=random.randrange(2500, 9000, 100), since=random.randint(2008, 2022))
    customers.append({"id": cid, "golden_id": gid, "name": name, "consent": consent,
                      "consent_events": [{"flag": k, "value": v, "ts": "2025-03-01T09:00:00"} for k, v in consent.items()],
                      "flags": s.get("flags", "none"), "scenario": s["scen"], "source_records": f"CB-{2000 + n}, CRM-{300 + n}",
                      "synthetic": True})
    for i, (txt, src, gate, topic) in enumerate(s["facts"], 1):
        facts.append({"fact_id": f"{cid}-{i}", "customer": cid, "golden_id": gid, "text": txt.format(**vals), "source_system": src,
                      "source_ref": f"{src[:3].upper()}-{random.randint(1000, 9999)}", "as_of_days": random.randint(1, 60),
                      "consent_needed": gate, "topic": topic})
    if s["pri"]:
        triggers[cid] = {"priority": s["pri"], "signal": s["sig"].format(**vals), "need": s["facts"][0][2], "action": s["act"],
                         "fact": f"{cid}-1"}

json.dump({"customers": customers, "facts": facts, "triggers": triggers}, open("data/synthetic_customers.json", "w"), indent=1, ensure_ascii=False)
print(len(customers), "customers,", len(facts), "facts,", len(triggers), "triggers")
