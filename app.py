
# app.py  -  TradeTrust AI (web app version)  |  Synthetic demonstration only
import re, os, tempfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import streamlit as st

st.set_page_config(page_title="TradeTrust AI", page_icon="📊", layout="wide")

CFG = dict(asof=pd.Timestamp("2026-12-27"), w_on=0.50, w_col=0.30, w_del=0.20, delay_cap=60,
           band_low=80, band_mid=60, n_sim=5000, alpha=0.05, cost_ratio=0.80, horizon=150)
GREEN, AMBER, RED, BLUE, ORANGE = "#2e8b57", "#f5b21a", "#c73333", "#2666b3", "#e6801f"

# ------------------------------------------------------------------ loader
SYN = {
 "Buyer_ID": ["buyerid","buyerno","buyernumber","buyercode","customerid","customerno","custid","partyid","buyer","id"],
 "Buyer_Name": ["buyername","buyerbusiness","customername","customer","partyname","party","buyercompany","company"],
 "Buyer_GSTIN": ["buyergstin","gstin","gstno","gstnumber","customergstin","buyergst","gst"],
 "Seller_ID": ["sellerid","sellerno","sellercode","supplierid","vendorid","suppliercode","seller","supplier","vendor"],
 "Invoice_ID": ["invoiceid","invoiceno","invoicenumber","invno","invoice","billno"],
 "Invoice_Amount": ["invoiceamount","invoicevalue","amount","totalamount","billamount","invoiceamountrs","invoiceamountinr","value","total"],
 "Credit_Date": ["creditdate","invoicedate","saledate","billdate","issuedate","supplydate","date"],
 "Due_Date": ["duedate","paymentduedate","duedt","dueon"],
 "Payment_Date": ["paymentdate","paiddate","datepaid","receiveddate","paymentreceiveddate","actualpaymentdate","datereceived"],
 "Amount_Paid": ["amountpaid","paidamount","paymentamount","amountreceived","received","paid","amountpaidrs","amountpaidinr"],
 "Receipt_Uploaded": ["receiptuploaded","receipt","proofuploaded","receiptavailable","receiptstatus"]}

def _norm(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())

def _map_columns(cols):
    norm = {c: _norm(c) for c in cols}; mapping = {}; used = set()
    for std, names in SYN.items():
        for c, n in norm.items():
            if c not in used and n in names: mapping[std] = c; used.add(c); break
    for std, names in SYN.items():
        if std in mapping: continue
        for c, n in norm.items():
            if c not in used and n and any(len(k) >= 5 and (k in n) for k in names): mapping[std] = c; used.add(c); break
    return mapping

def _best_table(raw):
    best = (0, 0)
    for i in range(min(15, len(raw))):
        sc = len(_map_columns([str(x) for x in raw.iloc[i].dropna()]))
        if sc > best[0]: best = (sc, i)
    sc, i = best
    t = raw.iloc[i+1:].copy(); t.columns = [str(x) if pd.notna(x) else f"col{j}" for j, x in enumerate(raw.iloc[i])]
    return sc, t.dropna(how="all").reset_index(drop=True)

def _read_any(path):
    ext = path.lower().rsplit(".", 1)[-1]; tables = []
    if ext in ("xlsx", "xlsm", "xls", "ods"):
        for _, raw in pd.read_excel(path, sheet_name=None, header=None).items(): tables.append(_best_table(raw))
    elif ext in ("csv", "txt", "tsv"):
        tables.append(_best_table(pd.read_csv(path, header=None, sep=None, engine="python")))
    elif ext == "pdf":
        import pdfplumber
        rows = []
        with pdfplumber.open(path) as pdf:
            for pg in pdf.pages:
                for tb in pg.extract_tables(): rows += tb
        tables.append(_best_table(pd.DataFrame(rows)))
    elif ext == "docx":
        import docx
        for tb in docx.Document(path).tables:
            tables.append(_best_table(pd.DataFrame([[c.text for c in r.cells] for r in tb.rows])))
    else:
        raise ValueError(f"Unsupported file type .{ext}. Use Excel, CSV, PDF or DOCX.")
    tables = [t for t in tables if len(t[1])]
    if not tables: raise ValueError("No table found in the file.")
    return max(tables, key=lambda t: (t[0], len(t[1])))[1]

def _num(s): return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")

def _date(s):
    if pd.api.types.is_datetime64_any_dtype(s): return s
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.8 and num.dropna().between(20000, 80000).all():
        return pd.to_datetime(num, unit="D", origin="1899-12-30")
    s2 = s.astype(str).str.strip(); iso = s2.str.match(r"^\d{4}-\d{2}-\d{2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[iso] = pd.to_datetime(s2[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    out[~iso] = s2[~iso].apply(lambda v: pd.to_datetime(v, dayfirst=True, errors="coerce"))
    return out

def load_any(path):
    t = _read_any(path); m = _map_columns(list(t.columns))
    missing = [c for c in ("Buyer_ID", "Invoice_Amount", "Due_Date") if c not in m and not (c == "Buyer_ID" and "Buyer_Name" in m)]
    if missing: raise ValueError(f"Could not find required columns {missing}. Columns in file: {list(t.columns)}")
    d = pd.DataFrame({k: t[v] for k, v in m.items()})
    d["Invoice_Amount"] = _num(d["Invoice_Amount"]); d["Due_Date"] = _date(d["Due_Date"])
    d["Credit_Date"] = _date(d["Credit_Date"]) if "Credit_Date" in d else d["Due_Date"] - pd.Timedelta(days=30)
    d["Payment_Date"] = _date(d["Payment_Date"]) if "Payment_Date" in d else pd.NaT
    d["Amount_Paid"] = _num(d["Amount_Paid"]) if "Amount_Paid" in d else np.where(d["Payment_Date"].notna(), d["Invoice_Amount"], 0)
    d["Amount_Paid"] = d["Amount_Paid"].fillna(0)
    d = d.dropna(subset=["Invoice_Amount", "Due_Date"]).reset_index(drop=True)
    if "Buyer_ID" in d:
        raw_id = d["Buyer_ID"].astype(str).str.strip()
        def tidy(x):
            u = x.upper().replace(" ", "")
            if re.fullmatch(r"B\d+", u): return u
            if re.fullmatch(r"\d+(\.0+)?", u): return "B" + str(int(float(u)))
            return None
        ids = raw_id.map(tidy)
        if ids.notna().all():
            d["Buyer_ID"] = ids
            if "Buyer_Name" not in d: d["Buyer_Name"] = d["Buyer_ID"]
        else:
            if "Buyer_Name" not in d: d["Buyer_Name"] = raw_id
            codes = {n: f"B{i+1}" for i, n in enumerate(pd.unique(raw_id))}; d["Buyer_ID"] = raw_id.map(codes)
    else:
        codes = {n: f"B{i+1}" for i, n in enumerate(pd.unique(d["Buyer_Name"].astype(str)))}
        d["Buyer_ID"] = d["Buyer_Name"].astype(str).map(codes)
    d["Buyer_Name"] = d["Buyer_Name"].astype(str).str.strip()
    d["Buyer_GSTIN"] = d["Buyer_GSTIN"].astype(str).str.strip().str.upper() if "Buyer_GSTIN" in d else "NOT PROVIDED"
    d["Seller_ID"] = d["Seller_ID"].astype(str).str.strip() if "Seller_ID" in d else "S1"
    d["Invoice_ID"] = d["Invoice_ID"].astype(str) if "Invoice_ID" in d else [f"INV{i+1:03d}" for i in range(len(d))]
    if "Receipt_Uploaded" in d:
        d["Receipt_Uploaded"] = d["Receipt_Uploaded"].astype(str).str.strip().str.title().replace({"Y": "Yes", "True": "Yes", "N": "No", "False": "No"})
    else:
        d["Receipt_Uploaded"] = np.where(d["Payment_Date"].notna(), "Yes", "No")
    cols = ["Invoice_ID","Buyer_ID","Buyer_Name","Buyer_GSTIN","Seller_ID","Invoice_Amount","Credit_Date","Due_Date","Payment_Date","Amount_Paid","Receipt_Uploaded"]
    return d[cols], m

@st.cache_data(show_spinner="Reading file...")
def load_uploaded(name, data):
    ext = name.rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix="." + ext) as f:
        f.write(data); p = f.name
    try: return load_any(p)
    finally: os.unlink(p)

# ------------------------------------------------------------------ demo data (synthetic)
@st.cache_data
def make_demo():
    rng = np.random.default_rng(42); rows = []; k = 1
    arche = ["good","good","good","good","ok","ok","ok","slow","slow","slow","part","part","worse","bad","good","ok","slow","good","ok","bad"]
    names = ["Shree Paper Mart","Joshi Traders","Kaveri Textiles","Om Steel Works","Patel Packaging","Sai FMCG Distributors","Gupta Chemicals",
             "Mehta Auto Parts","Iyer Electronics","Rao Plastics","Singh Hardware","Nair Foods","Das Garments","Khan Cables","Bose Print House",
             "Reddy Agro","Jain Paper Co","Verma Tools","Kapoor Fabrics","Shah Polymers"]
    for i, a in enumerate(arche):
        n = int(rng.integers(10, 22)); sellers = rng.choice([f"S{j}" for j in range(1, 6)], size=int(rng.integers(2, 4)), replace=False)
        gst = f"27FAKE{i+1:04d}Z{i%9}Z5"
        for _ in range(n):
            terms = int(rng.choice([15, 30, 45])); cd = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 680)))
            amt = float(np.round(np.exp(rng.normal(12.2, .6)), -2)); dd = cd + pd.Timedelta(days=terms); pd_, paid = pd.NaT, 0.0
            p = {"good": (.93, 6, .0), "ok": (.68, 20, .03), "slow": (.35, 45, .08), "part": (.5, 30, .35), "worse": (.5, 40, .12), "bad": (.2, 90, .45)}[a]
            if a == "worse" and cd < pd.Timestamp("2025-12-01"): p = (.9, 5, .0)
            if rng.random() < p[2] and dd < CFG["asof"] - pd.Timedelta(days=30): pass
            else:
                late = 0 if rng.random() < p[0] else int(rng.integers(1, int(p[1]) + 1))
                pd_ = dd + pd.Timedelta(days=late - int(rng.integers(0, 3)) if late == 0 else late)
                paid = amt if rng.random() > (.5 if a == "part" else .05) else float(np.round(amt * rng.uniform(.6, .95), 2))
                if pd_ > CFG["asof"] or pd_ < cd: pd_, paid = pd.NaT, 0.0
            rows.append([f"INV{k:04d}", f"B{i+1}", names[i], gst, str(rng.choice(sellers)), amt, cd, dd, pd_, paid, "Yes" if (paid > 0 and rng.random() < .85) else "No"]); k += 1
    return pd.DataFrame(rows, columns=["Invoice_ID","Buyer_ID","Buyer_Name","Buyer_GSTIN","Seller_ID","Invoice_Amount","Credit_Date","Due_Date","Payment_Date","Amount_Paid","Receipt_Uploaded"])

# ------------------------------------------------------------------ scoring
def analyse(df, key):
    key = str(key).strip().upper().replace(" ", "")
    if key.isdigit(): key = "B" + str(int(key))
    b = df[(df.Buyer_ID.str.upper() == key) | (df.Buyer_GSTIN.str.upper() == key)].copy()
    if b.empty: raise ValueError(f"No buyer found for '{key}'.")
    has = b.Payment_Date.notna(); full = has & (b.Amount_Paid >= b.Invoice_Amount)
    on = full & (b.Payment_Date <= b.Due_Date); late = full & (b.Payment_Date > b.Due_Date)
    part = has & (b.Amount_Paid > 0) & (b.Amount_Paid < b.Invoice_Amount); unp = ~(on | late | part)
    b["Status"] = np.select([on, late, part], ["On-time", "Late", "Part-paid"], "Unpaid")
    ref = b.Payment_Date.fillna(CFG["asof"]); b["Delay_Days"] = (ref - b.Due_Date).dt.days.clip(lower=0); b.loc[on, "Delay_Days"] = 0
    non = ~on; avg_delay = b.loc[non, "Delay_Days"].mean() if non.any() else 0.0
    n = len(b); inv = b.Invoice_Amount.sum(); paid = b.Amount_Paid.sum(); on_rate = on.sum() / n; collect = paid / inv
    score = 100 * (CFG["w_on"]*on_rate + CFG["w_col"]*collect + CFG["w_del"]*max(0, 1 - avg_delay / CFG["delay_cap"]))
    band = "Low risk" if score >= CFG["band_low"] else "Review" if score >= CFG["band_mid"] else "High risk"
    valid = ~(unp & (b.Due_Date >= CFG["asof"]))
    if not valid.any(): valid = pd.Series(True, index=b.index)
    sim_delay = b.Delay_Days[valid].astype(float).to_numpy(copy=True); sim_delay[unp[valid].to_numpy()] = np.inf
    sim_frac = np.minimum(b.Amount_Paid[valid] / b.Invoice_Amount[valid], 1).to_numpy(copy=True)
    return dict(b=b, id=b.Buyer_ID.iloc[0], name=b.Buyer_Name.iloc[0], gstin=b.Buyer_GSTIN.iloc[0], n=n, inv=inv, paid=paid, out=inv-paid,
        on_rate=on_rate, collect=collect, avg_delay=avg_delay, max_delay=int(b.Delay_Days.max()), score=score, band=band,
        n_on=int(on.sum()), n_late=int(late.sum()), n_part=int(part.sum()), n_unp=int(unp.sum()),
        n_overdue=int((unp & (b.Due_Date < CFG["asof"])).sum()), receipts=100*(b.Receipt_Uploaded == "Yes").mean(),
        n_sellers=b.Seller_ID.nunique(), conf="High" if n >= 15 else "Medium" if n >= 10 else "Low (few invoices)",
        sim_delay=sim_delay, sim_frac=sim_frac)

@st.cache_data
def leaderboard(df):
    rows = []
    for bid in df.Buyer_ID.unique():
        r = analyse(df, bid)
        rows.append([r["id"], r["name"], r["n"], round(100*r["on_rate"], 1), round(r["avg_delay"], 1), round(r["out"]), round(r["score"], 1), r["band"]])
    return (pd.DataFrame(rows, columns=["Buyer ID","Name","Invoices","On-time %","Avg delay (days)","Outstanding (Rs.)","Score","Band"])
            .sort_values("Score", ascending=False).reset_index(drop=True))

# ------------------------------------------------------------------ simulation
def cash_matrix(pay_day, frac, amount, adv, inp, t):
    net_day = (inp["inflow"] - inp["outflow"]) / 30
    base = inp["cash0"] - CFG["cost_ratio"]*amount + net_day*t
    got = frac[:, None] * (t[None, :] >= pay_day[:, None])
    return base[None, :] + amount*adv + amount*(1-adv)*got

def simulate(r, inp):
    rng = np.random.default_rng(42); k = rng.integers(0, len(r["sim_delay"]), CFG["n_sim"])
    pay_day = inp["days"] + r["sim_delay"][k]; frac = r["sim_frac"][k]
    t = np.arange(0, int(inp["days"]) + CFG["horizon"] + 1)
    C0 = cash_matrix(pay_day, frac, inp["amount"], 0, inp, t); advs = np.arange(0, 1.01, 0.1)
    p_adv = np.array([(cash_matrix(pay_day, frac, inp["amount"], a, inp, t).min(1) < 0).mean() for a in advs])
    ok = np.where(p_adv <= CFG["alpha"])[0]; rec_adv = advs[ok[0]] if len(ok) else 1.0; limit = 0.0
    for m in np.arange(1, 0.05, -0.1):
        if (cash_matrix(pay_day, frac, inp["amount"]*m, 0, inp, t).min(1) < 0).mean() <= CFG["alpha"]: limit = inp["amount"]*m; break
    Crec = cash_matrix(pay_day, frac, inp["amount"], rec_adv, inp, t)
    fin = np.sort(pay_day[np.isfinite(pay_day)])
    p90 = fin[min(len(fin)-1, int(np.ceil(0.9*len(fin)))-1)] - inp["days"] if len(fin) else np.inf
    q = lambda C: np.percentile(C, [5, 50, 95], axis=0)
    return dict(t=t, pay_day=pay_day, p_short=(C0.min(1) < 0).mean(), p_nopay=(~np.isfinite(pay_day)).mean(), p_late=(pay_day > inp["days"]).mean(),
        p90=p90, exp_loss=(1-frac).mean()*inp["amount"], advs=advs, p_adv=p_adv, rec_adv=rec_adv, limit=limit, pct0=q(C0), pct_rec=q(Crec))

# ------------------------------------------------------------------ dashboard
lakh = lambda x: f"Rs.{x/1e5:,.2f} L"
L_NAMES = ["Rare", "Unlikely", "Possible", "Likely", "Almost certain"]; I_NAMES = ["Negligible", "Minor", "Moderate", "Major", "Severe"]
def likelihood_level(p): return 1 if p <= .10 else 2 if p <= .30 else 3 if p <= .50 else 4 if p <= .75 else 5
def impact_level(sale, inflow):
    x = sale / max(inflow, 1); return 1 if x < .05 else 2 if x < .15 else 3 if x < .30 else 4 if x < .60 else 5
def zone(sc): return ("LOW (green)", "#7bc47f") if sc <= 6 else ("MODERATE (yellow)", "#ffd84d") if sc <= 14 else ("HIGH (red)", "#e05252")

def draw_risk_matrix(ax, r, inp):
    L = likelihood_level(1 - r["on_rate"]); I = impact_level(inp["amount"], inp["inflow"]); sc = L * I
    for li in range(1, 6):
        for ii in range(1, 6):
            ax.add_patch(Rectangle((ii-.5, li-.5), 1, 1, fc=zone(li*ii)[1], ec="white", lw=2)); ax.text(ii, li, str(li*ii), ha="center", va="center", fontsize=10, color="#555")
    ax.plot(I, L, "o", ms=30, mfc="white", mec="black", mew=3, zorder=5); ax.text(I, L, r["id"], ha="center", va="center", fontsize=9, fontweight="bold", zorder=6)
    ax.set_xlim(.5, 5.5); ax.set_ylim(.5, 5.5); ax.set_xticks(range(1, 6)); ax.set_xticklabels(I_NAMES, fontsize=8); ax.set_yticks(range(1, 6)); ax.set_yticklabels(L_NAMES, fontsize=8)
    ax.set_xlabel(f"IMPACT: this sale = {100*inp['amount']/max(inp['inflow'],1):.0f}% of your monthly inflow", fontsize=9, fontweight="bold")
    ax.set_ylabel(f"LIKELIHOOD: {100*(1-r['on_rate']):.0f}% of invoices not paid in full on time", fontsize=9, fontweight="bold")
    ax.set_title(f"RISK MATRIX: score {sc} = Likelihood {L} x Impact {I}  ->  {zone(sc)[0]}", fontsize=11, fontweight="bold")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_aspect("equal", adjustable="box")

def seller_summary(r):
    b = r["b"].copy(); b["owed"] = (b.Invoice_Amount - b.Amount_Paid).clip(lower=0); b["age"] = (CFG["asof"] - b.Due_Date).dt.days; rows = []
    for sid, g in b.groupby("Seller_ID"):
        n = len(g); on = int((g.Status == "On-time").sum()); late = g[g.Status == "Late"]; part = int((g.Status == "Part-paid").sum()); unp = int((g.Status == "Unpaid").sum())
        od = g[(g.owed > 0) & (g.age > 0)]; owed = od.owed.sum(); oldest = int(od.age.max()) if len(od) else 0; bits = []
        if on == n: bits.append(f"paid all {n} invoice{'s' if n != 1 else ''} on time")
        else:
            bits.append(f"paid {on} of {n} on time")
            if len(late): bits.append(f"paid {len(late)} late (about {late.Delay_Days.mean():.0f} days late on average)")
        if part: bits.append(f"part-paid {part}")
        if len(od): bits.append(f"has NOT paid Rs.{owed/1e5:.2f} L across {len(od)} overdue invoice{'s' if len(od) != 1 else ''} (oldest {oldest} days overdue)")
        rows.append(dict(seller=sid, n=n, on=on, late=len(late), part=part, unpaid=unp, owed=owed, oldest=oldest, text=f"{sid}: " + "; ".join(bits) + "."))
    rows.sort(key=lambda d: (-d["owed"], d["seller"]))
    n_s = len(rows); clean = sum(1 for d in rows if d["owed"] == 0 and d["on"] == d["n"]); owing = sum(1 for d in rows if d["owed"] > 0)
    return f"{r['name']} ({r['id']}) owes money to {owing} of {n_s} sellers and has paid {clean} of {n_s} sellers fully on time.", rows

def dashboard(r, inp, s):
    b = r["b"].sort_values("Due_Date"); band_col = {"Low risk": GREEN, "Review": AMBER, "High risk": RED}[r["band"]]
    fig = plt.figure(figsize=(20, 21)); gs = GridSpec(5, 4, figure=fig, hspace=0.85, wspace=0.32, height_ratios=[1, 1, 1, 1.35, 1.15], top=0.93, bottom=0.065)
    fig.suptitle(f"TradeTrust AI  |  {r['name']} ({r['id']})  |  Score {r['score']:.1f}/100  ->  {r['band'].upper()}", fontsize=19, fontweight="bold", color=band_col, y=0.985)
    if r["n"] < 10:
        fig.text(0.5, 0.953, f"LOW DATA: only {r['n']} invoices on record. Do not rely only on this score.", ha="center", fontsize=14, fontweight="bold", color="#5c4a00",
                 bbox=dict(boxstyle="round,pad=0.5", fc="#fff3b0", ec="#e0a800", lw=2))
    ax = fig.add_subplot(gs[0, :2]); ax.axis("off")
    ax.text(0, 1, "\n".join([f"Buyer           : {r['name']} ({r['id']})", f"GSTIN           : {r['gstin']}",
        f"Invoices on file: {r['n']} from {r['n_sellers']} sellers (data confidence: {r['conf']})",
        f"Paid on time    : {r['n_on']}   Late: {r['n_late']}   Part-paid: {r['n_part']}   Unpaid: {r['n_unp']}",
        f"Average delay   : {r['avg_delay']:.0f} days (worst: {r['max_delay']} days)", f"Billed / Paid   : {lakh(r['inv'])} / {lakh(r['paid'])}",
        f"Still owed      : {lakh(r['out'])}   ({r['n_overdue']} overdue unpaid invoices)", f"Receipts uploaded: {r['receipts']:.0f}%"]), va="top", family="monospace", fontsize=11)
    ax.set_title("Buyer snapshot", fontweight="bold", loc="left", fontsize=13)
    ax = fig.add_subplot(gs[0, 2:]); d_score = max(0, 1 - r["avg_delay"] / CFG["delay_cap"])
    parts = [("Paid on time", 100*CFG["w_on"]*r["on_rate"], 100*CFG["w_on"]), ("Money collected", 100*CFG["w_col"]*r["collect"], 100*CFG["w_col"]), ("Short delays", 100*CFG["w_del"]*d_score, 100*CFG["w_del"])]
    for i, (nm, got, mx) in enumerate(parts):
        y = 3 - i; ax.barh(y, mx, color="#e6e6e6", height=.55); ax.barh(y, got, color=GREEN if got/mx >= .7 else AMBER if got/mx >= .4 else RED, height=.55)
        ax.text(-1, y, nm, ha="right", va="center", fontsize=11); ax.text(mx + 1, y, f"{got:.1f} / {mx:.0f}", va="center", fontsize=11, fontweight="bold")
    ax.barh(0, 100, color="#e6e6e6", height=.6); ax.barh(0, r["score"], color=band_col, height=.6)
    ax.axvline(60, ymin=0, ymax=.18, color="k", lw=1); ax.axvline(80, ymin=0, ymax=.18, color="k", lw=1)
    ax.text(-1, 0, "TOTAL SCORE", ha="right", va="center", fontsize=12, fontweight="bold"); ax.text(101, 0, f"{r['score']:.1f} / 100", va="center", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 100); ax.set_ylim(-.6, 3.6); ax.set_yticks([]); ax.set_xticks([0, 60, 80, 100]); ax.set_xticklabels(["0", "60 (review)", "80 (safe)", "100"], fontsize=9)
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    ax.set_title("How the score is built", fontweight="bold", fontsize=13)
    ax = fig.add_subplot(gs[1, :2]); owed = (b.Invoice_Amount - b.Amount_Paid).clip(lower=0); age = (CFG["asof"] - b.Due_Date).dt.days; mask = (owed > 0) & (age > 0)
    edges = [(1, 15, "1-15 days"), (16, 30, "16-30 days"), (31, 60, "31-60 days"), (61, 10**6, "Over 60 days")]; amts = []; cnts = []
    for lo_, hi_, _ in edges:
        mk = mask & (age >= lo_) & (age <= hi_); amts.append(owed[mk].sum()/1e5); cnts.append(int(mk.sum()))
    ax.bar([e[2] for e in edges], amts, color=[GREEN, AMBER, ORANGE, RED]); top = max(amts) if max(amts) > 0 else 1
    for i, (a_, c_) in enumerate(zip(amts, cnts)): ax.text(i, a_ + top*0.02, f"Rs.{a_:.2f} L\n{c_} invoice{'s' if c_ != 1 else ''}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, top*1.3)
    if not mask.any(): ax.text(0.5, 0.5, "Nothing overdue", transform=ax.transAxes, ha="center", fontsize=14, color=GREEN, fontweight="bold")
    ax.set_title("Money still owed, by how long it is overdue", fontweight="bold", fontsize=12); ax.set_ylabel("Rs. lakh still owed", fontsize=9)
    ax = fig.add_subplot(gs[1, 2:])
    m = b.groupby(b.Credit_Date.dt.to_period("M")).agg(inv=("Invoice_Amount", "sum"), paid=("Amount_Paid", "sum"), n=("Invoice_Amount", "size"))
    x = np.arange(len(m)); ax.bar(x, m.paid/1e5, color=GREEN, label="Paid"); ax.bar(x, (m.inv-m.paid)/1e5, bottom=m.paid/1e5, color=RED, label="Still owed")
    labels = [p.strftime("%b-%Y") for p in m.index]; step = 1 if len(labels) <= 12 else 2
    ax.set_xticks(x[::step]); ax.set_xticklabels(labels[::step], rotation=60, fontsize=8)
    for i, (tot, cnt) in enumerate(zip(m.inv/1e5, m.n)): ax.text(i, tot, f"{cnt} inv", ha="center", va="bottom", fontsize=8, color="#444")
    ax.legend(fontsize=8); ax.set_title("Credit sales by month (Rs. lakh, number of invoices on top)", fontweight="bold", fontsize=12)
    ax = fig.add_subplot(gs[2, :2]); head, srows = seller_summary(r); ys = np.arange(len(srows))[::-1]
    for y, d in zip(ys, srows):
        left = 0
        for key, colr, lab in [("on", GREEN, "Paid on time"), ("late", AMBER, "Paid late"), ("part", ORANGE, "Part-paid"), ("unpaid", RED, "Unpaid")]:
            ax.barh(y, d[key], left=left, color=colr, height=.6, label=lab if y == ys[0] else None)
            if d[key] > 0: ax.text(left + d[key]/2, y, str(d[key]), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
            left += d[key]
        ax.text(left + .15, y, f"owes Rs.{d['owed']/1e5:.2f} L" if d["owed"] > 0 else "all clear", va="center", fontsize=10, fontweight="bold", color=RED if d["owed"] > 0 else GREEN)
    ax.set_yticks(ys); ax.set_yticklabels([d["seller"] for d in srows], fontsize=10); ax.set_xlim(0, max(d["n"] for d in srows) * 1.45); ax.set_xlabel("Number of invoices", fontsize=9)
    ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False); ax.set_title("Payment record with each seller\n", fontweight="bold", fontsize=12)
    ax.text(0, -0.36, head, transform=ax.transAxes, fontsize=10, fontweight="bold", color="#333")
    ax = fig.add_subplot(gs[2, 2]); fin = s["pay_day"][np.isfinite(s["pay_day"])]
    ax.hist(fin if len(fin) else [inp["days"]], bins=30, color=BLUE, edgecolor="w"); ax.axvline(inp["days"], color="k", ls="--")
    ax.set_title(f"When will you be paid? (never paid: {100*s['p_nopay']:.0f}%)", fontweight="bold", fontsize=12)
    ax.set_xlabel(f"Day money arrives (dashed = promised day {int(inp['days'])})", fontsize=9); ax.set_ylabel("Simulations", fontsize=9)
    ax = fig.add_subplot(gs[2, 3]); ax.plot(s["advs"]*100, s["p_adv"]*100, "-o", color=BLUE); ax.axhline(CFG["alpha"]*100, color="r", ls="--")
    ax.text(100, CFG["alpha"]*100 + 3, "5% = acceptable risk", color="r", ha="right", fontsize=8); ax.set_ylim(0, 100)
    ax.set_xlabel("Advance you take (% of sale)", fontsize=9); ax.set_ylabel("Chance you run out of cash (%)", fontsize=9); ax.set_title("How much advance keeps you safe?", fontweight="bold", fontsize=12)
    ax = fig.add_subplot(gs[3, :2]); draw_risk_matrix(ax, r, inp)
    ax = fig.add_subplot(gs[3, 2:]); ax.axis("off")
    if r["band"] == "Low risk" and s["p_short"] <= CFG["alpha"]: verdict = "APPROVE credit as proposed"
    elif r["band"] == "Low risk": verdict = f"APPROVE WITH CAUTION: take about {100*s['rec_adv']:.0f}% advance"
    elif r["band"] == "Review": verdict = f"REVIEW: ask for at least {100*max(s['rec_adv'], 0.10):.0f}% advance or a lower limit"
    else: verdict = f"HIGH RISK: ask for at least {100*max(s['rec_adv'], 0.30):.0f}% advance, a guarantee, or decline"
    ax.text(0.03, 0.95, "\n".join([f"Proposed sale: {lakh(inp['amount'])} on {int(inp['days'])}-day credit", "",
        f"Chance of late payment: {100*s['p_late']:.0f}%", f"Worst-case delay (9 out of 10 times): {s['p90']:.0f} days",
        f"Chance you run out of cash (no advance): {100*s['p_short']:.1f}%", f"Money you may not collect: {lakh(s['exp_loss'])}",
        f"Safe credit limit: {lakh(s['limit'])}", f"Advance that keeps you safe: {100*s['rec_adv']:.0f}%", "", f"DECISION: {verdict}", "", "Decision support only. Synthetic data."]),
        va="top", fontsize=12, family="monospace")
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=band_col, lw=5, transform=ax.transAxes)); ax.set_title("Credit decision", fontweight="bold", fontsize=13)
    ax = fig.add_subplot(gs[4, :]); t = s["t"]
    hi = max(s["pct0"][2].max(), s["pct_rec"][2].max())/1e5; lo = min(s["pct0"][0].min(), s["pct_rec"][0].min())/1e5
    pad = max(abs(hi), abs(lo), 1)*.1; ymin = min(lo - pad, -0.10*max(hi - lo, 1))
    ax.axhspan(0, hi + pad, color=GREEN, alpha=.06); ax.axhspan(ymin, 0, color=RED, alpha=.08)
    ax.fill_between(t, s["pct0"][0]/1e5, s["pct0"][2]/1e5, color=RED, alpha=.15)
    ax.plot(t, s["pct0"][1]/1e5, color=RED, lw=2.5, label="Expected cash with no advance (shaded = possible range)")
    ax.plot(t, s["pct_rec"][1]/1e5, color=GREEN, lw=2.5, label=f"Expected cash with {100*s['rec_adv']:.0f}% advance"); ax.axhline(0, color="k", ls="--", lw=1.5)
    ax.annotate("Rs. 0 (cash runs out below this line)", xy=(t[-1], 0), xytext=(-10, 6), textcoords="offset points", ha="right", va="bottom", fontsize=10, fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=.85, pad=1.5))
    ax.text(t[-1], hi + pad*.4, "SAFE ZONE  ", color=GREEN, ha="right", va="top", fontsize=12, fontweight="bold"); ax.axvline(inp["days"], color="k", ls=":", lw=1.5)
    ax.text(inp["days"], hi + pad*.4, f" Payment due (Day {int(inp['days'])})", va="top", fontsize=10, fontweight="bold"); ax.set_xlim(0, t[-1]); ax.set_ylim(ymin, hi + pad)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"Rs.{v:,.1f} L")); ax.set_title("Your cash balance after this credit sale", fontweight="bold", fontsize=13)
    ax.set_xlabel("Days after you deliver the goods", fontsize=10); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=10, frameon=False)
    fig.text(0.5, 0.012, "Synthetic demonstration data - not real buyers or sellers", ha="center", fontsize=11, color="#666", style="italic")
    return fig

def invoice_table(r):
    t = r["b"].sort_values("Due_Date").copy()
    t["Balance Due"] = (t.Invoice_Amount - t.Amount_Paid).clip(lower=0)
    t["Days Late When Paid"] = np.where(t.Payment_Date.notna(), t.Delay_Days, np.nan)
    t["Balance Overdue (days)"] = np.where((t["Balance Due"] > 0) & (CFG["asof"] > t.Due_Date), (CFG["asof"] - t.Due_Date).dt.days, np.nan)
    tbl = t[["Invoice_ID","Seller_ID","Invoice_Amount","Credit_Date","Due_Date","Payment_Date","Amount_Paid","Balance Due","Days Late When Paid","Balance Overdue (days)","Receipt_Uploaded","Status"]]
    tbl = tbl.rename(columns={"Invoice_ID":"Invoice","Seller_ID":"Seller","Invoice_Amount":"Invoice Amount","Credit_Date":"Credit Date","Due_Date":"Due Date","Payment_Date":"Paid On","Amount_Paid":"Amount Paid","Receipt_Uploaded":"Receipt"})
    day = lambda d: d.strftime("%d-%b-%Y") if pd.notna(d) else "-"; rs = lambda v: f"Rs. {v:,.0f}"
    fmt = {"Invoice Amount": rs, "Amount Paid": rs, "Balance Due": lambda v: rs(v) if v > 0 else "-", "Credit Date": day, "Due Date": day,
           "Paid On": lambda d: d.strftime("%d-%b-%Y") if pd.notna(d) else "Unpaid",
           "Days Late When Paid": lambda v: "-" if pd.isna(v) else f"{int(v)}", "Balance Overdue (days)": lambda v: "-" if pd.isna(v) else f"{int(v)}"}
    colr = lambda v: {"On-time": "background-color:#c8e6c9", "Late": "background-color:#fff3b0", "Part-paid": "background-color:#ffd9a8", "Unpaid": "background-color:#f4b6b6"}.get(v, "")
    return tbl.style.format(fmt).map(colr, subset=["Status"])

# ------------------------------------------------------------------ interface
st.title("TradeTrust AI")
st.caption("Buyer payment-reliability check for MSMEs. Prototype on synthetic data - not a credit rating and not real buyer history.")

with st.sidebar:
    st.header("1. Choose data")
    up = st.file_uploader("Upload invoice file (Excel, CSV, PDF or Word)", type=["xlsx", "xls", "csv", "pdf", "docx"])
    use_demo = st.checkbox("Or use built-in synthetic demo data", value=up is None)
    with st.expander("Optional: your own sale and cash details"):
        amount = st.number_input("Sale amount (Rs.)", value=300000, step=10000)
        days = st.number_input("Credit days", value=45, step=5)
        cash0 = st.number_input("Your cash now (Rs.)", value=500000, step=10000)
        inflow = st.number_input("Monthly cash in (Rs.)", value=1500000, step=50000)
        outflow = st.number_input("Monthly cash out (Rs.)", value=1400000, step=50000)
        st.caption("If you skip this, example defaults are used, so the cash-flow outputs are illustrations, not your actual risk.")

df = None
if up is not None:
    try:
        df, mapping = load_uploaded(up.name, up.getvalue())
        with st.sidebar.expander("Column mapping used"): st.write(mapping)
    except Exception as e:
        st.error(str(e))
elif use_demo:
    df = make_demo()

if df is None:
    st.info("Upload a file or tick the demo-data box in the sidebar.")
    st.stop()

nums = df.Buyer_ID.str.extract(r"(\d+)")[0].astype(int)
st.success(f"{len(df)} invoices | {df.Buyer_ID.nunique()} buyers | {df.Seller_ID.nunique()} sellers  (buyer IDs B{nums.min()} to B{nums.max()})")

c1, c2 = st.columns([1, 3])
buyer = c1.text_input("Buyer ID", placeholder="e.g. B10 or 10")
tab1, tab2 = st.tabs(["Check a buyer", "All buyers"])
with tab2:
    st.dataframe(leaderboard(df), hide_index=True, use_container_width=True)
with tab1:
    if buyer.strip():
        try:
            r = analyse(df, buyer)
            inp = dict(amount=float(amount), days=float(days), cash0=float(cash0), inflow=float(inflow), outflow=float(outflow))
            light = {"Low risk": "GREEN - reliable", "Review": "AMBER - review before credit", "High risk": "RED - high risk"}[r["band"]]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("TradeTrust score", f"{r['score']:.1f} / 100"); m2.metric("Band", light)
            m3.metric("On-time rate", f"{100*r['on_rate']:.0f}%"); m4.metric("Still owed", lakh(r["out"]))
            if r["n"] < 10: st.warning(f"LOW DATA: only {r['n']} invoices on record. Do not rely only on this score.")
            s = simulate(r, inp)
            fig = dashboard(r, inp, s); st.pyplot(fig, use_container_width=True); plt.close(fig)
            head, srows = seller_summary(r)
            st.subheader("Payment record with each seller"); st.write(head)
            for d in srows: st.write(("🔴 " if d["owed"] > 0 else "🟢 " if d["on"] == d["n"] else "🟠 ") + d["text"])
            st.subheader("All uploaded invoices")
            st.dataframe(invoice_table(r), hide_index=True, use_container_width=True)
            st.caption("Days Late When Paid = lateness on the day money arrived. Balance Overdue = age of the unpaid balance as of 27-Dec-2026.")
        except ValueError as e:
            st.error(str(e))
    else:
        st.info("Type a Buyer ID to see the report.")
