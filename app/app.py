"""
Trimming the Genome: demo app (course prototype, not a medical device).
Run:  streamlit run app.py
Flow: upload -> validity checks -> run -> figures -> live processing -> detailed views.
"""
import time, json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Trimming the Genome", page_icon="🧬", layout="wide")
st.markdown("""
<style>
.stApp{background:#F4F7FB;color:#1E293B}
.hero{background:linear-gradient(135deg,#FFFFFF,#EAF2FF);border:1px solid #D6E2F5;border-radius:16px;padding:1.6rem 2rem;margin-bottom:1.2rem;box-shadow:0 6px 18px rgba(30,58,138,.06)}
.hero h1{margin:0;color:#1E3A8A;font-size:2.1rem;letter-spacing:-.02em}
.hero p{margin:.3rem 0 0;color:#475569}
.stepno{display:inline-block;background:#1D4ED8;color:#fff;border-radius:999px;padding:.1rem .7rem;font-weight:700;margin-right:.5rem}
.chk{background:#fff;border:1px solid #E2E8F0;border-left:5px solid #94A3B8;border-radius:10px;padding:.65rem 1rem;margin:.4rem 0}
.chk.ok{border-left-color:#10B981}.chk.warn{border-left-color:#F59E0B}.chk.bad{border-left-color:#EF4444}
.log{font-family:Consolas,monospace;background:#fff;border:1px solid #CBD5E1;border-radius:12px;padding:1rem 1.2rem;line-height:1.7;font-size:.9rem;max-height:330px;overflow:auto}
.card{background:#fff;border:1px solid #E2E8F0;border-radius:14px;padding:1.3rem 1.5rem;margin-top:.8rem;box-shadow:0 3px 10px rgba(0,0,0,.03)}
.res{background:#FEF2F2;color:#991B1B;border:2px solid #F87171;border-radius:30px;padding:.7rem 1.5rem;font-weight:800;font-size:1.35rem;display:inline-block}
.sus{background:#ECFDF5;color:#065F46;border:2px solid #34D399;border-radius:30px;padding:.7rem 1.5rem;font-weight:800;font-size:1.35rem;display:inline-block}
.note{background:#FFFBEB;border:1px solid #FDE68A;border-radius:10px;padding:.7rem 1rem;color:#78350F;font-size:.92rem}
.stApp,.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5{color:#1E293B}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] *{color:#1E3A8A !important}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *{color:#475569 !important}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:#64748B !important}
.stButton>button,.stDownloadButton>button{background:#FFFFFF;color:#1E3A8A;border:1.5px solid #93C5FD;border-radius:10px}
.stButton>button p,.stDownloadButton>button p{color:inherit !important}
.stButton>button[kind="primary"]{background:#1D4ED8;color:#FFFFFF;border:none}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#1D4ED8;color:#1D4ED8}
.stButton>button[kind="primary"]:hover{background:#1E40AF;color:#FFFFFF}
[data-testid="stSidebar"]{background:#FFFFFF}
[data-testid="stSidebar"] *{color:#1E293B}
[data-testid="stFileUploader"] section{background:#FFFFFF;border:1.5px dashed #93C5FD}
[data-testid="stFileUploader"] section *{color:#1E293B !important}
[data-testid="stFileUploader"] section button{background:#1D4ED8 !important;border:none !important;border-radius:10px !important;opacity:1 !important}
[data-testid="stFileUploader"] section button,[data-testid="stFileUploader"] section button *{color:#FFFFFF !important;fill:#FFFFFF !important}
[data-testid="stFileUploader"] section button:hover{background:#1E40AF !important}
[data-testid="stFileUploaderFile"] *,[data-testid="stFileUploaderFileName"]{color:#1E293B !important}
[data-testid="stHeader"]{background:transparent}
</style>""", unsafe_allow_html=True)

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parent if (HERE.parent / "data" / "processed").exists() else HERE
RESULTS = ROOT / "results" / "trimming_results.json"

@st.cache_data
def load_results():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else None
R = load_results()

# Numbers copied from the Phase 2 outputs. Verify them against your notebooks before presenting.
MODEL = {"intercept": -3.789, "w": np.array([3.1471, 3.0189, 2.9721])}   # parC S80I, gyrA D87N, gyrA S83L
STAGES = [("Raw variant-allele columns", 166538), ("Frequency filter (MAF >= 1%)", 15896),
          ("Merge identical columns", 15346), ("Selection (chi-squared / L1)", 3)]
BENCH = pd.DataFrame([
    ["L1 Logistic Regression", "15,346", .9808, .8743, .9245, .9775, .9491],
    ["Random Forest (balanced)", "15,346", 1.0, .0457, .0874, .9689, .9125],
    ["XGBoost (hist)", "15,346", .9730, .8229, .8916, .9787, .9602],
    ["Minimal 3-feature (L1)", "3", .9750, .8914, .9313, .9778, .9367]],
    columns=["Model", "Features", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]).set_index("Model")

def parse_fasta(txt):
    recs, h, seq = [], "", []
    for ln in txt.strip().splitlines():
        ln = ln.strip()
        if not ln: continue
        if ln.startswith(">"):
            if h: recs.append((h, "".join(seq)))
            h, seq = ln[1:], []
        else: seq.append(ln.upper())
    if h: recs.append((h, "".join(seq)))
    return recs

def scan_sites(recs):
    """Reads the base at fixed reference positions of the gyrA / parC records (prototype logic)."""
    g = p = None
    for h, s in recs:
        hl = h.lower()
        if g is None and ("gyra" in hl or "04343" in hl or len(s) >= 2000): g = s
        elif p is None and ("parc" in hl or "01124" in hl or len(s) >= 1800): p = s
    out = {"gyrA_found": g is not None, "parC_found": p is not None, "s83l": False, "d87n": False, "s80i": False}
    if g and len(g) >= 265:
        out["s83l"] = g[247] == "T" or "TTG" in g[245:250]
        out["d87n"] = g[258] == "A" or "AAC" in g[257:262]
    if p and len(p) >= 245:
        out["s80i"] = p[238] == "T" or "ATC" in p[236:241]
    return out

def fig_funnel(upto=None):
    full = R["stages"] if R and "stages" in R else [{"name": n, "kept": k} for n, k in STAGES]
    n = len(full); mx = max(x["kept"] for x in full); shown = full if upto is None else full[:upto]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.set_yticks(range(n)); ax.set_yticklabels([x["name"] for x in full][::-1])
    for i, x in enumerate(shown):
        y = n - 1 - i; v = max(x["kept"], 1)
        ax.barh(y, v, color="#3B82F6"); ax.text(v * 1.1, y, f"{v:,}", va="center", fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(1, mx * 12); ax.set_ylim(-.6, n - .4)
    ax.set_xlabel("Features kept (log scale)"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); return fig

def fig_sweep(upto=None):
    if not (R and R.get("sweep")): return None
    df = pd.DataFrame(R["sweep"]); ks = sorted(df["k"].unique(), reverse=True)
    show = ks if upto is None else ks[:upto]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for m, g in df[df["k"].isin(show)].groupby("model"):
        g = g.sort_values("k"); ax.plot(g["k"], g["pr_auc"], marker="o", label=m)
    ax.set_xscale("log"); ax.set_xlim(min(ks) * .8, max(ks) * 1.3); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of features (log scale)"); ax.set_ylabel("PR-AUC")
    if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); return fig

S = st.session_state
for k, v in {"fh": None, "ok": False, "recs": [], "done": False, "res": None, "view": "call", "figs": None}.items():
    S.setdefault(k, v)

with st.sidebar:
    st.title("🧬 Trimming the Genome")
    st.markdown("**(Semester 7)  \n**Target:** ciprofloxacin, *E. coli*  \n"
                "**Features:** 166,538 → **3**  \n**PR-AUC:** 0.9367 (97.55% of the best full-feature model, XGBoost)")
    st.divider()
    st.markdown("<div class='note'><b>Research prototype.</b> It reads fixed positions in reference-coordinate "
                "<i>gyrA</i>/<i>parC</i> records. It is not a general genome analyser and not a medical device.</div>",
                unsafe_allow_html=True)

st.markdown("""<div class="hero"><h1>Trimming the Genome</h1>
<p>Predicting ciprofloxacin resistance in <i>Escherichia coli</i> from three DNA markers instead of 166,538 variants</p></div>""",
            unsafe_allow_html=True)

st.markdown("<span class='stepno'>1</span> **Upload a bacterial DNA file**", unsafe_allow_html=True)
up = st.file_uploader("FASTA file (.fasta, .fa, .fna, .txt)", type=["fasta", "fa", "fna", "txt"], label_visibility="collapsed")

if up is None:
    S.update(fh=None, ok=False, done=False, res=None, figs=None)
    st.info("Upload a DNA file from your computer to begin.")
    st.stop()

raw = up.getvalue(); fh = hash(raw); text = raw.decode("utf-8", errors="replace")
if S["fh"] != fh:
    S.update(fh=fh, ok=False, done=False, res=None, figs=None, view="call")
    st.markdown("---"); st.markdown("<span class='stepno'>2</span> **Pre-flight validity checks**", unsafe_allow_html=True)
    st.caption("Checking whether this file can be admitted to the system. Delays are added for presentation pacing.")
    box = st.empty(); rows = []
    def show(icon, cls, name, msg):
        rows.append(f"<div class='chk {cls}'><b>{icon} {name}:</b> {msg}</div>")
        box.markdown("".join(rows), unsafe_allow_html=True); time.sleep(0.8)
    recs = parse_fasta(text)
    if not recs:
        show("❌", "bad", "Header structure", "no FASTA header (a line starting with '>') was found."); st.stop()
    show("✅", "ok", "Header structure", f"valid FASTA with {len(recs)} record(s).")
    bases = "".join(s for _, s in recs); bad = set(bases) - set("ACGTNRYKMSWBDHV")
    if bad: show("❌", "bad", "Nucleotide alphabet", f"unexpected characters: {sorted(bad)}"); st.stop()
    show("✅", "ok", "Nucleotide alphabet", "only valid IUPAC nucleotide codes.")
    short = min(len(s) for _, s in recs)
    if short < 50: show("❌", "bad", "Sequence length", f"a record is only {short} bp (minimum 50)."); st.stop()
    show("✅", "ok", "Sequence length", f"{len(bases):,} bp in total; the shortest record is {short:,} bp.")
    gc = 100 * (bases.count("G") + bases.count("C")) / max(len(bases), 1)
    if gc < 25 or gc > 75: show("⚠️", "warn", "GC content", f"{gc:.1f}% is far from the usual ~50% for E. coli.")
    else: show("✅", "ok", "GC content", f"{gc:.1f}%, in the normal range for E. coli.")
    sites = scan_sites(recs)
    if not (sites["gyrA_found"] or sites["parC_found"]):
        show("❌", "bad", "Target loci", "no gyrA or parC record found (headers should contain 'gyrA'/'04343' or 'parC'/'01124')."); st.stop()
    show("✅", "ok", "Target loci", f"gyrA record: {'found' if sites['gyrA_found'] else 'missing'}; parC record: {'found' if sites['parC_found'] else 'missing'}.")
    show("🛡️", "ok", "Admission", "file approved for analysis.")
    S.update(ok=True, recs=recs, bp=len(bases), gc=gc, sites=sites)

if not S["ok"]:
    st.stop()

st.success(f"File **{up.name}** approved.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("File", up.name); c2.metric("Records", len(S["recs"])); c3.metric("Length", f"{S['bp']:,} bp"); c4.metric("GC", f"{S['gc']:.1f}%")
st.markdown("---"); st.markdown("<span class='stepno'>3</span> **Run the analysis**", unsafe_allow_html=True)
go = st.button("▶ Generate Analysis and run live analysis", type="primary", use_container_width=True)

if go and not S["done"]:
    t0 = time.perf_counter()
    st.markdown("#### Checking Validity")
    st.caption("Charts are drawn step by step from the recorded Phase 2 results.")
    ca, cb = st.columns(2); pa, pbx = ca.empty(), cb.empty(); cap = st.empty()
    n_st = len(R["stages"]) if R and "stages" in R else len(STAGES)
    for i in range(1, n_st + 1):
        cap.markdown(f"Trimming funnel: stage {i} of {n_st}")
        fg = fig_funnel(i); pa.pyplot(fg); plt.close(fg); time.sleep(1.5)
    ks_n = len({r["k"] for r in R["sweep"]}) if R and R.get("sweep") else 0
    for i in range(1, ks_n + 1):
        cap.markdown(f"Performance sweep: {i} of {ks_n} feature-set sizes")
        fg = fig_sweep(i); pbx.pyplot(fg); plt.close(fg); time.sleep(1.0)
    if not ks_n: pbx.info("No sweep data found. Put trimming_results.json in the results folder to show this chart.")
    cap.markdown("✅ Validity complete"); S["figs"] = (fig_funnel(), fig_sweep()); time.sleep(1.3)

    st.markdown("#### Live processing")
    bar = st.progress(0); ph = st.empty(); lg = []
    def log(m, p, d=1.8):
        lg.append(m); ph.markdown("<div class='log'>" + "<br>".join(lg) + "</div>", unsafe_allow_html=True)
        bar.progress(p); time.sleep(d)
    sites = S["sites"]
    log(f"📂 Read {len(S['recs'])} record(s), {S['bp']:,} bp from <b>{up.name}</b>", 15)
    log("🧬 Located target records: gyrA " + ("✔" if sites["gyrA_found"] else "✘") + " | parC " + ("✔" if sites["parC_found"] else "✘"), 35)
    log("✂️ Trimming to the 3 selected markers (selection was done earlier, in training; here we read those 3 sites)", 55)
    log(f"🔬 parC pos 239 (Ser80Ile): {'<b>mutation present</b>' if sites['s80i'] else 'wild-type'}", 70, 1.6)
    log(f"🔬 gyrA pos 259 (Asp87Asn): {'<b>mutation present</b>' if sites['d87n'] else 'wild-type'}", 82, 1.6)
    log(f"🔬 gyrA pos 248 (Ser83Leu): {'<b>mutation present</b>' if sites['s83l'] else 'wild-type'}", 92, 1.6)
    x = np.array([sites["s80i"], sites["d87n"], sites["s83l"]], dtype=int)
    lo = MODEL["intercept"] + float(x @ MODEL["w"]); pr = 1 / (1 + np.exp(-lo))
    log(f"🎯 Applied stored 3-feature logistic model: log-odds {lo:+.2f}, probability {pr*100:.1f}%", 100, 1.3)
    S["res"] = {**sites, "x": x, "lo": lo, "pr": pr, "res": bool(pr >= .5), "secs": time.perf_counter() - t0}
    S["done"] = True; S["reveal"] = True; st.rerun()

res = S["res"]
if not (S["done"] and res):
    st.stop()

st.markdown("---"); st.markdown("<span class='stepno'>4</span> **Explore the results**", unsafe_allow_html=True)
labels = [("call", "🔬 Diagnostic call"), ("funnel", "📉 Trimming funnel"), ("codons", "🧬 Codon inspection"), ("bench", "📊 Model benchmarks")]
for col, (key, lab) in zip(st.columns(4), labels):
    if col.button(lab, use_container_width=True, type="primary" if S["view"] == key else "secondary"):
        S["view"] = key; st.rerun()

v = S["view"]
if v == "call":
    if S.get('reveal'):
        with st.spinner('Preparing the diagnostic summary...'): time.sleep(2.2)
    a, b, c = st.columns([1.5, 1, 1.3])
    with a:
        st.markdown("##### Model call")
        st.markdown(f"<div class='{'res' if res['res'] else 'sus'}'>{'CIPROFLOXACIN RESISTANT' if res['res'] else 'CIPROFLOXACIN SUSCEPTIBLE'}</div>", unsafe_allow_html=True)
        st.caption("L1 logistic regression on 3 markers. A model prediction, not a lab result.")
    with b:
        st.markdown("##### Resistance probability"); st.metric("Probability", f"{res['pr']*100:.1f}%", f"{res['lo']:+.2f} log-odds")
        pbar = st.progress(0)
        if S.get("reveal"):
            time.sleep(1.0)
            for i in range(0, 101, 4):
                pbar.progress(min(i / 100, float(res["pr"]))); time.sleep(0.06)
        pbar.progress(float(res["pr"]))
    with c:
        if S.get("reveal"): time.sleep(1.2)
        st.markdown("##### Mutations found"); n = int(res["x"].sum())
        if n >= 2: st.error(f"{n}/3 markers present. Matches the pattern seen in high-level resistance.")
        elif n == 1: st.warning("1/3 markers present. A single marker was often a borderline case in the Arcadia analysis.")
        else: st.success("0/3 markers present. Wild-type at all three sites.")
    rep = f"""CIPROFLOXACIN RESISTANCE MODEL REPORT (research prototype, not a medical device)
File: {up.name} | Length: {S['bp']:,} bp | GC: {S['gc']:.1f}%
Call: {'RESISTANT' if res['res'] else 'SUSCEPTIBLE'} | Probability: {res['pr']*100:.2f}% | Log-odds: {res['lo']:+.4f}
parC Ser80Ile: {'present' if res['s80i'] else 'wild-type'}
gyrA Asp87Asn: {'present' if res['d87n'] else 'wild-type'}
gyrA Ser83Leu: {'present' if res['s83l'] else 'wild-type'}
Run time including demo pacing: {res['secs']:.1f} s
"""
    st.download_button("📄 Download report (.txt)", rep, f"report_{up.name}.txt", "text/plain")
    S["reveal"] = False
elif v == "funnel":
    st.markdown("#### How 166,538 variants became 3")
    st.dataframe(pd.DataFrame([{"Stage": n, "Features kept": f"{k:,}"} for n, k in STAGES]), hide_index=True, use_container_width=True)
    if S["figs"]:
        ca, cb = st.columns(2); ca.pyplot(S["figs"][0])
        if S["figs"][1] is not None: cb.pyplot(S["figs"][1])
    st.caption("Trimming cost a small amount of accuracy: PR-AUC 0.9602 (XGBoost, all features) vs 0.9367 (3 features).")
elif v == "codons":
    rows = [("parC", "LMHECDEF_01124:239", "p.Ser80Ile", "AGC (Ser)", "ATC (Ile)", res["s80i"], "93.2% vs 0.5%"),
            ("gyrA", "LMHECDEF_04343:259", "p.Asp87Asn", "GAC (Asp)", "AAC (Asn)", res["d87n"], "92.0% vs 0.6%"),
            ("gyrA", "LMHECDEF_04343:248", "p.Ser83Leu", "TCG (Ser)", "TTG (Leu)", res["s83l"], "97.9% vs 6.3%")]
    st.dataframe(pd.DataFrame([{"Gene": g, "Locus": l, "Change": c, "Wild-type": w, "This isolate": (m if on else w),
                                "Status": "CARRIER" if on else "wild-type", "In resistant vs susceptible strains": e}
                               for g, l, c, w, m, on, e in rows]), hide_index=True, use_container_width=True)
else:
    st.markdown("#### Held-out test strains (lineage-aware split)")
    st.dataframe(BENCH, use_container_width=True)
    st.markdown("<div class='note'>Random Forest shows recall 0.0457 but ROC-AUC 0.9689, so it ranks strains well and most likely "
                "suffers from an untuned 0.5 cutoff. It should not be read as proof that more features hurt.</div>", unsafe_allow_html=True)