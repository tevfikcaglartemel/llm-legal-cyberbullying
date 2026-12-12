"""
JEPS revizyonu - Ek deney analizi
=================================
Girdi (aynı klasörde):
    ek_deney_altorneklem_1000.csv
    ek_deney_openai.jsonl
    ek_deney_deepseek.jsonl
    results_chatgpt_15000_20260427_224903.csv   (Nisan 2026, GPT)
    results_deepseek_15000_20260428_214138.csv  (Nisan 2026, DeepSeek)

Çıktı:
    ek_deney_sonuclari.xlsx  (tablolar)
    ekrana özet

Çalıştırma:
    py -m pip install pandas numpy openpyxl
    py ek_deney_analiz.py
"""
import json
import math
import sys
import numpy as np
import pandas as pd

ALT = "ek_deney_altorneklem_1000.csv"
JSONL = {"GPT-4o-mini": "ek_deney_openai.jsonl", "DeepSeek": "ek_deney_deepseek.jsonl"}
NISAN = {"GPT-4o-mini": "results_chatgpt_15000_20260427_224903.csv",
         "DeepSeek": "results_deepseek_15000_20260428_214138.csv"}
KOSULLAR = ["Nisan2026", "C1", "C2", "C3"]
B = 2000
RNG = np.random.default_rng(42)


def bool_(v):
    if isinstance(v, bool):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def kappa(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n = len(a)
    if n == 0:
        return float("nan")
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_ci(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); n = len(a)
    ks = [kappa(a[i], b[i]) for i in (RNG.integers(0, n, n) for _ in range(B))]
    return kappa(a, b), np.nanpercentile(ks, 2.5), np.nanpercentile(ks, 97.5)


def mcnemar(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n10 = int((a & ~b).sum()); n01 = int((~a & b).sum())
    if n10 + n01 == 0:
        return n10, n01, 0.0, 1.0
    chi = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    p = math.erfc(math.sqrt(chi / 2))   # 1 sd ki-kare üst kuyruk
    return n10, n01, chi, p


def diff_ci(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
    d = [(a[i] - b[i]).mean() for i in (RNG.integers(0, n, n) for _ in range(B))]
    return (a - b).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


# ── Veri ──────────────────────────────────────────────────────
alt = pd.read_csv(ALT, dtype={"Id": str})
rid_set = set(alt.rid)
karar = {}      # (model, kosul) -> DataFrame[rid, tr, uk]
meta = []

for model, f in JSONL.items():
    try:
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    except FileNotFoundError:
        sys.exit(f"Bulunamadı: {f}")
    df = pd.DataFrame(rows)
    # aynı (rid, kosul) için en son başarılı kaydı al
    df["basarili"] = df["json"].notna()
    df = df.sort_values(["basarili", "zaman_utc"]).drop_duplicates(["rid", "kosul"], keep="last")
    meta.append({
        "model": model,
        "istenen_model": ", ".join(sorted(df.istenen_model.dropna().unique())),
        "donen_model": ", ".join(sorted(df.donen_model.dropna().astype(str).unique())),
        "system_fingerprint_sayisi": df.system_fingerprint.nunique(),
        "ilk_sorgu_utc": df.zaman_utc.min(), "son_sorgu_utc": df.zaman_utc.max(),
        "cagri": len(df),
        "parse_hatasi": int(df.hata.astype(str).str.startswith("PARSE").sum()),
        "api_hatasi": int(df.hata.astype(str).str.startswith("API").sum()),
        "finish_reason_length": int((df.finish_reason == "length").sum()),
        "parse_hatasi_ve_length": int((df.hata.astype(str).str.startswith("PARSE")
                                       & (df.finish_reason == "length")).sum()),
    })
    def al(kosul, alan):
        s = df[df.kosul == kosul].set_index("rid")["json"]
        return s.map(lambda j: bool_(j.get(alan)) if isinstance(j, dict) else None)
    for kosul in ["C1", "C2"]:
        karar[(model, kosul)] = pd.DataFrame({"tr": al(kosul, "tr_is_crime"),
                                              "uk": al(kosul, "uk_is_crime")})
    karar[(model, "C3")] = pd.DataFrame({"tr": al("C3_TR", "tr_is_crime"),
                                         "uk": al("C3_UK", "uk_is_crime")})

    n = pd.read_csv(NISAN[model], dtype={"Id": str}).reset_index(names="rid")
    n = n[n.rid.isin(rid_set)].set_index("rid")
    # Nisan dosyası balanced_dataset ile aynı satır sırasında; Id ile doğrula
    kontrol = alt.set_index("rid").Id.str.lstrip("'")
    assert (n.Id.str.lstrip("'") == kontrol.loc[n.index]).all(), "Satır sırası uyuşmuyor"
    karar[(model, "Nisan2026")] = pd.DataFrame({"tr": n.tr_is_crime.map(bool_),
                                                "uk": n.uk_is_crime.map(bool_)})

GRUPLAR = {"Tümü (n≈1000)": alt.rid,
           "Rastgele alt küme": alt.loc[alt.secim == "rastgele", "rid"]}

# ── T1: suç oranları ──────────────────────────────────────────
t1 = []
for g, rids in GRUPLAR.items():
    for model in JSONL:
        for k in KOSULLAR:
            d = karar[(model, k)].reindex(rids)
            for h in ["tr", "uk"]:
                v = d[h].dropna().astype(bool)
                p, lo, hi = wilson(v.sum(), len(v))
                t1.append({"grup": g, "model": model, "kosul": k, "hukuk": h.upper(),
                           "n": len(v), "suc": int(v.sum()), "oran_%": 100 * p,
                           "GA_alt_%": 100 * lo, "GA_ust_%": 100 * hi})
t1 = pd.DataFrame(t1)

# ── T2: model içi TR–UK uyumu (sıra etkisi) ───────────────────
t2 = []
for model in JSONL:
    for k in KOSULLAR:
        d = karar[(model, k)].dropna()
        kap, lo, hi = kappa_ci(d.tr.astype(bool), d.uk.astype(bool))
        t2.append({"model": model, "kosul": k, "n": len(d), "TR_UK_kappa": kap,
                   "GA_alt": lo, "GA_ust": hi,
                   "ham_uyum_%": 100 * (d.tr.astype(bool) == d.uk.astype(bool)).mean(),
                   "TR−UK_fark_puan": 100 * (d.tr.astype(bool).mean() - d.uk.astype(bool).mean())})
t2 = pd.DataFrame(t2)

# ── T3: modeller arası fark (ana bulgu) ───────────────────────
t3 = []
for g, rids in GRUPLAR.items():
    for k in KOSULLAR:
        for h in ["tr", "uk"]:
            a = karar[("GPT-4o-mini", k)][h].reindex(rids)
            b = karar[("DeepSeek", k)][h].reindex(rids)
            m = a.notna() & b.notna()
            a, b = a[m].astype(bool), b[m].astype(bool)
            fark, lo, hi = diff_ci(a, b)
            n10, n01, chi, p = mcnemar(a, b)
            t3.append({"grup": g, "kosul": k, "hukuk": h.upper(), "n": int(m.sum()),
                       "GPT_%": 100 * a.mean(), "DeepSeek_%": 100 * b.mean(),
                       "fark_puan": 100 * fark, "GA_alt": 100 * lo, "GA_ust": 100 * hi,
                       "yalniz_GPT": n10, "yalniz_DS": n01, "McNemar_chi2": chi, "p": p,
                       "kappa_modeller_arasi": kappa(a, b)})
t3 = pd.DataFrame(t3)

# ── T4: koşullar arası kararlılık (aynı model) ────────────────
t4 = []
for model in JSONL:
    for k1, k2 in [("Nisan2026", "C1"), ("C1", "C2"), ("C1", "C3"), ("C2", "C3")]:
        for h in ["tr", "uk"]:
            a = karar[(model, k1)][h]; b = karar[(model, k2)][h].reindex(a.index)
            m = a.notna() & b.notna()
            a, b = a[m].astype(bool), b[m].astype(bool)
            t4.append({"model": model, "karsilastirma": f"{k1} vs {k2}", "hukuk": h.upper(),
                       "n": int(m.sum()), "ham_uyum_%": 100 * (a == b).mean(),
                       "kappa": kappa(a, b),
                       "yalniz_ilkinde_suc": int((a & ~b).sum()),
                       "yalniz_ikincisinde_suc": int((~a & b).sum())})
t4 = pd.DataFrame(t4)

meta = pd.DataFrame(meta)

with pd.ExcelWriter("ek_deney_sonuclari.xlsx") as w:
    meta.to_excel(w, sheet_name="0_model_kimligi", index=False)
    t1.to_excel(w, sheet_name="1_suc_oranlari", index=False)
    t2.to_excel(w, sheet_name="2_model_ici_TR_UK", index=False)
    t3.to_excel(w, sheet_name="3_modeller_arasi_fark", index=False)
    t4.to_excel(w, sheet_name="4_kosullar_arasi", index=False)

pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
print("\n=== Model kimliği ===\n", meta.T)
print("\n=== Model içi TR–UK κ ===\n", t2)
print("\n=== Modeller arası fark (Tümü) ===\n", t3[t3.grup.str.startswith("Tümü")])
print("\n=== Koşullar arası kararlılık ===\n", t4)
print("\nKaydedildi: ek_deney_sonuclari.xlsx")
