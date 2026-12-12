"""
Siber zorbalık LDM karşılaştırması - istatistiksel analiz
Girdi : results_chatgpt_15000_*.csv, results_deepseek_15000_*.csv (satır sırası aynı)
Çıktı : konsol raporu + tables/*.csv + case_candidates.csv
Kullanım (Windows): py -m pip install pandas numpy scipy statsmodels
                    py stats_analysis.py
"""
import glob, os, re
import numpy as np, pandas as pd
from scipy.stats import binomtest, chi2
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests

GPT_CSV = sorted(glob.glob("*results_chatgpt_15000_*.csv"))[-1]
DS_CSV  = sorted(glob.glob("*results_deepseek_15000_*.csv"))[-1]
LABELS  = ["Cyberbullying","Insult","Profanity","Sarcasm","Threat","Exclusion","Pornography","Spam"]
B, SEED = 2000, 42
rng = np.random.default_rng(SEED)
os.makedirs("tables", exist_ok=True)

def tobool(s):
    return s.astype(str).str.strip().str.lower().map({"true": 1, "false": 0})

g = pd.read_csv(GPT_CSV); d = pd.read_csv(DS_CSV)
assert (g["Tweet"].values == d["Tweet"].values).all(), "Satır sırası farklı!"
df = g[["Id","Tweet"]+LABELS].copy()
for j in ["tr","uk"]:
    df[f"gpt_{j}"] = tobool(g[f"{j}_is_crime"]); df[f"ds_{j}"] = tobool(d[f"{j}_is_crime"])
    for m, src in [("gpt", g), ("ds", d)]:
        df[f"{m}_{j}_law"]  = src[f"{j}_law_article"]
        df[f"{m}_{j}_conf"] = src[f"{j}_confidence"]
        df[f"{m}_{j}_why"]  = src[f"{j}_reasoning"]
valid = df.dropna(subset=["gpt_tr","ds_tr","gpt_uk","ds_uk"]).copy()
N = len(valid)
print(f"Geçerli eşleşen tweet: {N} (satır bazlı eşleştirme; Id'de {g.Id.duplicated().sum()} tekrar var)\n")

# ---------- yardımcılar ----------
def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson"); return lo, hi

def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean(); p1, p2 = a.mean(), b.mean()
    pe = p1*p2 + (1-p1)*(1-p2)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan

def kappa_boot(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    ks = [kappa(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return np.nanpercentile(ks, [2.5, 97.5])

def mcnemar(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    if n10 + n01 == 0: return n10, n01, np.nan, 1.0, "yok"
    if n10 + n01 < 25:
        p = binomtest(n10, n10 + n01, 0.5).pvalue; return n10, n01, np.nan, p, "exact"
    x = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return n10, n01, x, chi2.sf(x, 1), "chi2(cc)"

def paired_diff_ci(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    n10 = ((a == 1) & (b == 0)).sum(); n01 = ((a == 0) & (b == 1)).sum()
    diff = (n10 - n01) / n
    se = np.sqrt((n10 + n01) - (n10 - n01) ** 2 / n) / n
    return diff, diff - 1.96*se, diff + 1.96*se

def fmt_p(p): return "<0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")

# ---------- 1. Oranlar + Wilson GA ----------
rows = []
for m in ["gpt","ds"]:
    for j in ["tr","uk"]:
        k = int(valid[f"{m}_{j}"].sum()); lo, hi = wilson(k, N)
        rows.append([m, j, k, N, k/N*100, lo*100, hi*100])
t1 = pd.DataFrame(rows, columns=["model","hukuk","suc_n","n","oran","GA_alt","GA_ust"])
t1.to_csv("tables/T1_oranlar_wilson.csv", index=False); print("1) Suç oranları (%95 Wilson GA)\n", t1.round(2), "\n")

# ---------- 2. Modeller arası (H1, H3) ----------
rows = []
for j in ["tr","uk"]:
    a, b = valid[f"gpt_{j}"], valid[f"ds_{j}"]
    k = kappa(a, b); klo, khi = kappa_boot(a, b)
    n10, n01, x, p, meth = mcnemar(a, b); dd, dlo, dhi = paired_diff_ci(a, b)
    rows.append([j, (a == b).mean()*100, k, klo, khi, n10, n01, x, fmt_p(p), dd*100, dlo*100, dhi*100])
t2 = pd.DataFrame(rows, columns=["hukuk","uyum%","kappa","k_GA_alt","k_GA_ust","GPT1_DS0","GPT0_DS1","McNemar_chi2","p","fark_puan","fark_GA_alt","fark_GA_ust"])
t2.to_csv("tables/T2_modeller_arasi.csv", index=False); print("2) GPT vs DeepSeek\n", t2.round(3).to_string(), "\n")

# ---------- 3. H2: aynı model içinde TR vs UK ----------
rows = []
for m in ["gpt","ds"]:
    a, b = valid[f"{m}_tr"], valid[f"{m}_uk"]
    n10, n01, x, p, meth = mcnemar(a, b); dd, dlo, dhi = paired_diff_ci(a, b)
    rows.append([m, n10, n01, x, fmt_p(p), dd*100, dlo*100, dhi*100, kappa(a, b)])
t3 = pd.DataFrame(rows, columns=["model","TR1_UK0","TR0_UK1","McNemar_chi2","p","fark_puan","GA_alt","GA_ust","kappa_TR_UK"])
t3.to_csv("tables/T3_H2_TR_vs_UK.csv", index=False); print("3) H2 - TR vs UK (model içi)\n", t3.round(3).to_string(), "\n")

# ---------- 4. Etiket bazında ----------
rows = []
for L in LABELS:
    s = valid[valid[L] == 1]
    for j in ["tr","uk"]:
        a, b = s[f"gpt_{j}"], s[f"ds_{j}"]
        n10, n01, x, p, meth = mcnemar(a, b)
        rows.append([L, j, len(s), a.mean()*100, b.mean()*100, (a == b).mean()*100, kappa(a, b), n10, n01, meth, p])
t4 = pd.DataFrame(rows, columns=["etiket","hukuk","n","GPT%","DS%","uyum%","kappa","GPT1_DS0","GPT0_DS1","test","p_ham"])
t4["p_holm"] = multipletests(t4["p_ham"], method="holm")[1]
t4["anlamli"] = t4["p_holm"] < 0.05
t4.to_csv("tables/T4_etiket_bazinda.csv", index=False); print("4) Etiket bazında (Holm düzeltmeli)\n", t4.round(3).to_string(), "\n")

# ---------- 5. Vekil referans standardı ----------
# Temiz = hiçbir etiket yok. Pozitif tanımları:
proxies = {
    "dar (Cyberbullying|Threat)": (valid["Cyberbullying"] == 1) | (valid["Threat"] == 1),
    "geniş (Cyberbullying|Threat|Insult|Exclusion)": valid[["Cyberbullying","Threat","Insult","Exclusion"]].max(axis=1) == 1,
}
clean = valid[LABELS].sum(axis=1) == 0
rows = []
for pname, pos in proxies.items():
    sub = valid[pos | clean]; y = pos[pos | clean].astype(int).values
    for m in ["gpt","ds"]:
        for j in ["tr","uk"]:
            yhat = sub[f"{m}_{j}"].values
            tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
            fn = int(((y == 1) & (yhat == 0)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
            idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
            def f1(yy, pp):
                tp_ = ((yy == 1) & (pp == 1)).sum(); d_ = 2*tp_ + ((yy == 0) & (pp == 1)).sum() + ((yy == 1) & (pp == 0)).sum()
                return 2*tp_/d_ if d_ else np.nan
            f1s = [f1(y[i], yhat[i]) for i in idx]
            rows.append([pname, m, j, len(y), int(y.sum()), tp/(tp+fp), tp/(tp+fn), tn/(tn+fp),
                         2*tp/(2*tp+fp+fn), *np.percentile(f1s, [2.5, 97.5])])
    # modellerin doğruluğunu karşılaştır (McNemar on correctness)
    for j in ["tr","uk"]:
        cg = (sub[f"gpt_{j}"].values == y).astype(int); cd = (sub[f"ds_{j}"].values == y).astype(int)
        n10, n01, x, p, meth = mcnemar(cg, cd)
        print(f"   [{pname} | {j}] doğruluk McNemar: yalnız GPT doğru={n10}, yalnız DS doğru={n01}, p={fmt_p(p)}")
t5 = pd.DataFrame(rows, columns=["vekil","model","hukuk","n","pozitif","precision","recall","specificity","F1","F1_GA_alt","F1_GA_ust"])
t5.to_csv("tables/T5_vekil_referans.csv", index=False); print("\n5) Vekil referansa karşı performans\n", t5.round(3).to_string(), "\n")

# ---------- 6. Güven düzeyi vs uyum ----------
rows = []
for m in ["gpt","ds"]:
    for c in ["high","medium","low"]:
        s = valid[valid[f"{m}_tr_conf"] == c]
        if len(s): rows.append([m, c, len(s), len(s)/N*100, (s.gpt_tr == s.ds_tr).mean()*100, s[f"{m}_tr"].mean()*100])
t6 = pd.DataFrame(rows, columns=["model","TR_guven","n","pay%","modeller_arasi_uyum%","suc%"])
t6.to_csv("tables/T6_guven_uyum.csv", index=False); print("6) Güven düzeyi ve uyum (TR)\n", t6.round(1).to_string(), "\n")

# ---------- 7. Hüküm düzeyinde çapraz tablo ----------
for j in ["tr","uk"]:
    ct = pd.crosstab(valid[f"gpt_{j}_law"], valid[f"ds_{j}_law"], margins=True)
    ct.to_csv(f"tables/T7_hukum_capraz_{j}.csv"); print(f"7) Hüküm çapraz tablosu ({j})\n", ct, "\n")

# ---------- 8. Hata analizi adayları ----------
SLANG = r"\b(?:nigga|niggas|bitch|bitches|hoe|hoes|shit|fuck\w*|ass|dawg|bro|lmao|lmfao|smh|tf|ion|finna|bruh)\b"
SARC  = r"(?:\byeah right\b|\bsure\b|\bwow\b|\btotally\b|\bso proud\b|🙄|😂|lol\b)"
THREAT= r"\b(?:kill|die|shoot|beat|hurt|smack|slap|punch|pull up|catch you|watch your back|end you|murder)\w*"
v = valid.copy()
v["kume"] = np.select([(v.gpt_tr == 1) & (v.ds_tr == 0), (v.gpt_tr == 0) & (v.ds_tr == 1)],
                      ["GPT_suc_DS_degil", "DS_suc_GPT_degil"], "uyumlu")
v["h_slang"]   = v.Tweet.str.contains(SLANG,  case=False, regex=True).astype(int)
v["h_sarcasm"] = v.Tweet.str.contains(SARC,   case=False, regex=True).astype(int)
v["h_threat"]  = v.Tweet.str.contains(THREAT, case=False, regex=True).astype(int)
v["h_mention"] = v.Tweet.str.contains(r"@\w+", regex=True).astype(int)
print("8) Uyumsuzluk kümelerinde sezgisel özellik oranları (%)")
print((v.groupby("kume")[["h_slang","h_sarcasm","h_threat","h_mention"] + LABELS].mean()*100).round(1).T, "\n")
cols = ["Id","Tweet"] + LABELS + ["kume","h_slang","h_sarcasm","h_threat",
        "gpt_tr","gpt_tr_law","gpt_tr_conf","gpt_tr_why","ds_tr","ds_tr_law","ds_tr_conf","ds_tr_why",
        "gpt_uk","gpt_uk_law","gpt_uk_why","ds_uk","ds_uk_law","ds_uk_why"]
cand = []
dis = v[v.kume != "uyumlu"]
for L in ["Sarcasm","Threat","Cyberbullying","Exclusion"]:
    cand.append(dis[dis[L] == 1].sample(min(15, (dis[L] == 1).sum()), random_state=SEED).assign(secim=f"etiket:{L}"))
for h in ["h_slang","h_threat"]:
    s = dis[(dis[h] == 1) & (dis[["Threat","Sarcasm"]].max(axis=1) == 0)]
    cand.append(s.sample(min(15, len(s)), random_state=SEED).assign(secim=h))
cand.append(dis[dis.kume == "DS_suc_GPT_degil"].sample(15, random_state=SEED).assign(secim="ters_yon"))
# UK hüküm ayrışması: GPT s.127 dedi, DS suç yok
s = v[(v.gpt_uk_law == "Communications Act 2003 s.127") & (v.ds_uk == 0)]
cand.append(s.sample(min(15, len(s)), random_state=SEED).assign(secim="uk_s127_ayrisma"))
pd.concat(cand).drop_duplicates("Tweet")[cols + ["secim"]].to_csv("case_candidates.csv", index=False, encoding="utf-8-sig")
print("case_candidates.csv yazıldı.")
