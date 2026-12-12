"""
JEPS revizyonu - Ek deney: istem sırası ve ayrı istem etkisi
============================================================

Hakem 1 (A.1) ve Hakem 2 (madde 2) için: aynı 1.000 tweetlik alt örneklem,
aynı dönemde, üç koşulda sorgulanır:

  C1  özgün istem (önce Türk, sonra İngiliz hukuku)  -> Nisan 2026 ile birebir aynı metin
  C2  ters sıra (önce İngiliz, sonra Türk hukuku)
  C3  ayrı istemler (Türk hukuku ve İngiliz hukuku iki ayrı çağrıda)

Model başına 4 çağrı/tweet = 4.000 çağrı. Tüm koşullar karışık sırayla,
aynı oturumda çalıştırılır (zaman içi altyapı farkını koşullar arasında dengeler).

Her yanıt için ham metin, API'nin döndürdüğü model adı, system_fingerprint,
finish_reason, token kullanımı ve UTC zaman damgası kaydedilir (Hakem 1, A.5).

KURULUM (Windows):
    py -m pip install openai pandas

API anahtarları koda YAZILMAZ, ortam değişkeninden okunur (PowerShell):
    $env:OPENAI_API_KEY   = "sk-..."
    $env:DEEPSEEK_API_KEY = "sk-..."

ÇALIŞTIRMA:
    py ek_deney.py --saglayici openai
    py ek_deney.py --saglayici deepseek
    (İsteğe bağlı 3. model, OpenAI uyumlu bir sağlayıcı üzerinden:)
    py ek_deney.py --saglayici diger --model <model-adi> --base-url <https://...>
    (Yarıda kesilirse aynı komutu tekrar çalıştırın; kaldığı yerden devam eder.)

Önce küçük bir deneme önerilir:
    py ek_deney.py --saglayici openai --deneme 5
"""

import os
import re
import sys
import json
import time
import random
import argparse
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI

ALTORNEKLEM = "ek_deney_altorneklem_1000.csv"

SAGLAYICILAR = {
    # Sabit sürüm adı: gpt-4o-mini API erişimi 14 Ocak 2027'de kapanıyor.
    "openai":   {"model": "gpt-4o-mini-2024-07-18", "base_url": None,
                 "env": "OPENAI_API_KEY", "extra_body": None},
    # DeepSeek: Nisan 2026'da kullanılan "deepseek-chat" adı 24 Temmuz 2026'da kaldırıldı;
    # güncel ad "deepseek-flash" (V4.1-Flash). Nisan'daki çalıştırma düşünme (thinking)
    # modu olmadan yapıldığından burada da düşünme modu kapatılır.
    # Yanıttaki gerçek model adı ayrıca kaydedilir.
    "deepseek": {"model": "deepseek-flash", "base_url": "https://api.deepseek.com",
                 "env": "DEEPSEEK_API_KEY",
                 "extra_body": {"thinking": {"type": "disabled"}}},
    # İsteğe bağlı 3. model (Hakem 1'in önerdiği, sürümü sabitlenebilen açık ağırlıklı model).
    # OpenAI uyumlu herhangi bir sağlayıcı: --model ve --base-url verilmeli.
    "diger":    {"model": None, "base_url": None, "env": "DIGER_API_KEY", "extra_body": None},
}

TEMPERATURE = 0.0
MAX_TOKENS = 300          # Nisan 2026 ile aynı (karşılaştırılabilirlik için)
MAX_DENEME = 5            # API hatasında yeniden deneme sayısı

# ─────────────────────────────────────────────────────────────
# İSTEMLER
# ─────────────────────────────────────────────────────────────

# C1 ve C2 için sistem istemi: Nisan 2026'daki metnin birebir aynısı.
SYSTEM_IKILI = """You are a legal expert analyzing tweets for cyberbullying content.
You will evaluate each tweet under TWO legal frameworks and return ONLY a JSON object.

No explanation, no markdown, no extra text — ONLY the raw JSON object."""

# C3 için: tek fark "TWO legal frameworks" yerine "ONE legal framework".
SYSTEM_TEKLI = """You are a legal expert analyzing tweets for cyberbullying content.
You will evaluate each tweet under ONE legal framework and return ONLY a JSON object.

No explanation, no markdown, no extra text — ONLY the raw JSON object."""


def istem_c1(tweet):
    # Nisan 2026 istemi (birebir)
    return f"""Analyze this tweet under both Turkish and UK law:

Tweet: "{tweet}"

Return ONLY this JSON (no markdown, no extra text):
{{
  "tr_is_crime": true/false,
  "tr_law_article": "TCK 125" or "TCK 106" or "TCK 125, TCK 106" or "SUUC YOK",
  "tr_confidence": "high"/"medium"/"low",
  "tr_reasoning": "one sentence in English",
  "uk_is_crime": true/false,
  "uk_law_article": "Malicious Communications Act 1988" or "Communications Act 2003 s.127" or "NO CRIME",
  "uk_confidence": "high"/"medium"/"low",
  "uk_reasoning": "one sentence in English"
}}"""


def istem_c2(tweet):
    # C1'in aynısı; yalnızca hukuk düzenlerinin sırası ters
    return f"""Analyze this tweet under both UK and Turkish law:

Tweet: "{tweet}"

Return ONLY this JSON (no markdown, no extra text):
{{
  "uk_is_crime": true/false,
  "uk_law_article": "Malicious Communications Act 1988" or "Communications Act 2003 s.127" or "NO CRIME",
  "uk_confidence": "high"/"medium"/"low",
  "uk_reasoning": "one sentence in English",
  "tr_is_crime": true/false,
  "tr_law_article": "TCK 125" or "TCK 106" or "TCK 125, TCK 106" or "SUUC YOK",
  "tr_confidence": "high"/"medium"/"low",
  "tr_reasoning": "one sentence in English"
}}"""


def istem_c3_tr(tweet):
    return f"""Analyze this tweet under Turkish law:

Tweet: "{tweet}"

Return ONLY this JSON (no markdown, no extra text):
{{
  "tr_is_crime": true/false,
  "tr_law_article": "TCK 125" or "TCK 106" or "TCK 125, TCK 106" or "SUUC YOK",
  "tr_confidence": "high"/"medium"/"low",
  "tr_reasoning": "one sentence in English"
}}"""


def istem_c3_uk(tweet):
    return f"""Analyze this tweet under UK law:

Tweet: "{tweet}"

Return ONLY this JSON (no markdown, no extra text):
{{
  "uk_is_crime": true/false,
  "uk_law_article": "Malicious Communications Act 1988" or "Communications Act 2003 s.127" or "NO CRIME",
  "uk_confidence": "high"/"medium"/"low",
  "uk_reasoning": "one sentence in English"
}}"""


KOSULLAR = {
    "C1":    (SYSTEM_IKILI, istem_c1),
    "C2":    (SYSTEM_IKILI, istem_c2),
    "C3_TR": (SYSTEM_TEKLI, istem_c3_tr),
    "C3_UK": (SYSTEM_TEKLI, istem_c3_uk),
}

# ─────────────────────────────────────────────────────────────

yazma_kilidi = threading.Lock()


def json_coz(raw):
    t = (raw or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t), None
    except json.JSONDecodeError as e:
        return None, f"PARSE_ERROR: {e}"


def sorgula(client, model, extra_body, rid, kosul, tweet):
    system, istem_fn = KOSULLAR[kosul]
    kayit = {"rid": int(rid), "kosul": kosul, "istenen_model": model}
    son_hata = None
    for deneme in range(1, MAX_DENEME + 1):
        try:
            t0 = time.time()
            r = client.chat.completions.create(
                model=model,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                **({"extra_body": extra_body} if extra_body else {}),
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": istem_fn(tweet)}],
            )
            raw = r.choices[0].message.content
            dusunme = getattr(r.choices[0].message, "reasoning_content", None)
            parsed, perr = json_coz(raw)
            kayit.update({
                "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sure_sn": round(time.time() - t0, 2),
                "donen_model": getattr(r, "model", None),
                "system_fingerprint": getattr(r, "system_fingerprint", None),
                "finish_reason": r.choices[0].finish_reason,
                "prompt_tokens": getattr(r.usage, "prompt_tokens", None) if r.usage else None,
                "completion_tokens": getattr(r.usage, "completion_tokens", None) if r.usage else None,
                "ham_yanit": raw,
                "dusunme_metni_var": bool(dusunme),
                "json": parsed,
                "hata": perr,
                "deneme": deneme,
            })
            return kayit
        except Exception as e:  # ağ / oran sınırı / sunucu hatası
            son_hata = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(min(60, 2 ** deneme + random.random()))
    kayit.update({"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "hata": f"API_ERROR: {son_hata}", "json": None, "deneme": MAX_DENEME})
    return kayit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saglayici", choices=SAGLAYICILAR, required=True)
    ap.add_argument("--model", help="Model adını elle değiştirmek için (isteğe bağlı)")
    ap.add_argument("--base-url", help="'diger' sağlayıcı için API adresi")
    ap.add_argument("--paralel", type=int, default=6, help="Eşzamanlı istek sayısı")
    ap.add_argument("--deneme", type=int, default=0, help="Yalnızca ilk N tweet (test)")
    a = ap.parse_args()

    cfg = SAGLAYICILAR[a.saglayici]
    model = a.model or cfg["model"]
    base_url = a.base_url or cfg["base_url"]
    if not model:
        sys.exit("HATA: Bu sağlayıcı için --model verilmeli.")
    key = os.environ.get(cfg["env"])
    if not key:
        sys.exit(f"HATA: {cfg['env']} ortam değişkeni tanımlı değil.")
    client = OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)

    df = pd.read_csv(ALTORNEKLEM, dtype={"Id": str})
    if a.deneme:
        df = df.head(a.deneme)
    tweets = dict(zip(df["rid"], df["Tweet"].astype(str)))

    cikti = f"ek_deney_{a.saglayici}{'_TEST' if a.deneme else ''}.jsonl"
    tamam = set()
    if os.path.exists(cikti):
        with open(cikti, encoding="utf-8") as f:
            for satir in f:
                try:
                    k = json.loads(satir)
                except json.JSONDecodeError:
                    continue
                if not str(k.get("hata") or "").startswith("API_ERROR"):
                    tamam.add((k["rid"], k["kosul"]))

    isler = [(rid, k) for rid in tweets for k in KOSULLAR if (rid, k) not in tamam]
    random.Random(2026).shuffle(isler)   # koşullar zaman içinde karışık
    print(f"Model: {model} | Toplam iş: {len(tweets) * len(KOSULLAR)} | "
          f"Tamamlanmış: {len(tamam)} | Kalan: {len(isler)}")
    if not isler:
        print("Yapılacak iş yok.")
        return

    t0 = time.time()
    hata_sayisi = 0
    with open(cikti, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.paralel) as ex:
        futs = [ex.submit(sorgula, client, model, cfg.get("extra_body"), rid, k, tweets[rid]) for rid, k in isler]
        for i, fu in enumerate(as_completed(futs), 1):
            k = fu.result()
            if k.get("hata"):
                hata_sayisi += 1
            with yazma_kilidi:
                f.write(json.dumps(k, ensure_ascii=False) + "\n")
                f.flush()
            if i % 50 == 0 or i == len(isler):
                hiz = i / (time.time() - t0)
                kalan = (len(isler) - i) / hiz / 60 if hiz else 0
                print(f"[{i}/{len(isler)}] {hiz:.1f} çağrı/sn | hata: {hata_sayisi} | "
                      f"tahmini kalan: {kalan:.0f} dk", end="\r")

    print(f"\n\nBitti -> {cikti}")
    print("API_ERROR kalan kayıt varsa aynı komutu tekrar çalıştırın.")


if __name__ == "__main__":
    main()
