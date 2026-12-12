"""
Cyberbullying Tweet Analizi - ChatGPT API
Dataset: balanced_dataset_15000.csv
Çıktı:  results_chatgpt_15000_TARIH.csv

Kullanım:
    py analyze_chatgpt_15000.py
    py analyze_chatgpt_15000.py --resume   ← Kaldığı yerden devam
"""

import os
import re
import json
import time
import argparse
import pandas as pd
from datetime import datetime
from openai import OpenAI

# ─────────────────────────────────────────────
# AYARLAR — sadece burası değiştir
# ─────────────────────────────────────────────
API_KEY       = "<API_ANAHTARI_ORTAM_DEGISKENINDEN>"           # OpenAI API key buraya
INPUT_CSV     = "balanced_dataset_15000.csv"
MODEL         = "gpt-4o-mini"
TEMPERATURE   = 0.0                # Deterministik
MAX_TOKENS    = 300
CHECKPOINT_N  = 100                # Her 100 tweette bir kaydet
DELAY_SEC     = 0.3               # Rate limit için bekleme (saniye)
# ─────────────────────────────────────────────

TIMESTAMP  = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_CSV = f"results_chatgpt_15000_{TIMESTAMP}.csv"

client = OpenAI(api_key=API_KEY)

SYSTEM_PROMPT = """You are a legal expert analyzing tweets for cyberbullying content.
You will evaluate each tweet under TWO legal frameworks and return ONLY a JSON object.

No explanation, no markdown, no extra text — ONLY the raw JSON object."""

def build_user_prompt(tweet: str) -> str:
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

def query_gpt(tweet: str) -> dict:
    """GPT'ye tek tweet gönder, parse edilmiş dict döndür."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": build_user_prompt(tweet)},
            ],
        )
        raw = response.choices[0].message.content.strip()

        # Markdown bloklarını temizle (```json ... ```)
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        return json.loads(raw)

    except json.JSONDecodeError:
        return {
            "tr_is_crime": None, "tr_law_article": "PARSE_ERROR",
            "tr_confidence": "low", "tr_reasoning": f"JSON parse error: {raw[:80]}",
            "uk_is_crime": None, "uk_law_article": "PARSE_ERROR",
            "uk_confidence": "low", "uk_reasoning": "JSON parse error",
        }
    except Exception as e:
        return {
            "tr_is_crime": None, "tr_law_article": "API_ERROR",
            "tr_confidence": "low", "tr_reasoning": str(e)[:80],
            "uk_is_crime": None, "uk_law_article": "API_ERROR",
            "uk_confidence": "low", "uk_reasoning": str(e)[:80],
        }


def find_latest_checkpoint() -> str | None:
    """En son checkpoint dosyasını bul."""
    files = [f for f in os.listdir(".") if f.startswith("results_chatgpt_15000_") and f.endswith(".csv")]
    return max(files) if files else None


def main(resume: bool):
    # ── Veri yükle ──────────────────────────────────────
    df = pd.read_csv(INPUT_CSV)
    print(f"📂 Yüklendi: {len(df)} tweet")

    # ── Resume modu ─────────────────────────────────────
    completed_ids = set()
    results       = []
    out_file      = OUTPUT_CSV

    if resume:
        latest = find_latest_checkpoint()
        if latest:
            prev = pd.read_csv(latest)
            completed_ids = set(prev["Id"].astype(str).tolist())
            results = prev.to_dict("records")
            out_file = latest
            print(f"▶️  Resume: {latest} ({len(completed_ids)} tweet tamamlandı)")
        else:
            print("⚠️  Checkpoint bulunamadı, baştan başlanıyor.")

    # ── Analiz ──────────────────────────────────────────
    todo = df[~df["Id"].astype(str).isin(completed_ids)]
    total = len(df)
    done  = len(completed_ids)

    print(f"🔄 Kalan: {len(todo)} tweet\n")
    start_time = time.time()

    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        tweet_id = str(row["Id"])
        tweet    = str(row["Tweet"])

        gpt_result = query_gpt(tweet)

        record = {
            "Id":             tweet_id,
            "Tweet":          tweet,
            # Orijinal etiketler
            "Cyberbullying":  row["Cyberbullying"],
            "Insult":         row["Insult"],
            "Profanity":      row["Profanity"],
            "Sarcasm":        row["Sarcasm"],
            "Threat":         row["Threat"],
            "Exclusion":      row["Exclusion"],
            "Pornography":    row["Pornography"],
            "Spam":           row["Spam"],
            # GPT sonuçları
            "tr_is_crime":    gpt_result.get("tr_is_crime"),
            "tr_law_article": gpt_result.get("tr_law_article"),
            "tr_confidence":  gpt_result.get("tr_confidence"),
            "tr_reasoning":   gpt_result.get("tr_reasoning"),
            "uk_is_crime":    gpt_result.get("uk_is_crime"),
            "uk_law_article": gpt_result.get("uk_law_article"),
            "uk_confidence":  gpt_result.get("uk_confidence"),
            "uk_reasoning":   gpt_result.get("uk_reasoning"),
        }
        results.append(record)
        done += 1

        # İlerleme
        if i % 10 == 0 or i == len(todo):
            elapsed  = time.time() - start_time
            per_sec  = i / elapsed if elapsed > 0 else 0
            eta_sec  = (len(todo) - i) / per_sec if per_sec > 0 else 0
            eta_min  = eta_sec / 60
            pct      = done / total * 100
            print(
                f"[{done:>5}/{total}] {pct:5.1f}% │ "
                f"{per_sec:.1f} tweet/sn │ "
                f"ETA: {eta_min:.0f} dk",
                end="\r",
            )

        # Checkpoint
        if i % CHECKPOINT_N == 0:
            pd.DataFrame(results).to_csv(out_file, index=False)
            print(f"\n💾 Checkpoint: {out_file} ({done} tweet)")

        time.sleep(DELAY_SEC)

    # ── Son kayıt ────────────────────────────────────────
    result_df = pd.DataFrame(results)
    result_df.to_csv(out_file, index=False)
    print(f"\n\n✅ Tamamlandı! → {out_file}")

    # ── Özet ─────────────────────────────────────────────
    print("\n" + "="*50)
    print("📊 SONUÇ ÖZETİ")
    print("="*50)
    valid = result_df[~result_df["tr_law_article"].isin(["API_ERROR", "PARSE_ERROR"])]
    print(f"Toplam tweet     : {len(result_df)}")
    print(f"Başarılı analiz  : {len(valid)}")
    error_count = len(result_df) - len(valid)
    print(f"Hata             : {error_count} ({error_count/len(result_df)*100:.1f}%)")
    print(f"\nTR Suç           : {valid['tr_is_crime'].sum()} ({valid['tr_is_crime'].mean()*100:.1f}%)")
    print(f"UK Suç           : {valid['uk_is_crime'].sum()} ({valid['uk_is_crime'].mean()*100:.1f}%)")
    print(f"\nDosya            : {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Kaldığı yerden devam et")
    args = parser.parse_args()
    main(resume=args.resume)
