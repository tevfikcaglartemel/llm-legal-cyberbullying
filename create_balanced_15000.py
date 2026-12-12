"""
balanced_dataset_15000.csv üretim scripti (Ek C)
Girdi : final_dataset.csv (Salawu vd., 62.586 tweet)
Çıktı : balanced_dataset_15000.csv
Kullanım (Windows): py -m pip install pandas numpy
                    py create_balanced_15000.py
"""
import pandas as pd
import numpy as np

df = pd.read_csv('final_dataset.csv')
label_cols = ['Cyberbullying', 'Insult', 'Profanity', 'Sarcasm', 'Threat', 'Exclusion', 'Pornography', 'Spam']

np.random.seed(42)
TARGET = 15000

# 1. Nadir etiketler (Exclusion, Threat, Sarcasm) - tümü korunur
rare_mask = (df['Exclusion'] == 1) | (df['Threat'] == 1) | (df['Sarcasm'] == 1)
rare_df = df[rare_mask].copy()
remaining = df[~rare_mask].copy()

# 2. Yalnızca Profanity etiketli tweet'ler - %12 kota
only_prof = remaining[(remaining['Profanity'] == 1) &
                      (remaining[label_cols].drop(columns='Profanity').sum(axis=1) == 0)]
other_remaining = remaining[~remaining.index.isin(only_prof.index)]

profanity_only_quota = int(TARGET * 0.12)  # 1800
remaining_quota = TARGET - len(rare_df) - profanity_only_quota

prof_sampled = only_prof.sample(n=profanity_only_quota, random_state=42)

# 3. Kalan tweet'ler: etiket kombinasyonuna göre orantılı tabakalı örnekleme
other_remaining = other_remaining.copy()
other_remaining['combo'] = other_remaining[label_cols].apply(lambda r: tuple(r), axis=1)
selected_other = other_remaining.groupby('combo', group_keys=False).apply(
    lambda x: x.sample(
        n=min(len(x), max(1, int(remaining_quota * len(x) / len(other_remaining)))),
        random_state=42
    )
)

# 4. Tam 15.000'e ayarla
current_total = len(rare_df) + len(prof_sampled) + len(selected_other)
if current_total > TARGET:
    excess = current_total - TARGET
    selected_other = selected_other.iloc[:-excess]
elif current_total < TARGET:
    deficit = TARGET - current_total
    extra = only_prof[~only_prof.index.isin(prof_sampled.index)].sample(
        n=min(deficit, len(only_prof) - len(prof_sampled)), random_state=42
    )
    prof_sampled = pd.concat([prof_sampled, extra])

# Birleştir ve karıştır
final_df = pd.concat([rare_df, prof_sampled, selected_other]).drop(columns=['combo'], errors='ignore')
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
assert len(final_df) == TARGET, f"Hedef tutmadı: {len(final_df)}"

final_df.to_csv('balanced_dataset_15000.csv', index=False)
print(f"Kaydedildi: {len(final_df)} tweet")
print(f"Nadir: {len(rare_df)} | Yalnız küfür: {len(prof_sampled)} | Diğer: {len(selected_other)}")
print(f"Kalan havuzdaki etiket kombinasyonu sayısı: {other_remaining['combo'].nunique()}")
