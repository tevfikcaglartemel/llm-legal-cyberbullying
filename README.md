# Büyük dil modellerinin siber zorbalık içeriklerini suç olarak sınıflandırma tutarlılığı

Bu depo, "Büyük Dil Modellerinin Siber Zorbalık İçeriklerini Suç Olarak Sınıflandırma Tutarlılığı: Türk ve İngiliz Hukukunun Seçilmiş Hükümleri Bakımından Karşılaştırmalı Bir Analiz" başlıklı makalenin yeniden üretilebilirlik malzemesini içerir.

## İçerik

| Dosya | Açıklama |
|---|---|
| `veri/nisan2026_kararlar_gpt-4o-mini.csv` | Ana deney (Nisan 2026), GPT-4o-mini kararları: tweet kimliği, suç kararı, hüküm, güven düzeyi |
| `veri/nisan2026_kararlar_deepseek-v4-flash-preview.csv` | Ana deney (Nisan 2026), DeepSeek-V4-Flash (önizleme sürümü) kararları |
| `veri/ek_deney_altorneklem_kimlikler.csv` | Ek deneyin 1.000 tweetlik alt örneklemi: tweet kimliği, seçim nedeni, davranış etiketleri |
| `veri/ek_deney_kararlar.csv` | Ek deney (Aralık 2026) kararları: koşul (C1, C2, C3_TR, C3_UK), API'nin döndürdüğü model adı, sistem parmak izi, sonlanma nedeni, UTC zaman damgası |
| `kod/create_balanced_15000.py` | Tabakalı örnekleme betiği |
| `kod/analyze_chatgpt_15000.py`, `kod/analyze_deepseek_15000.py` | Ana deney sorgu betikleri |
| `kod/stats_analysis.py` | Ana deney istatistiksel analizi |
| `kod/ek_deney.py`, `kod/ek_deney_analiz.py` | Ek deney sorgu ve analiz betikleri |

## Notlar

- Tweet metinleri ve model gerekçeleri, kaynak veri setinin ve platformun kullanım koşulları nedeniyle paylaşılmamaktadır. Kaynak veri seti: Salawu, S., Lumsden, J. ve He, Y. (2021). A large-scale English multi-label Twitter dataset for cyberbullying and online abuse detection. WOAH 2021. Veri setine erişim için geliştiricilerine başvurulabilir.
- `Id` sütunu, kaynak veri setindeki tweet kimliğidir. Kaynak veri setinde iki kimlik iki kez yer aldığından ek deney dosyalarında satırlar `rid` (örneklem dosyasındaki satır sırası) ile eşleştirilir.
- API anahtarları betiklerde yer almaz; ortam değişkenlerinden (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`) okunur.
