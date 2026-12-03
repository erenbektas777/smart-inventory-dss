# CV & Mülakat Hazırlık Rehberi — SmartStock AI

Bu doküman, projeyi CV'ne eklerken ve staj/iş mülakatlarında anlatırken doğrudan kullanabilmen için hazırlanmıştır.

---

## 1. CV Maddeleri (İngilizce — Doğrudan Kopyala-Yapıştır)

**SmartStock AI — Demand Forecasting & Inventory Decision Support System** | *Python, SQL, Scikit-Learn, Streamlit, Monte Carlo*
- Built an end-to-end retail inventory decision system across 50 SKUs (730 days), automating data cleaning (deduplication, return filtering, outlier capping), SQLite SQL KPI reporting, and 9-cell **ABC-XYZ segmentation** (13 A-class SKUs driving 81.1% of revenue).
- Engineered leakage-free temporal features (`lag`, shifted rolling statistics, calendar & promo encodings) and trained a `HistGradientBoostingRegressor` model that reduced 60-day holdout **WAPE by 30.8 pp** over Seasonal Naive (87.96% vs. 118.78%).
- Designed ABC-XYZ tailored **(s, S) replenishment policies** with dynamic Safety Stock (demand + lead-time uncertainty) and validated them via **10,000 Common-Random-Numbers Monte Carlo simulations**, cutting 60-day total cost by **16.05%** while lifting Fill Rate from **92.95% to 94.95%**.
- Deployed a 4-tab **Streamlit & Plotly** dashboard featuring a live What-If scenario simulator and a grounded AI Operations Assistant backed by **18 automated pytest tests**.

---

## 2. CV Maddeleri (Türkçe)

**SmartStock AI — Talep Tahmini & Akıllı Stok Karar Destek Sistemi** | *Python, SQL, Makine Öğrenmesi, Simülasyon, Streamlit*
- 50 SKU'luk 2 yıllık perakende satış verisi üzerinde otomatik veri temizleme, **SQLite SQL** KPI sorguları ve 9 hücreli **ABC-XYZ envanter segmentasyonu** (ciro bazlı %81,1'lik Pareto yoğunlaşması) kurgulandı.
- Veri sızıntısı (*data leakage*) olmadan zaman serisi özellikleri üretilerek `HistGradientBoostingRegressor` ile 60 günlük test döneminde **WAPE hatası %118,78'den %87,96'ya** düşürüldü.
- Talep ve tedarik süresi belirsizliğini içeren dinamik **Güvenlik Stoğu ve (s, S) sipariş politikası** geliştirildi; **Monte Carlo simülasyonu** (ürün başı 200 koşum) ile toplam stok maliyeti **%16,05 azaltılırken** hizmet seviyesi (*Fill Rate*) **%92,95'ten %94,95'e** yükseltildi.
- Canlı "Ne Olursa?" (*What-If*) senaryo simülatörü ve AI Operasyon Asistanı içeren 4 sekmeli **Streamlit** karar paneli geliştirildi.

---

## 3. 30 Saniyelik Mülakat Anlatımı (STAR Formatı)

> *"Bir e-ticaret/hızlı market deposunda iki temel problem var: fazla stok tutunca maliyet ve fire artıyor, az tutunca yok satıp müşteri kaybediyorsun. Ben sadece bir makine öğrenmesi tahmin modeli kurup bırakmak yerine, tahmini doğrudan Endüstri Mühendisliği stok kararına bağlayan uçtan uca bir sistem kurdum. Önce SQL ve ABC-XYZ analiziyle cironun %81'ini getiren kritik ürünleri ayırdım. Sonra veri sızıntısı olmadan ML talep tahmini kurup hatayı baz modele göre 30,8 puan düşürdüm. Ardından tahmin belirsizliğini ve tedarikçi gecikmesini hesaba katan dinamik Güvenlik Stoğu ve (s, S) politikasını 10.000 Monte Carlo simülasyonuyla test ettim — ortalama depo stoğunu bile artırmadan toplam maliyeti %16,05 düşürdüm ve bunu yöneticinin canlı senaryo test edebildiği bir Streamlit paneline dönüştürdüm."*

---

## 4. Mülakatta Çıkabilecek 6 Kritik Soru ve Cevap Anahtarı

1. **Neden ABC tek başına yetmedi de XYZ ekledin?**
   - *Cevap:* ABC sadece ciroya bakar, talep oynaklığını göstermez. `AX` ürünü (yüksek ciro, düzenli talep) sık ve az güvenlik stoğuyla yönetilirken; `AZ` ürünü (yüksek ciro, çok oynak talep) dinamik ML ve yüksek güvenlik stoğu gerektirir.
2. **Zaman serisinde Data Leakage'ı nasıl önledin?**
   - *Cevap:* Veriyi rastgele değil kronolojik böldüm (son 60 gün test). Ayrıca hareketli ortalamaları alırken mutlaka `shift(1)` uygulayarak bugünün satışının bugünkü özelliğe sızmasını engelledim ve bunu birim testle doğruladım.
3. **Neden MAPE yerine WAPE ve Bias kullandın?**
   - *Cevap:* Kesikli talep (`Z`) ürünlerinde satışın `0` olduğu günlerde MAPE sıfıra bölme hatası verir ve patlar. WAPE toplam mutlak hatayı toplam satışa böldüğü için sıfırlardan etkilenmez ve yüksek hacimli `A` ürünlerine doğru ağırlığı verir. Bias ise hatanın yönünü gösterir: negatif Bias stoksuzluk, pozitif Bias fazla stok riskidir.
4. **ML modelinde negatif Bias çıktıysa bu ne anlama gelir?**
   - *Cevap:* Model talebi olduğundan düşük tahmin etme eğilimindedir; doğrudan buna güvenip sipariş verirsek yok satarız. Bu yüzden Faz 3'te dinamik Güvenlik Stoğu ile bu riski dengeledik.
5. **Güvenlik Stoğu formülünde neden sadece talep standart sapması yok?**
   - *Cevap:* Gerçek hayatta tedarikçiler de geç kalır. $\text{SS} = z \sqrt{L \sigma_d^2 + \mu_d^2 \sigma_L^2}$ formülü hem talep oynaklığını ($\sigma_d$) hem de tedarik süresi belirsizliğini ($\sigma_L$) aynı anda korur.
6. **Monte Carlo simülasyonunda "Common Random Numbers" neden önemli?**
   - *Cevap:* İki politikayı adil kıyaslamak için her iki politikaya da birebir aynı rastgele talep şoklarını ve tedarik gecikmelerini uyguladım. Böylece farkın şanstan değil, gerçekten politika kalitesinden geldiğini kanıtladık.
