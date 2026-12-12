# Kadıköy Ambulans Rota ve Kapsama Simülatörü

GEO 444 Hesaplamalı Geometri dersi projesi. Kadıköy ilçesi için interaktif bir
ambulans rota ve kapsama simülatörü. En kısa yol ve geometri algoritmaları
projede **kendimiz yazdık**; networkx, scipy ve shapely yalnızca sonuçları
doğrulamak (ve haritada çizim için kırpma) amacıyla kullanılır.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

İlk çalıştırmada OpenStreetMap'ten veri indirilir (birkaç dakika sürebilir) ve
`data/` klasörüne kaydedilir. Sonraki çalıştırmalarda veri dosyalardan okunur.
Veriyi uygulamadan bağımsız indirmek için: `python data.py`

> Not: Windows'ta "Akıllı Uygulama Denetimi" pandas 3.x'in bazı DLL'lerini
> engelleyebiliyor. Bu yüzden `requirements.txt` içinde `pandas<3` kullanılıyor.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `data.py` | Yol ağı, hastane/istasyon, ilçe sınırı indirme; rastgele çağrı üretimi; `data/` önbelleği |
| `algorithms.py` | Dijkstra, A*, BFS ve tek kaynaktan tüm düğümlere Dijkstra |
| `geometry.py` | Projeksiyon, nokta-çokgen testi, Voronoi, Delaunay, en büyük boş daire |
| `coverage.py` | Kapsama istatistikleri, Voronoi-yol ağı karşılaştırması, yeni istasyon etkisi |
| `app.py` | Streamlit + folium arayüzü |

## Veri

- **Yol ağı:** `osmnx` ile "Kadıköy, Istanbul, Turkey" sürüş ağı. Kenarlara
  `add_edge_speeds` ve `add_edge_travel_times` ile hız ve süre eklenir.
  Ambulanslar acil durumda tek yönlü yolları da kullanabildiği için graf
  **yönsüz** kabul edilir; paralel kenarlardan en hızlısı tutulur.
- **İstasyonlar:** OSM'de `amenity=ambulance_station` / `emergency=ambulance_station`
  aranır. Kadıköy'de 3'ten az olduğu için `amenity=hospital` kullanılır
  (birbirine 150 m'den yakın kayıtlar tek sayılır, 27 tesis kalır).
- **Çağrılar:** Kenar uzunluğuyla orantılı olarak yol üzerinde rastgele
  noktalar (`seed=42`). 1000 çağrı üretilir, kaydırıcı ilk N tanesini kullanır.

## Özellikler ve algoritmalar

1. **Acil çağrı:** Haritaya tıklanan nokta en yakın düğüme oturtulur
   (kaba kuvvet en yakın komşu). Tüm istasyonlara süre, önceden hesaplanan
   istasyon tablolarından okunur; en hızlı istasyondan seçilen algoritmayla
   rota çizilir.
2. **Algoritmalar** (`algorithms.py`):
   - *Dijkstra:* `heapq` öncelik kuyruğu, en kısa süre.
   - *A\*:* Sezgisel = kuş uçuşu mesafe / graftaki en yüksek hız
     (kabul edilebilir, en kısa rotayı garanti eder, daha az düğüm gezer).
   - *BFS:* Ağırlıksız; en az kavşaklı rotayı bulur, en hızlı olmayabilir.
   - "Algoritmaları karşılaştır" düğmesi çalışma süresi, gezilen düğüm, rota
     uzunluğu tablosu verir ve networkx sonucunu doğrulama satırı olarak ekler.
3. **Yol kapatma:** Tıklanan noktaya en yakın yol parçası (nokta-doğru parçası
   izdüşümü) bulunur, kenar graftan çıkarılır, rotalar yeniden hesaplanır.
4. **Voronoi diyagramı:** Her istasyonun hücresi, sınırlayıcı kutunun diğer
   tüm istasyonlarla olan dik ortay yarı-düzlemleriyle Sutherland-Hodgman
   yöntemiyle kırpılmasıyla bulunur. **Delaunay üçgenlemesi:** Bowyer-Watson.
5. **Nokta-çokgen:** Önce sınırlayıcı kutu testi, sonra çift-tek (ışın atma)
   kuralı. Çağrının hangi Voronoi hücresinde olduğu bu testle bulunur.
6. **Voronoi ve yol ağı karşılaştırması:** Voronoi'nin (kuş uçuşu) seçtiği
   istasyon ile yol ağına göre en hızlı istasyonun aynı olma yüzdesi ve süre
   farkı RMSE değeri: RMSE = √( ortalama( (t_voronoi − t_ağ)² ) ). Burada
   t_voronoi Voronoi'nin seçtiği istasyona, t_ağ yol ağına göre en hızlı
   istasyona ulaşım süresidir. Sonuç trafik katsayısıyla ölçeklenip dakika
   olarak gösterilir.
7. **Kapsama:** Eşik süre (varsayılan 8 dk) içindeki çağrılar yeşil, dışındakiler
   kırmızı. Kapsanan çağrı yüzdesi, ortalama müdahale süresi ve kapsanan yol
   düğümü yüzdesi gösterilir.
8. **Yeni istasyon önerisi:** İlçe içindeki Voronoi köşeleri (Delaunay
   üçgenlerinin çevrel çember merkezleri) arasından en yakın istasyona en uzak
   olanı, yani en büyük boş dairenin merkezi seçilir. Eklenmeden önce ve sonra
   ortalama müdahale süresi gösterilir; düğmeyle istasyon eklenebilir.

**Trafik katsayısı:** OSM hızları serbest akış hızıdır ve 27 tesisle en uzun
müdahale süresi yaklaşık 3 dakikadır. Bu yüzden 8 dakikalık eşikte her yer
kapsanır. Kaydırıcı (1.0–5.0) tüm süreleri bir katsayıyla çarparak trafiği
taklit eder: etkin süre çarpanı = kaydırıcı değeri × 5/3 (1 → ×1.67, 5 → ×8.33).
Rotalar değişmez, sadece süreler ölçeklenir; algoritma karşılaştırma tablosu da
kaydırıcıyla anında güncellenir.

## Doğrulama sonuçları

| Test | Sonuç |
|---|---|
| Dijkstra ve A* süreleri, networkx ile (50 rastgele çift) | 50/50 aynı |
| BFS kavşak sayısı, networkx ağırlıksız en kısa yol ile | 50/50 aynı |
| Delaunay, `scipy.spatial.Delaunay` ile | 44/44 üçgen aynı |
| Voronoi hücresi, kuş uçuşu en yakın istasyon ile | 1000/1000 |
| Çift-tek nokta-çokgen, shapely `contains` ile | 2000/2000 |

Dijkstra/A* doğrulaması uygulamada da görülebilir: algoritma karşılaştırma
tablosunda networkx sonucu ayrı bir satır olarak yer alır.

## Varsayımlar ve sınırlamalar

- Düzlem hesapları için basit eşdikdörtgen projeksiyon kullanılır (ilçe ölçeğinde hata ihmal edilebilir).
- Voronoi kuş uçuşu mesafeye dayanır, yol ağını ve Boğaz/deniz engelini bilmez.
- OSM'de "hastane" etiketli bazı tesisler poliklinik veya göz merkezidir; veri olduğu gibi kullanıldı.
