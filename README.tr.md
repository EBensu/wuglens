# WugLens

Sıfırdan yazılmış küçük bir Türkçe dil modeli ve şu sorunun sınavı: model ünlü uyumunu mu öğrendi, yoksa yalnızca okuduğu kelimeleri mi ezberledi?

**[Tarayıcıda dene](https://ebensu.github.io/wuglens/)** · [English README](README.md)

![Uydurma bir kelimenin ekleri ve modelin içinden çevrilen kural](docs/demo.gif)

1958'de Jean Berko, çocuklara "wug" adlı bir yaratık gösterip iki tanesine ne denir diye sordu. "Wugs" diyen çocuk kuralı biliyordur, çünkü bu kelimeyi daha önce duymuş olamaz. WugLens aynı türden soruyu Türkçe bir dil modeline soruyor, sonra cevabı modelin içinde arıyor.

Türkçede ekin ünlüsü, kelimenin son ünlüsüne uyar: *evler*, ama *okullar*. Model 1.815.744 parametreli, harf düzeyinde çalışan bir transformer. Yaklaşık 24 milyon harflik Türkçe cümle okudu; bu kural ona hiç söylenmedi. Ardından *bekom* gibi, eğitim metninde hiç geçmeyen 400 uydurma kelimeye yedi ek getirmesi istendi.

## Sonuçlar

Transformer sayıları üç ayrı eğitimin ortalaması.

- **Kuralı uyguluyor.** Doğru eki %92,1 oranında seçiyor (rastgele seçim %28,6). Bu tek başına pek bir şey kanıtlamaz: yalnızca harf dizilerini sayan 7-gram modeli de %91,8 yapıyor.
- **Nereye bakacağını kendisi buluyor.** Ünlü ile ek arasına iki sessiz harf girince 7-gram %42,3 düzeyine düşüyor, transformer %96,9 düzeyinde kalıyor. Son ünlü eline verilen bir sayma modeli de orada %100,0 yapıyor; transformer'a ise bu bilgi verilmedi.
- **Doğru harfe dayanıyor.** Son ünlü gizlenince doğruluk %31,6 oluyor. İlk ünlü gizlenince %89,8.
- **Kural içeriden çevrilebiliyor.** Modelin içindeki tek bir yön itilince, kelime hiç değişmeden eklerin %98,2 kadarı karşı ünlü grubuna geçiyor. Aynı büyüklükte rastgele bir itmede bu oran %6,2.
- **İki yön dört ünlüye de ulaşıyor.** Yuvarlaklığın ayrı bir yönü var. İkisi birlikte itilince model istenen ünlüye (*ı, i, u, ü*), o ünlüyü normalde almayacak kelimelerde bile %77,1 oranında gidiyor; rastgele itmede bu %7,1.
- **Boyut kuralı değil, hafızayı güçlendiriyor.** Küçük model uydurma kelimelerde %93,6, ama *saatler* gibi 15 kural dışı çoğulun ortalama 2,3 tanesini biliyor; büyük model 13,7 tanesini.
- **Kendi uydurduğu kelimelerde de kuralın izi var.** Modelin uydurduğu 1761 yeni kelimenin %57,8 kadarında ünlülerin hepsi ince ya da hepsi kalın. Gerçek kelimelerde bu oran %73,6, ünlüler karıştırılınca %28,5.
- **İkinci kural yarım öğrenilmiş.** Ünsüz yumuşaması (*kitap, kitabı*) iki heceli uydurma kelimelerde %76,2 oranında uygulanıyor.

Tablolar, yöntem, ilgili çalışmalar, çalıştırma adımları ve sınırlılıklar [İngilizce README](README.md) içinde.

## Lisans

Kaynak kod yalnızca görüntüleme amacıyla paylaşılmıştır, açık kaynak değildir. Bkz. [LICENSE](LICENSE). Model ağırlıkları için de aynı koşullar geçerlidir.

Üçüncü taraf materyaller kendi lisanslarına tabidir. Eğitim metni Common Voice'un CC0 lisanslı Türkçe cümleleri; repoda saklanmaz. Yazı tipi Gabarito, SIL OFL 1.1. Ayrıntılar [DATA_LICENSE](DATA_LICENSE) dosyasında.
