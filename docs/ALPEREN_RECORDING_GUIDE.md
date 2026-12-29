# Alperen Conversational Turkish Recording Guide (45–60 min)

Goal: Capture **45–60 minutes** of natural, expressive, conversational Turkish in **ONE consistent microphone/room session** so VoxCPM2 rank-32 LoRA + v4 Voice-Lock SFT + MMS Short-Utterance SFT learn your true voice (natural pauses, breaths, pitch dynamics, and `ö`-initial clarity) instead of flat read speech.

> **Why this matters:** `me_read` is only 15.5 min of read speech (`17.7 chars/s`, `~1.0 pause/sent`, `pitch_sd=3.16 st`, `timbre_z=1.16`). Both PatientDesk (Alania-2) and Freya showed that **session consistency** (same mic, same room, same distance) matters more than raw hours, and conversational speech with real pauses/breaths eliminates the robotic news-anchor cadence.

## Target Time Budget

| Section | Items | Target Pace | Est. Duration | Purpose |
|---|---:|---|---:|---|
| **1. Unscripted Monologues** | 40 prompts | 45–60 s each, think aloud naturally | 30–35 min | Natural breaths, pauses, fillers, wide pitch range |
| **2. Multi-Clause Conversational** | 60 sentences | Natural chat pace (~16–18 chars/s), honor `,` / `...` / `—` | 8–10 min | Clause pausing, questions, exclamations, 15 `ö`-initial sentences |
| **3. Short 1–3 Word Replies** | 50 replies | Crisp, natural conversational reaction | 3–4 min | Eliminates short-utterance collapse in Stage-3 SFT |
| **4. Numbers, Times, Dates & Tech** | 30 sentences | Read digits/acronyms naturally as spoken Turkish | 5–6 min | Ground-truth pronunciation for numbers, dates, units, acronyms |
| **Total** | **180 items** | **Single consistent mic/room** | **~46–55 min** | Complete Alperen conversational dataset |

## Mic, Room & Session Consistency Checklist

- [ ] **Format:** Mono WAV, **48 kHz / 24-bit** (or 48 kHz / 16-bit PCM). Never record to MP3/M4A.
- [ ] **Single Room & Acoustic Setup:** Choose a quiet, soft room (curtains, rug, closet/bookshelf behind you). Turn OFF AC, fans, fridge buzz, and computer notifications.
- [ ] **Fixed Mic Position:** Keep microphone **15–20 cm** from your mouth, slightly off-axis (~15°) with a pop filter. Do **NOT** change mic, gain knob, chair height, or room between sections.
- [ ] **Gain & Headroom:** Speak at normal conversational volume; set preamp gain so peaks hit **-18 dBFS to -12 dBFS** (never clip above -3 dBFS). Record 5 seconds of room silence at the start to verify noise floor (< -55 dBFS).
- [ ] **No Noise Suppression / No Auto-Gain:** Disable macOS Voice Isolation, Zoom/Discord filters, AGC, and heavy denoising — raw clean audio preserves the 3.2–12 kHz timbre bands (`exp/timbre.py`).
- [ ] **Delivery Style:** Talk like you are sending a voice note to a close friend, NOT reading an audiobook. Let natural micro-pauses, commas, and gentle breaths happen. Never rush.
- [ ] **Breaks & Hydration:** Keep room-temperature water nearby. Take a 3–5 minute break every 15 minutes so vocal timbre stays fresh — return to the exact same mic distance.
- [ ] **Mistakes:** If you stumble in Sections 2–4, pause 1 second and re-say the sentence cleanly (or re-record that clip).

---

## Section 1: 40 Unscripted Conversational Monologue Prompts (30–35 min)

*Read the prompt silently, then answer out loud for **45–60 seconds** in your own words. Pause, breathe, smile, and vary your intonation naturally. Transcribe afterward with Whisper (`large-v3-turbo`) + quick human check.*

01. `mono_01` *(tech)* — Bu Türkçe ses sentezi projesine neden başladığını ve en çok hangi aşamada şaşırdığını bir arkadaşına anlatır gibi anlat.
02. `mono_02` *(tech)* — Sıfırdan bir yapay zeka modeli eğitirken karşılaştığın en sinir bozucu bug'ı ve nasıl çözdüğünü anlat.
03. `mono_03` *(tech)* — Sence ses klonlama teknolojisi beş yıl içinde günlük hayatımızı nasıl değiştirecek? İyi ve kötü yanlarını konuş.
04. `mono_04` *(tech)* — Kod yazarken odaklanmak için uyguladığın rutin nedir? Müzik dinler misin, sessizlik mi tercih edersin?
05. `mono_05` *(tech)* — Birine hiç teknik jargon kullanmadan sinir ağlarının nasıl öğrendiğini anlatmaya çalış.
06. `mono_06` *(tech)* — Bugüne kadar kullandığın en iyi ve en kötü yazılım aracı hangisiydi? Neden öyle düşünüyorsun?
07. `mono_07` *(tech)* — Açık kaynak projelerin neden önemli olduğunu düşünüyorsun? Seni en çok etkileyen açık kaynak proje hangisi?
08. `mono_08` *(tech)* — Laptop'un bir anda bozulsa ve bir hafta bilgisayarsız kalsan o haftayı nasıl geçirirdin?
09. `mono_09` *(tech)* — Bir mobil uygulama tasarlama şansın olsa, tamamen kendi hayatını kolaylaştırmak için ne yapardın?
10. `mono_10` *(tech)* — Gece geç saatte çalışmak mı yoksa sabah erkenden kalkıp işleri bitirmek mi sana daha çok yarıyor?
11. `mono_11` *(daily)* — İdeal bir hafta sonu sabahını baştan sona anlat: kaçta kalkarsın, ne yersin, günün geri kalanı nasıl akar?
12. `mono_12` *(daily)* — Sabah kahvesi mi, demli çay mı? Hazırlama şeklini ve gün içindeki alışkanlığını anlat.
13. `mono_13` *(daily)* — Son zamanlarda seni gerçekten güldüren küçük bir günlük olayı detaylarıyla paylaş.
14. `mono_14` *(daily)* — Kalabalık bir şehirde yaşamanın sevdiğin ve tahammül edemediğin tarafları neler?
15. `mono_15` *(daily)* — Market alışverişine çıktığında listeye sadık kalır mısın, yoksa hiç planlamadığın şeylerle mi dönersin?
16. `mono_16` *(daily)* — Trafikte veya toplu taşımada uzun süre kaldığında kafanı dağıtmak için neler yaparsın?
17. `mono_17` *(daily)* — Evin en çok vakit geçirdiğin köşesini ve çalışma masanın üzerindeki dağınıklığı tarif et.
18. `mono_18` *(daily)* — Hangi mevsim sana daha iyi geliyor? Yağmurlu bir akşamla güneşli bir sabahı karşılaştır.
19. `mono_19` *(daily)* — Uyku düzenin bozulduğunda tekrar rayına oturtmak için neler deniyorsun, hangisi işe yarıyor?
20. `mono_20` *(daily)* — Telefon bildirimleriyle aran nasıl? Hangilerini direkt kapatıyorsun, hangileri mutlaka açık kalıyor?
21. `mono_21` *(food)* — Canın acayip acıktığında gözün kapalı yapabileceğin en pratik yemeğin tarifini adım adım anlat.
22. `mono_22` *(food)* — Çocukluğundan beri tadı aklından çıkmayan bir yemek ya da tatlı var mı? Nereden hatırlıyorsun?
23. `mono_23` *(food)* — Dışarıda yemek seçerken nelere dikkat edersin? Küçük esnaf lokantası mı, yeni nesil kafe mi?
24. `mono_24` *(food)* — Mutfakta başına gelen en komik yemek kazasını — yanan tencere, yanlış baharat gibi — anlat.
25. `mono_25` *(travel)* — Bugüne kadar gittiğin ve tekrar gitmek istediğin bir şehri veya kasabayı gözünde canlandırıp anlat.
26. `mono_26` *(travel)* — Tatil planlarken her saati önceden mi ayarlarsın, yoksa tamamen doğaçlama gezmeyi mi seversin?
27. `mono_27` *(travel)* — Uzun bir tren ya da otobüs yolculuğunda cam kenarında otururken aklından genelde neler geçer?
28. `mono_28` *(travel)* — Yurt dışında ya da Türkiye'de hiç bilmediğin bir yerde kaybolduğun bir anıyı anlat.
29. `mono_29` *(culture)* — Son izlediğin ve herkese gönül rahatlığıyla önereceğin bir filmi veya diziyi spoiler vermeden anlat.
30. `mono_30` *(culture)* — Müzik zevkin yıllar içinde nasıl değişti? Lisede dinlediklerinle bugün dinlediklerini kıyasla.
31. `mono_31` *(culture)* — Okuduğun bir kitaptan ya da izlediğin bir belgeselden aklında kalan ilginç bir fikri paylaş.
32. `mono_32` *(culture)* — Video oyunlarıyla veya masa oyunlarıyla aran nasıl? Arkadaşlarla oynarken en çok neye kızarsın?
33. `mono_33` *(stories)* — İlk defa tek başına önemli bir sorumluluk aldığın günü ve o anki heyecanını hatırlayıp anlat.
34. `mono_34` *(stories)* — Son anda iptal olan bir planın aslında çok daha güzel bir güne dönüştüğü bir anın oldu mu?
35. `mono_35` *(stories)* — Yeni bir alışkanlık kazanmaya çalışırken ilk hafta neden zorlandığını ve nasıl devam ettiğini anlat.
36. `mono_36` *(stories)* — Bir arkadaşına hiç beklemediği bir anda yardım ettiğin ya da onun sana yetiştiği bir günü anlat.
37. `mono_37` *(opinions)* — Sence insanın kendine ayırdığı boş zaman neden verimlilik kadar önemli? Kendi deneyiminden örnek ver.
38. `mono_38` *(opinions)* — Bir konuyu gerçekten öğrenmek için video izlemek mi, doküman okumak mı, yoksa direkt denemek mi daha etkili?
39. `mono_39` *(opinions)* — Eğer 18 yaşındaki haline sadece iki dakikalık bir sesli mesaj bırakabilsen, ona neler söylerdin?
40. `mono_40` *(opinions)* — Önümüzdeki bir yıl içinde mutlaka başarmak istediğin üç hedefi ve bunlara nasıl vakit ayıracağını anlat.

---

## Section 2: 60 Natural Multi-Clause Conversational Sentences (8–10 min)

*Read aloud naturally. Honor commas (`,`), ellipses (`...`), and em-dashes (`—`) with real 150–400 ms pauses. Items `mc_01`–`mc_15` start with `Ö` to anchor clean `ö`-initial articulation.*

01. `mc_01` *(o_initial)* — Önce biraz soluklanalım, sonra bütün planı masaya yatırıp sakince konuşuruz.
02. `mc_02` *(o_initial)* — Örneğin geçen hafta aldığımız kayıtlar, sessiz odada olunca bambaşka bir netliğe kavuştu.
03. `mc_03` *(o_initial)* — Özellikle akşam saatlerinde rüzgâr çıkınca, sahil tarafında yürümek acayip keyifli oluyor.
04. `mc_04` *(o_initial)* — Öğleden sonra vaktin kalırsa uğra, hem kahve içeriz hem de şu kodu birlikte gözden geçiririz.
05. `mc_05` *(o_initial)* — Önemli olan hızlı bitirmek değil — gerçekten içimize sinen, doğal bir sonuç çıkarabilmek.
06. `mc_06` *(o_initial)* — Öyle bir yağmur bastırdı ki, şemsiyeyi açmaya bile fırsat kalmadan sırılsıklam olduk!
07. `mc_07` *(o_initial)* — Özetle şunu demek istiyorum: veriyi temiz tutmadan, modeli büyütmenin pek bir anlamı yok.
08. `mc_08` *(o_initial)* — Ödemeyi dün akşam hallettim, ama makbuz hâlâ e-posta kutuma düşmedi nedense.
09. `mc_09` *(o_initial)* — Öğrencilik yıllarında sabaha kadar ders çalışırdık, şimdi gece yarısı gözlerim kapanıyor.
10. `mc_10` *(o_initial)* — Özgürce deneme yapabilmek güzel, fakat bütçeyi de gözden kaçırmamak lazım, değil mi?
11. `mc_11` *(o_initial)* — Önümüzdeki pazartesi erkenden yola çıkacağız... tabii bavulları pazar gecesi bitirebilirsek.
12. `mc_12` *(o_initial)* — Önerin kulağa çok mantıklı geliyor, ama önce küçük bir testte deneyip etkisini görmek isterim.
13. `mc_13` *(o_initial)* — Öylesine bir bakayım diye açtım, bir de baktım ki iki saat geçmiş bile!
14. `mc_14` *(o_initial)* — Ölçümler doğru görünüyor, yine de kendi kulağımızla dinlemeden kesin karar vermeyelim.
15. `mc_15` *(o_initial)* — Önceden haber verseydin seni duraktan alırdım, bu soğukta hiç yürümemiş olurdun.
16. `mc_16` *(comma)* — Aslında başta ben de pek emin değildim, ama birkaç örnek dinleyince farkı hemen anladım.
17. `mc_17` *(comma)* — Bir saniye dur, pencereyi kapatayım da dışarıdaki araba gürültüsü kayda girmesin.
18. `mc_18` *(comma)* — Doğruyu söylemek gerekirse, bu kadar kısa sürede bu seviyeye geleceğimizi hiç tahmin etmezdim.
19. `mc_19` *(comma)* — Toplantıyı ertelemek zorunda kaldık, çünkü sunumdaki grafiklerin yarısı henüz hazır değildi.
20. `mc_20` *(comma)* — Bak şöyle yapalım: önce kayıtları temizleyelim, ardından kısa cümleleri ayrı klasöre alalım.
21. `mc_21` *(ellipsis)* — Şey... adını bir türlü çıkaramadım, hani geçen yaz Kadıköy'de gittiğimiz ufak kahveci vardı ya.
22. `mc_22` *(ellipsis)* — Bilmiyorum ki... sanki biraz daha yavaş konuşunca sesin rengi çok daha sıcak geliyor.
23. `mc_23` *(ellipsis)* — Neyse, olan oldu artık... bundan sonra her değişikliği küçük adımlarla test edip ilerleriz.
24. `mc_24` *(ellipsis)* — Düşündüm de... belki de hiç acele etmeden, hafta sonu sakin kafayla baştan kurmalıyız.
25. `mc_25` *(emdash)* — Mikrofonu hiç kıpırdatma — ufak bir açı farkı bile tınıyı tamamen değiştirebiliyor.
26. `mc_26` *(emdash)* — O kadar uğraştık — günlerce grafik çizdik, deney yaptık — ama sonunda taşlar yerine oturdu.
27. `mc_27` *(emdash)* — Bazen en iyi çözüm yeni özellik eklemek değil — gereksiz karmaşıklığı sadeleştirmektir.
28. `mc_28` *(emdash)* — Kapıdan çıktığım an fark ettim — anahtarları yine masanın üstünde unutmuşum!
29. `mc_29` *(question)* — Sence bu iki kayıt arasında hangisi daha samimi duruyor, birincisi mi yoksa ikincisi mi?
30. `mc_30` *(question)* — Yarın öğlene kadar vakit ayırabilir misin, yoksa çarşambaya bırakmamız daha mı rahat olur?
31. `mc_31` *(question)* — Gerçekten bütün gece uyumayıp o hataları tek tek mi ayıkladın, nasıl dayandın?
32. `mc_32` *(question)* — Peki diyelim ki modeli küçülttük, o zaman telaffuz kalitesinden ödün vermiş olmaz mıyız?
33. `mc_33` *(question)* — Hangi yoldan gidersek trafiğe daha az takılırız, sahilden mi yoksa çevre yolundan mı?
34. `mc_34` *(question)* — Kusura bakma ama az önce söylediğin kısmı tam duyamadım, bir daha tekrarlar mısın?
35. `mc_35` *(question)* — Akşam ne yesek diye düşünüyorum, eve giderken sıcak bir çorba mı alsak?
36. `mc_36` *(question)* — Bu ayarları kaydetmeden kapatırsan bütün emeğin boşa gitmez mi, emin misin?
37. `mc_37` *(exclamation)* — İnanamıyorum, az önce tek seferde çalıştı ve hiç takılmadan sonuna kadar okudu!
38. `mc_38` *(exclamation)* — Dur sakın o kabloyu çekme, yedekleme işlemi hâlâ devam ediyor!
39. `mc_39` *(exclamation)* — Vay be, bu ses gerçekten tıpkı benim normal sohbet tonum gibi çıkmış!
40. `mc_40` *(exclamation)* — Hadi ya, demek bu yüzden sabahki bütün ölçümler garip çıkıyormuş!
41. `mc_41` *(exclamation)* — Harika haber, o zaman yarın sabah erkenden kutlama kahvesi benden!
42. `mc_42` *(exclamation)* — Aman dikkat et, çay fincanı bilgisayarın klavyesine çok yakın duruyor!
43. `mc_43` *(comma)* — Bazen insan ne kadar plan yaparsa yapsın, günün akışı kendi yolunu çiziyor.
44. `mc_44` *(comma)* — Eğer dosya boyutu çok büyürse, önce buluta yedekleyip sonra yerelden temizleriz.
45. `mc_45` *(comma)* — Uzun cümlelerde nefes payı bırakınca, dinleyen kişi yorulmadan rahatça takip edebiliyor.
46. `mc_46` *(comma)* — Dün akşamki yürüyüş o kadar iyi geldi ki, eve döndüğümde bütün yorgunluğum geçmişti.
47. `mc_47` *(comma)* — Kütüphanede çalışmayı seviyorum, ama bazen kulaklığımı takıp kafede oturmak daha iyi açıyor.
48. `mc_48` *(comma)* — Şu an elimizdeki veriler fena değil, ancak doğal duraklamaları artırırsak kalite katlanacak.
49. `mc_49` *(comma)* — Konuyu dağıtmak istemem ama, geçen gün bahsettiğin o belgeseli dün gece izledim.
50. `mc_50` *(comma)* — İlk denemede mükemmel olmasını beklemiyoruz, yeter ki doğru yönde ilerlediğimizi görelim.
51. `mc_51` *(comma)* — Saat bayağı geç olmuş, istersen kalan notları yarın sabah dinç kafayla tamamlayalım.
52. `mc_52` *(comma)* — Kardeşim arayıp sürpriz yapınca, akşamki bütün programımı bir anda değiştirdim.
53. `mc_53` *(comma)* — Hava raporunda güneşli gösteriyordu, ama dışarı çıkarken ince bir ceket almakta fayda var.
54. `mc_54` *(comma)* — Bana kalırsa kullanıcı arayüzü ne kadar sade olursa, insan o kadar severek kullanıyor.
55. `mc_55` *(comma)* — Kayıt sırasında arada bir yudum su içersen, boğazın kurumadan tempoyu sabit tutarsın.
56. `mc_56` *(comma)* — Biletleri önceden aldığımız iyi oldu, yoksa bayram haftası yer bulmak imkânsızlaşıyor.
57. `mc_57` *(comma)* — Teknik olarak her şey mümkün görünüyor, ama önemli olan pratikte ne kadar sorunsuz çalıştığı.
58. `mc_58` *(comma)* — Yemeğin tuzu biraz eksik kalmış sanki, yine de sosuyla birlikte tadı gayet güzel olmuş.
59. `mc_59` *(comma)* — Aklına yeni bir fikir gelirse hemen yaz, sonra insan yoğunlukta unutup gidiyor.
60. `mc_60` *(comma)* — Son olarak şunu ekleyeyim: sabırlı olursak, birkaç hafta içinde gerçekten gurur duyacağımız bir ses çıkacak.

---

## Section 3: 50 Short 1–3 Word Conversational Replies (3–4 min)

*Say each reply as a standalone natural reaction with 0.5 s quiet margin before and after.*

01. `sh_01` — Tamam.
02. `sh_02` — Bir dakika.
03. `sh_03` — Aynen ya.
04. `sh_04` — Ciddi misin?
05. `sh_05` — Olur tabii.
06. `sh_06` — Harika!
07. `sh_07` — Öyle mi?
08. `sh_08` — Ne zaman?
09. `sh_09` — Boş ver.
10. `sh_10` — Hadi ya!
11. `sh_11` — Anladım.
12. `sh_12` — Kesinlikle.
13. `sh_13` — Sanmıyorum.
14. `sh_14` — Bence de.
15. `sh_15` — Çok iyi!
16. `sh_16` — Hemen geliyorum.
17. `sh_17` — Sorun değil.
18. `sh_18` — Merak etme.
19. `sh_19` — Haklısın.
20. `sh_20` — Bakalım.
21. `sh_21` — Neden ki?
22. `sh_22` — Olabilir.
23. `sh_23` — Süper!
24. `sh_24` — Rica ederim.
25. `sh_25` — Teşekkürler.
26. `sh_26` — Görüşürüz.
27. `sh_27` — İyi geceler.
28. `sh_28` — Günaydın!
29. `sh_29` — Kolay gelsin.
30. `sh_30` — Eline sağlık.
31. `sh_31` — Afiyet olsun.
32. `sh_32` — Geçmiş olsun.
33. `sh_33` — Tebrikler!
34. `sh_34` — Kusura bakma.
35. `sh_35` — Fark etmez.
36. `sh_36` — Acelesi yok.
37. `sh_37` — Bittim ya.
38. `sh_38` — İnanılmaz!
39. `sh_39` — Şaka yapıyorsun!
40. `sh_40` — Emin misin?
41. `sh_41` — Önemli değil.
42. `sh_42` — Önce sen.
43. `sh_43` — Bir saniye.
44. `sh_44` — Çok mantıklı.
45. `sh_45` — Hemen bakıyorum.
46. `sh_46` — Haber ver.
47. `sh_47` — İyi fikir.
48. `sh_48` — Yok artık!
49. `sh_49` — Nasıl yani?
50. `sh_50` — Anlaştık.

---

## Section 4: 30 Numbers, Times, Dates, Acronyms & Tech Sentences (5–6 min)

*Speak naturally as you would say them in Turkish conversation (e.g., `14:30'da` → "on dört otuzda", `%4,2` → "yüzde dört virgül iki", `TÜBİTAK` → "Tübitak").*

01. `nt_01` — Toplantımız 29 Aralık 2026 Salı günü saat 14:30'da başlayacak.
02. `nt_02` — Yeni modelin hata oranı %4,2'ye düştü, hızı ise neredeyse 3 kat arttı.
03. `nt_03` — Fatura toplamı KDV dahil 1.450 TL tuttu, yarısını kartla ödedim.
04. `nt_04` — Dosyayı 48 kHz ve 24 bit WAV formatında dışa aktarınca boyutu 320 MB oldu.
05. `nt_05` — Sabah 07:15 uçağına yetişmek için en geç 05:30'da evden çıkmamız lazım.
06. `nt_06` — Bu proje için TÜBİTAK'a yapılan başvuru, 15 Ekim 2025 tarihinde onaylandı.
07. `nt_07` — SGK ve e-Devlet sistemindeki bakım çalışması gece 02:00 ile 04:00 arasında sürecek.
08. `nt_08` — TBMM'de görüşülen yeni düzenleme, 1 Ocak 2027 itibarıyla yürürlüğe girecek.
09. `nt_09` — TRT radyosundaki canlı yayın her cuma saat 21:00'de başlıyor.
10. `nt_10` — YKS sonuçları açıklandığında ilk 5.000 içine girmek beni acayip mutlu etmişti.
11. `nt_11` — Doktor sabah akşam 500 mg tablet önerdi, bol suyla içmeyi unutma dedi.
12. `nt_12` — Koşuda 10,5 km mesafeyi 54 dakika 20 saniyede bitirip kendi rekorumu kırdım.
13. `nt_13` — Buzdolabında 250 gr peynir, 1,5 litre süt ve 6 tane yumurta kalmış.
14. `nt_14` — Yeni ekran kartı 24 GB VRAM ile geliyor, fiyatı ise yaklaşık 1.200 dolar.
15. `nt_15` — Avrupa seyahati için bütçeyi 850 Euro olarak belirledik, otel dahil.
16. `nt_16` — Python 3.12 ortamında PyTorch kurduktan sonra bütün testler 12 saniyede geçti.
17. `nt_17` — GitHub deposundaki v2 dalına yeni commit attım, pull request açılmaya hazır.
18. `nt_18` — Docker konteyneri 8080 portunda çalışıyor, API isteği 45 milisaniyede dönüyor.
19. `nt_19` — Bluetooth kulaklığın şarjı %15'e inmiş, toplantıdan önce USB-C kablosunu takayım.
20. `nt_20` — Spotify çalma listesini WhatsApp grubuna attım, YouTube linki de hemen altında.
21. `nt_21` — İstanbul'dan Ankara'ya hızlı trenle yolculuk 4 saat 15 dakika sürüyor.
22. `nt_22` — Bugün hava sıcaklığı 3,5 dereceye kadar düştü, gece eksi 2 derece bekleniyor.
23. `nt_23` — Bina 12 katlı, bizim ofis ise 7. katta, asansörden çıkınca sağdaki 3. kapı.
24. `nt_24` — Anket sonuçlarına göre katılımcıların %78'i doğal duraklamalı sesi tercih etti.
25. `nt_25` — Sipariş numaram 408-921, kargo takibinde 18:45'te dağıtıma çıktığı yazıyor.
26. `nt_26` — Google Drive klasöründe 2 TB alan açtık, bütün eğitim önbelleği oraya gidiyor.
27. `nt_27` — L4 GPU saatte 2,73 birim harcarken, A100 saatte 13,10 birim tüketiyor.
28. `nt_28` — Ölçümlerde 3,2 ile 4,7 kHz arasındaki bandın 7,4 dB düştüğünü tespit ettik.
29. `nt_29` — Cumhuriyetin 100. yılı kutlamalarında meydanda 150.000'den fazla kişi toplandı.
30. `nt_30` — İndirim koduyla toplam tutardan %25 düştü, net ödeme 899,90 TL oldu.

---

## Post-Recording Verification & Pipeline Commands

```bash
# 1. Confirm zero overlap with Freya-TR-Eval, Antalia-eval, and me_read/val
python3 -m pipeline.recording_script_alperen --check-leak

# 2. Export recorder sentences.json for Sections 2-4
python3 -m pipeline.recording_script_alperen --export-json me_conv/sentences.json

# 3. Prepare calibrated VoxCPM2 rank-32 LoRA (merges me_read + me_conv, 48 kHz out, 200-400 steps)
python3 -m pipeline.distill_v2 --me $D/me_raw --conv_me $D/me_conv --out $D/voxcpm2_lora --prep_lora /content/VoxCPM2

# 4. Run Distillation v2 (Best-of-3 Naturalness-First, 11-band timbre_z + clip-start + pause gates + AudioVAE2 cache)
python3 -m pipeline.distill_v2 --me $D/me_raw --conv_me $D/me_conv --lora $D/voxcpm2_lora/ckpt/latest \
    --out $D/me_distill_v2 --n 3000 --k 3 --out_sr 48000 --cache_audiovae2

# 5. Mine 1-3 word short utterances (0.35-1.60 s) via MMS forced alignment + AudioVAE2 cache for Stage-3 SFT
python3 -m pipeline.short_utterances --in_dir $D/me_raw $D/me_conv $D/me_distill_v2 --out $D/me_short_sft --cache_audiovae2
```
