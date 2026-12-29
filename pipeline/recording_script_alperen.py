"""Alperen 45–60 min Conversational Turkish Recording Script & Leak Verification Tool.

Single source of truth for `docs/ALPEREN_RECORDING_GUIDE.md`:
  - Section 1: 40 unscripted conversational monologue prompts (tech, daily life, stories)
  - Section 2: 60 natural multi-clause conversational Turkish sentences (commas, ellipses,
               em-dashes, questions, exclamations, and 15 `ö`-initial sentences)
  - Section 3: 50 short 1–3 word conversational replies ("Tamam.", "Bir dakika.", "Aynen ya.", ...)
  - Section 4: 30 numbers / times / dates / acronyms / foreign-word Turkish sentences

CLI usage:
  python3 -m pipeline.recording_script_alperen --check-leak
  python3 -m pipeline.recording_script_alperen --check-leak --offline
  python3 -m pipeline.recording_script_alperen --export-json /tmp/alperen_conv_sentences.json
  python3 -m pipeline.recording_script_alperen --write-guide docs/ALPEREN_RECORDING_GUIDE.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeline.core import LeakCheck, plain  # noqa: E402
from pipeline.distill_v2 import HELD_OUT_ME_VAL, antalia_eval_sentences, build_leak_check  # noqa: E402

# ---------------------------------------------------------------- Section 1: 40 Unscripted Monologue Prompts
# Target: 45-60 seconds per prompt (~30-35 min total). Speak naturally to a friend; pause, breathe, think aloud.
SECTION_1_MONOLOGUES: list[dict[str, str]] = [
    {"id": "mono_01", "topic": "tech", "prompt": "Bu Türkçe ses sentezi projesine neden başladığını ve en çok hangi aşamada şaşırdığını bir arkadaşına anlatır gibi anlat."},
    {"id": "mono_02", "topic": "tech", "prompt": "Sıfırdan bir yapay zeka modeli eğitirken karşılaştığın en sinir bozucu bug'ı ve nasıl çözdüğünü anlat."},
    {"id": "mono_03", "topic": "tech", "prompt": "Sence ses klonlama teknolojisi beş yıl içinde günlük hayatımızı nasıl değiştirecek? İyi ve kötü yanlarını konuş."},
    {"id": "mono_04", "topic": "tech", "prompt": "Kod yazarken odaklanmak için uyguladığın rutin nedir? Müzik dinler misin, sessizlik mi tercih edersin?"},
    {"id": "mono_05", "topic": "tech", "prompt": "Birine hiç teknik jargon kullanmadan sinir ağlarının nasıl öğrendiğini anlatmaya çalış."},
    {"id": "mono_06", "topic": "tech", "prompt": "Bugüne kadar kullandığın en iyi ve en kötü yazılım aracı hangisiydi? Neden öyle düşünüyorsun?"},
    {"id": "mono_07", "topic": "tech", "prompt": "Açık kaynak projelerin neden önemli olduğunu düşünüyorsun? Seni en çok etkileyen açık kaynak proje hangisi?"},
    {"id": "mono_08", "topic": "tech", "prompt": "Laptop'un bir anda bozulsa ve bir hafta bilgisayarsız kalsan o haftayı nasıl geçirirdin?"},
    {"id": "mono_09", "topic": "tech", "prompt": "Bir mobil uygulama tasarlama şansın olsa, tamamen kendi hayatını kolaylaştırmak için ne yapardın?"},
    {"id": "mono_10", "topic": "tech", "prompt": "Gece geç saatte çalışmak mı yoksa sabah erkenden kalkıp işleri bitirmek mi sana daha çok yarıyor?"},
    {"id": "mono_11", "topic": "daily", "prompt": "İdeal bir hafta sonu sabahını baştan sona anlat: kaçta kalkarsın, ne yersin, günün geri kalanı nasıl akar?"},
    {"id": "mono_12", "topic": "daily", "prompt": "Sabah kahvesi mi, demli çay mı? Hazırlama şeklini ve gün içindeki alışkanlığını anlat."},
    {"id": "mono_13", "topic": "daily", "prompt": "Son zamanlarda seni gerçekten güldüren küçük bir günlük olayı detaylarıyla paylaş."},
    {"id": "mono_14", "topic": "daily", "prompt": "Kalabalık bir şehirde yaşamanın sevdiğin ve tahammül edemediğin tarafları neler?"},
    {"id": "mono_15", "topic": "daily", "prompt": "Market alışverişine çıktığında listeye sadık kalır mısın, yoksa hiç planlamadığın şeylerle mi dönersin?"},
    {"id": "mono_16", "topic": "daily", "prompt": "Trafikte veya toplu taşımada uzun süre kaldığında kafanı dağıtmak için neler yaparsın?"},
    {"id": "mono_17", "topic": "daily", "prompt": "Evin en çok vakit geçirdiğin köşesini ve çalışma masanın üzerindeki dağınıklığı tarif et."},
    {"id": "mono_18", "topic": "daily", "prompt": "Hangi mevsim sana daha iyi geliyor? Yağmurlu bir akşamla güneşli bir sabahı karşılaştır."},
    {"id": "mono_19", "topic": "daily", "prompt": "Uyku düzenin bozulduğunda tekrar rayına oturtmak için neler deniyorsun, hangisi işe yarıyor?"},
    {"id": "mono_20", "topic": "daily", "prompt": "Telefon bildirimleriyle aran nasıl? Hangilerini direkt kapatıyorsun, hangileri mutlaka açık kalıyor?"},
    {"id": "mono_21", "topic": "food", "prompt": "Canın acayip acıktığında gözün kapalı yapabileceğin en pratik yemeğin tarifini adım adım anlat."},
    {"id": "mono_22", "topic": "food", "prompt": "Çocukluğundan beri tadı aklından çıkmayan bir yemek ya da tatlı var mı? Nereden hatırlıyorsun?"},
    {"id": "mono_23", "topic": "food", "prompt": "Dışarıda yemek seçerken nelere dikkat edersin? Küçük esnaf lokantası mı, yeni nesil kafe mi?"},
    {"id": "mono_24", "topic": "food", "prompt": "Mutfakta başına gelen en komik yemek kazasını — yanan tencere, yanlış baharat gibi — anlat."},
    {"id": "mono_25", "topic": "travel", "prompt": "Bugüne kadar gittiğin ve tekrar gitmek istediğin bir şehri veya kasabayı gözünde canlandırıp anlat."},
    {"id": "mono_26", "topic": "travel", "prompt": "Tatil planlarken her saati önceden mi ayarlarsın, yoksa tamamen doğaçlama gezmeyi mi seversin?"},
    {"id": "mono_27", "topic": "travel", "prompt": "Uzun bir tren ya da otobüs yolculuğunda cam kenarında otururken aklından genelde neler geçer?"},
    {"id": "mono_28", "topic": "travel", "prompt": "Yurt dışında ya da Türkiye'de hiç bilmediğin bir yerde kaybolduğun bir anıyı anlat."},
    {"id": "mono_29", "topic": "culture", "prompt": "Son izlediğin ve herkese gönül rahatlığıyla önereceğin bir filmi veya diziyi spoiler vermeden anlat."},
    {"id": "mono_30", "topic": "culture", "prompt": "Müzik zevkin yıllar içinde nasıl değişti? Lisede dinlediklerinle bugün dinlediklerini kıyasla."},
    {"id": "mono_31", "topic": "culture", "prompt": "Okuduğun bir kitaptan ya da izlediğin bir belgeselden aklında kalan ilginç bir fikri paylaş."},
    {"id": "mono_32", "topic": "culture", "prompt": "Video oyunlarıyla veya masa oyunlarıyla aran nasıl? Arkadaşlarla oynarken en çok neye kızarsın?"},
    {"id": "mono_33", "topic": "stories", "prompt": "İlk defa tek başına önemli bir sorumluluk aldığın günü ve o anki heyecanını hatırlayıp anlat."},
    {"id": "mono_34", "topic": "stories", "prompt": "Son anda iptal olan bir planın aslında çok daha güzel bir güne dönüştüğü bir anın oldu mu?"},
    {"id": "mono_35", "topic": "stories", "prompt": "Yeni bir alışkanlık kazanmaya çalışırken ilk hafta neden zorlandığını ve nasıl devam ettiğini anlat."},
    {"id": "mono_36", "topic": "stories", "prompt": "Bir arkadaşına hiç beklemediği bir anda yardım ettiğin ya da onun sana yetiştiği bir günü anlat."},
    {"id": "mono_37", "topic": "opinions", "prompt": "Sence insanın kendine ayırdığı boş zaman neden verimlilik kadar önemli? Kendi deneyiminden örnek ver."},
    {"id": "mono_38", "topic": "opinions", "prompt": "Bir konuyu gerçekten öğrenmek için video izlemek mi, doküman okumak mı, yoksa direkt denemek mi daha etkili?"},
    {"id": "mono_39", "topic": "opinions", "prompt": "Eğer 18 yaşındaki haline sadece iki dakikalık bir sesli mesaj bırakabilsen, ona neler söylerdin?"},
    {"id": "mono_40", "topic": "opinions", "prompt": "Önümüzdeki bir yıl içinde mutlaka başarmak istediğin üç hedefi ve bunlara nasıl vakit ayıracağını anlat."},
]

# ---------------------------------------------------------------- Section 2: 60 Multi-Clause Conversational Sentences
# Includes commas, ellipses (...), em-dashes (—), questions (?), exclamations (!), and 15 `ö`-initial sentences!
SECTION_2_MULTI_CLAUSE: list[dict[str, str]] = [
    # --- 15 `ö`-initial sentences (directly cures VoxCPM2's 74% ö-initial phantom-syllable bug!) ---
    {"id": "mc_01", "tag": "o_initial", "text": "Önce biraz soluklanalım, sonra bütün planı masaya yatırıp sakince konuşuruz."},
    {"id": "mc_02", "tag": "o_initial", "text": "Örneğin geçen hafta aldığımız kayıtlar, sessiz odada olunca bambaşka bir netliğe kavuştu."},
    {"id": "mc_03", "tag": "o_initial", "text": "Özellikle akşam saatlerinde rüzgâr çıkınca, sahil tarafında yürümek acayip keyifli oluyor."},
    {"id": "mc_04", "tag": "o_initial", "text": "Öğleden sonra vaktin kalırsa uğra, hem kahve içeriz hem de şu kodu birlikte gözden geçiririz."},
    {"id": "mc_05", "tag": "o_initial", "text": "Önemli olan hızlı bitirmek değil — gerçekten içimize sinen, doğal bir sonuç çıkarabilmek."},
    {"id": "mc_06", "tag": "o_initial", "text": "Öyle bir yağmur bastırdı ki, şemsiyeyi açmaya bile fırsat kalmadan sırılsıklam olduk!"},
    {"id": "mc_07", "tag": "o_initial", "text": "Özetle şunu demek istiyorum: veriyi temiz tutmadan, modeli büyütmenin pek bir anlamı yok."},
    {"id": "mc_08", "tag": "o_initial", "text": "Ödemeyi dün akşam hallettim, ama makbuz hâlâ e-posta kutuma düşmedi nedense."},
    {"id": "mc_09", "tag": "o_initial", "text": "Öğrencilik yıllarında sabaha kadar ders çalışırdık, şimdi gece yarısı gözlerim kapanıyor."},
    {"id": "mc_10", "tag": "o_initial", "text": "Özgürce deneme yapabilmek güzel, fakat bütçeyi de gözden kaçırmamak lazım, değil mi?"},
    {"id": "mc_11", "tag": "o_initial", "text": "Önümüzdeki pazartesi erkenden yola çıkacağız... tabii bavulları pazar gecesi bitirebilirsek."},
    {"id": "mc_12", "tag": "o_initial", "text": "Önerin kulağa çok mantıklı geliyor, ama önce küçük bir testte deneyip etkisini görmek isterim."},
    {"id": "mc_13", "tag": "o_initial", "text": "Öylesine bir bakayım diye açtım, bir de baktım ki iki saat geçmiş bile!"},
    {"id": "mc_14", "tag": "o_initial", "text": "Ölçümler doğru görünüyor, yine de kendi kulağımızla dinlemeden kesin karar vermeyelim."},
    {"id": "mc_15", "tag": "o_initial", "text": "Önceden haber verseydin seni duraktan alırdım, bu soğukta hiç yürümemiş olurdun."},
    # --- 45 natural conversational multi-clause sentences ---
    {"id": "mc_16", "tag": "comma", "text": "Aslında başta ben de pek emin değildim, ama birkaç örnek dinleyince farkı hemen anladım."},
    {"id": "mc_17", "tag": "comma", "text": "Bir saniye dur, pencereyi kapatayım da dışarıdaki araba gürültüsü kayda girmesin."},
    {"id": "mc_18", "tag": "comma", "text": "Doğruyu söylemek gerekirse, bu kadar kısa sürede bu seviyeye geleceğimizi hiç tahmin etmezdim."},
    {"id": "mc_19", "tag": "comma", "text": "Toplantıyı ertelemek zorunda kaldık, çünkü sunumdaki grafiklerin yarısı henüz hazır değildi."},
    {"id": "mc_20", "tag": "comma", "text": "Bak şöyle yapalım: önce kayıtları temizleyelim, ardından kısa cümleleri ayrı klasöre alalım."},
    {"id": "mc_21", "tag": "ellipsis", "text": "Şey... adını bir türlü çıkaramadım, hani geçen yaz Kadıköy'de gittiğimiz ufak kahveci vardı ya."},
    {"id": "mc_22", "tag": "ellipsis", "text": "Bilmiyorum ki... sanki biraz daha yavaş konuşunca sesin rengi çok daha sıcak geliyor."},
    {"id": "mc_23", "tag": "ellipsis", "text": "Neyse, olan oldu artık... bundan sonra her değişikliği küçük adımlarla test edip ilerleriz."},
    {"id": "mc_24", "tag": "ellipsis", "text": "Düşündüm de... belki de hiç acele etmeden, hafta sonu sakin kafayla baştan kurmalıyız."},
    {"id": "mc_25", "tag": "emdash", "text": "Mikrofonu hiç kıpırdatma — ufak bir açı farkı bile tınıyı tamamen değiştirebiliyor."},
    {"id": "mc_26", "tag": "emdash", "text": "O kadar uğraştık — günlerce grafik çizdik, deney yaptık — ama sonunda taşlar yerine oturdu."},
    {"id": "mc_27", "tag": "emdash", "text": "Bazen en iyi çözüm yeni özellik eklemek değil — gereksiz karmaşıklığı sadeleştirmektir."},
    {"id": "mc_28", "tag": "emdash", "text": "Kapıdan çıktığım an fark ettim — anahtarları yine masanın üstünde unutmuşum!"},
    {"id": "mc_29", "tag": "question", "text": "Sence bu iki kayıt arasında hangisi daha samimi duruyor, birincisi mi yoksa ikincisi mi?"},
    {"id": "mc_30", "tag": "question", "text": "Yarın öğlene kadar vakit ayırabilir misin, yoksa çarşambaya bırakmamız daha mı rahat olur?"},
    {"id": "mc_31", "tag": "question", "text": "Gerçekten bütün gece uyumayıp o hataları tek tek mi ayıkladın, nasıl dayandın?"},
    {"id": "mc_32", "tag": "question", "text": "Peki diyelim ki modeli küçülttük, o zaman telaffuz kalitesinden ödün vermiş olmaz mıyız?"},
    {"id": "mc_33", "tag": "question", "text": "Hangi yoldan gidersek trafiğe daha az takılırız, sahilden mi yoksa çevre yolundan mı?"},
    {"id": "mc_34", "tag": "question", "text": "Kusura bakma ama az önce söylediğin kısmı tam duyamadım, bir daha tekrarlar mısın?"},
    {"id": "mc_35", "tag": "question", "text": "Akşam ne yesek diye düşünüyorum, eve giderken sıcak bir çorba mı alsak?"},
    {"id": "mc_36", "tag": "question", "text": "Bu ayarları kaydetmeden kapatırsan bütün emeğin boşa gitmez mi, emin misin?"},
    {"id": "mc_37", "tag": "exclamation", "text": "İnanamıyorum, az önce tek seferde çalıştı ve hiç takılmadan sonuna kadar okudu!"},
    {"id": "mc_38", "tag": "exclamation", "text": "Dur sakın o kabloyu çekme, yedekleme işlemi hâlâ devam ediyor!"},
    {"id": "mc_39", "tag": "exclamation", "text": "Vay be, bu ses gerçekten tıpkı benim normal sohbet tonum gibi çıkmış!"},
    {"id": "mc_40", "tag": "exclamation", "text": "Hadi ya, demek bu yüzden sabahki bütün ölçümler garip çıkıyormuş!"},
    {"id": "mc_41", "tag": "exclamation", "text": "Harika haber, o zaman yarın sabah erkenden kutlama kahvesi benden!"},
    {"id": "mc_42", "tag": "exclamation", "text": "Aman dikkat et, çay fincanı bilgisayarın klavyesine çok yakın duruyor!"},
    {"id": "mc_43", "tag": "comma", "text": "Bazen insan ne kadar plan yaparsa yapsın, günün akışı kendi yolunu çiziyor."},
    {"id": "mc_44", "tag": "comma", "text": "Eğer dosya boyutu çok büyürse, önce buluta yedekleyip sonra yerelden temizleriz."},
    {"id": "mc_45", "tag": "comma", "text": "Uzun cümlelerde nefes payı bırakınca, dinleyen kişi yorulmadan rahatça takip edebiliyor."},
    {"id": "mc_46", "tag": "comma", "text": "Dün akşamki yürüyüş o kadar iyi geldi ki, eve döndüğümde bütün yorgunluğum geçmişti."},
    {"id": "mc_47", "tag": "comma", "text": "Kütüphanede çalışmayı seviyorum, ama bazen kulaklığımı takıp kafede oturmak daha iyi açıyor."},
    {"id": "mc_48", "tag": "comma", "text": "Şu an elimizdeki veriler fena değil, ancak doğal duraklamaları artırırsak kalite katlanacak."},
    {"id": "mc_49", "tag": "comma", "text": "Konuyu dağıtmak istemem ama, geçen gün bahsettiğin o belgeseli dün gece izledim."},
    {"id": "mc_50", "tag": "comma", "text": "İlk denemede mükemmel olmasını beklemiyoruz, yeter ki doğru yönde ilerlediğimizi görelim."},
    {"id": "mc_51", "tag": "comma", "text": "Saat bayağı geç olmuş, istersen kalan notları yarın sabah dinç kafayla tamamlayalım."},
    {"id": "mc_52", "tag": "comma", "text": "Kardeşim arayıp sürpriz yapınca, akşamki bütün programımı bir anda değiştirdim."},
    {"id": "mc_53", "tag": "comma", "text": "Hava raporunda güneşli gösteriyordu, ama dışarı çıkarken ince bir ceket almakta fayda var."},
    {"id": "mc_54", "tag": "comma", "text": "Bana kalırsa kullanıcı arayüzü ne kadar sade olursa, insan o kadar severek kullanıyor."},
    {"id": "mc_55", "tag": "comma", "text": "Kayıt sırasında arada bir yudum su içersen, boğazın kurumadan tempoyu sabit tutarsın."},
    {"id": "mc_56", "tag": "comma", "text": "Biletleri önceden aldığımız iyi oldu, yoksa bayram haftası yer bulmak imkânsızlaşıyor."},
    {"id": "mc_57", "tag": "comma", "text": "Teknik olarak her şey mümkün görünüyor, ama önemli olan pratikte ne kadar sorunsuz çalıştığı."},
    {"id": "mc_58", "tag": "comma", "text": "Yemeğin tuzu biraz eksik kalmış sanki, yine de sosuyla birlikte tadı gayet güzel olmuş."},
    {"id": "mc_59", "tag": "comma", "text": "Aklına yeni bir fikir gelirse hemen yaz, sonra insan yoğunlukta unutup gidiyor."},
    {"id": "mc_60", "tag": "comma", "text": "Son olarak şunu ekleyeyim: sabırlı olursak, birkaç hafta içinde gerçekten gurur duyacağımız bir ses çıkacak."},
]

# ---------------------------------------------------------------- Section 3: 50 Short 1–3 Word Replies
SECTION_3_SHORT_REPLIES: list[dict[str, str]] = [
    {"id": "sh_01", "text": "Tamam."},
    {"id": "sh_02", "text": "Bir dakika."},
    {"id": "sh_03", "text": "Aynen ya."},
    {"id": "sh_04", "text": "Ciddi misin?"},
    {"id": "sh_05", "text": "Olur tabii."},
    {"id": "sh_06", "text": "Harika!"},
    {"id": "sh_07", "text": "Öyle mi?"},
    {"id": "sh_08", "text": "Ne zaman?"},
    {"id": "sh_09", "text": "Boş ver."},
    {"id": "sh_10", "text": "Hadi ya!"},
    {"id": "sh_11", "text": "Anladım."},
    {"id": "sh_12", "text": "Kesinlikle."},
    {"id": "sh_13", "text": "Sanmıyorum."},
    {"id": "sh_14", "text": "Bence de."},
    {"id": "sh_15", "text": "Çok iyi!"},
    {"id": "sh_16", "text": "Hemen geliyorum."},
    {"id": "sh_17", "text": "Sorun değil."},
    {"id": "sh_18", "text": "Merak etme."},
    {"id": "sh_19", "text": "Haklısın."},
    {"id": "sh_20", "text": "Bakalım."},
    {"id": "sh_21", "text": "Neden ki?"},
    {"id": "sh_22", "text": "Olabilir."},
    {"id": "sh_23", "text": "Süper!"},
    {"id": "sh_24", "text": "Rica ederim."},
    {"id": "sh_25", "text": "Teşekkürler."},
    {"id": "sh_26", "text": "Görüşürüz."},
    {"id": "sh_27", "text": "İyi geceler."},
    {"id": "sh_28", "text": "Günaydın!"},
    {"id": "sh_29", "text": "Kolay gelsin."},
    {"id": "sh_30", "text": "Eline sağlık."},
    {"id": "sh_31", "text": "Afiyet olsun."},
    {"id": "sh_32", "text": "Geçmiş olsun."},
    {"id": "sh_33", "text": "Tebrikler!"},
    {"id": "sh_34", "text": "Kusura bakma."},
    {"id": "sh_35", "text": "Fark etmez."},
    {"id": "sh_36", "text": "Acelesi yok."},
    {"id": "sh_37", "text": "Bittim ya."},
    {"id": "sh_38", "text": "İnanılmaz!"},
    {"id": "sh_39", "text": "Şaka yapıyorsun!"},
    {"id": "sh_40", "text": "Emin misin?"},
    {"id": "sh_41", "text": "Önemli değil."},
    {"id": "sh_42", "text": "Önce sen."},
    {"id": "sh_43", "text": "Bir saniye."},
    {"id": "sh_44", "text": "Çok mantıklı."},
    {"id": "sh_45", "text": "Hemen bakıyorum."},
    {"id": "sh_46", "text": "Haber ver."},
    {"id": "sh_47", "text": "İyi fikir."},
    {"id": "sh_48", "text": "Yok artık!"},
    {"id": "sh_49", "text": "Nasıl yani?"},
    {"id": "sh_50", "text": "Anlaştık."},
]

# ---------------------------------------------------------------- Section 4: 30 Numbers / Times / Dates / Acronyms / Foreign Words
SECTION_4_NUMBERS_TECH: list[dict[str, str]] = [
    {"id": "nt_01", "text": "Toplantımız 29 Aralık 2026 Salı günü saat 14:30'da başlayacak."},
    {"id": "nt_02", "text": "Yeni modelin hata oranı %4,2'ye düştü, hızı ise neredeyse 3 kat arttı."},
    {"id": "nt_03", "text": "Fatura toplamı KDV dahil 1.450 TL tuttu, yarısını kartla ödedim."},
    {"id": "nt_04", "text": "Dosyayı 48 kHz ve 24 bit WAV formatında dışa aktarınca boyutu 320 MB oldu."},
    {"id": "nt_05", "text": "Sabah 07:15 uçağına yetişmek için en geç 05:30'da evden çıkmamız lazım."},
    {"id": "nt_06", "text": "Bu proje için TÜBİTAK'a yapılan başvuru, 15 Ekim 2025 tarihinde onaylandı."},
    {"id": "nt_07", "text": "SGK ve e-Devlet sistemindeki bakım çalışması gece 02:00 ile 04:00 arasında sürecek."},
    {"id": "nt_08", "text": "TBMM'de görüşülen yeni düzenleme, 1 Ocak 2027 itibarıyla yürürlüğe girecek."},
    {"id": "nt_09", "text": "TRT radyosundaki canlı yayın her cuma saat 21:00'de başlıyor."},
    {"id": "nt_10", "text": "YKS sonuçları açıklandığında ilk 5.000 içine girmek beni acayip mutlu etmişti."},
    {"id": "nt_11", "text": "Doktor sabah akşam 500 mg tablet önerdi, bol suyla içmeyi unutma dedi."},
    {"id": "nt_12", "text": "Koşuda 10,5 km mesafeyi 54 dakika 20 saniyede bitirip kendi rekorumu kırdım."},
    {"id": "nt_13", "text": "Buzdolabında 250 gr peynir, 1,5 litre süt ve 6 tane yumurta kalmış."},
    {"id": "nt_14", "text": "Yeni ekran kartı 24 GB VRAM ile geliyor, fiyatı ise yaklaşık 1.200 dolar."},
    {"id": "nt_15", "text": "Avrupa seyahati için bütçeyi 850 Euro olarak belirledik, otel dahil."},
    {"id": "nt_16", "text": "Python 3.12 ortamında PyTorch kurduktan sonra bütün testler 12 saniyede geçti."},
    {"id": "nt_17", "text": "GitHub deposundaki v2 dalına yeni commit attım, pull request açılmaya hazır."},
    {"id": "nt_18", "text": "Docker konteyneri 8080 portunda çalışıyor, API isteği 45 milisaniyede dönüyor."},
    {"id": "nt_19", "text": "Bluetooth kulaklığın şarjı %15'e inmiş, toplantıdan önce USB-C kablosunu takayım."},
    {"id": "nt_20", "text": "Spotify çalma listesini WhatsApp grubuna attım, YouTube linki de hemen altında."},
    {"id": "nt_21", "text": "İstanbul'dan Ankara'ya hızlı trenle yolculuk 4 saat 15 dakika sürüyor."},
    {"id": "nt_22", "text": "Bugün hava sıcaklığı 3,5 dereceye kadar düştü, gece eksi 2 derece bekleniyor."},
    {"id": "nt_23", "text": "Bina 12 katlı, bizim ofis ise 7. katta, asansörden çıkınca sağdaki 3. kapı."},
    {"id": "nt_24", "text": "Anket sonuçlarına göre katılımcıların %78'i doğal duraklamalı sesi tercih etti."},
    {"id": "nt_25", "text": "Sipariş numaram 408-921, kargo takibinde 18:45'te dağıtıma çıktığı yazıyor."},
    {"id": "nt_26", "text": "Google Drive klasöründe 2 TB alan açtık, bütün eğitim önbelleği oraya gidiyor."},
    {"id": "nt_27", "text": "L4 GPU saatte 2,73 birim harcarken, A100 saatte 13,10 birim tüketiyor."},
    {"id": "nt_28", "text": "Ölçümlerde 3,2 ile 4,7 kHz arasındaki bandın 7,4 dB düştüğünü tespit ettik."},
    {"id": "nt_29", "text": "Cumhuriyetin 100. yılı kutlamalarında meydanda 150.000'den fazla kişi toplandı."},
    {"id": "nt_30", "text": "İndirim koduyla toplam tutardan %25 düştü, net ödeme 899,90 TL oldu."},
]


def all_scripted_sentences() -> list[dict[str, str]]:
    """Return all read-aloud sentences (Sections 2, 3, 4) as uniform dicts with id/section/text."""
    items: list[dict[str, str]] = []
    for r in SECTION_2_MULTI_CLAUSE:
        items.append({"id": r["id"], "section": "multi_clause", "tag": r.get("tag", ""), "text": r["text"]})
    for r in SECTION_3_SHORT_REPLIES:
        items.append({"id": r["id"], "section": "short_reply", "tag": "short", "text": r["text"]})
    for r in SECTION_4_NUMBERS_TECH:
        items.append({"id": r["id"], "section": "numbers_tech", "tag": "numbers_tech", "text": r["text"]})
    return items


def all_items() -> list[dict[str, str]]:
    """Return all 180 recording items across all 4 sections."""
    items: list[dict[str, str]] = [
        {"id": r["id"], "section": "monologue", "tag": r["topic"], "text": r["prompt"]}
        for r in SECTION_1_MONOLOGUES
    ]
    items.extend(all_scripted_sentences())
    return items


def verify_leak_free(
    extra_eval_texts: Sequence[str] = (),
    *,
    offline: bool = False,
    freya_texts: Sequence[str] | None = None,
    antalia_texts: Sequence[str] | None = None,
) -> tuple[bool, list[dict[str, str]], dict[str, int]]:
    """Verify zero overlap with Freya-TR-Eval, Antalia-eval, and `me_read/val` (`HELD_OUT`)."""
    loaded_counts: dict[str, int] = {"held_out": len(HELD_OUT_ME_VAL), "extra": len(extra_eval_texts)}

    if freya_texts is None:
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download('freyavoice/freya-tr-eval', 'freya_tr_eval.jsonl', repo_type='dataset', local_files_only=offline)
            freya_texts = [json.loads(l)['text'] for l in open(p, encoding='utf-8') if l.strip()]
        except Exception:
            if not offline:
                raise
            freya_texts = []
    loaded_counts["freya"] = len(freya_texts)

    if antalia_texts is None:
        try:
            antalia_texts = antalia_eval_sentences(local_files_only=offline)
        except Exception:
            if not offline:
                raise
            antalia_texts = []
    loaded_counts["antalia"] = len(antalia_texts)

    leak = build_leak_check(
        val_texts=extra_eval_texts,
        freya_texts=freya_texts,
        antalia_texts=antalia_texts,
        include_held_out=True,
    )

    hits: list[dict[str, str]] = []
    for it in all_items():
        if leak.hit(it['text']):
            hits.append(dict(id=it['id'], section=it['section'], text=it['text']))
    return len(hits) == 0, hits, loaded_counts


def render_recording_guide_markdown() -> str:
    """Render `docs/ALPEREN_RECORDING_GUIDE.md` directly from the verified prompt lists."""
    lines: list[str] = [
        "# Alperen Conversational Turkish Recording Guide (45–60 min)",
        "",
        "Goal: Capture **45–60 minutes** of natural, expressive, conversational Turkish in **ONE consistent microphone/room session** so VoxCPM2 rank-32 LoRA + v4 Voice-Lock SFT + MMS Short-Utterance SFT learn your true voice (natural pauses, breaths, pitch dynamics, and `ö`-initial clarity) instead of flat read speech.",
        "",
        "> **Why this matters:** `me_read` is only 15.5 min of read speech (`17.7 chars/s`, `~1.0 pause/sent`, `pitch_sd=3.16 st`, `timbre_z=1.16`). Both PatientDesk (Alania-2) and Freya showed that **session consistency** (same mic, same room, same distance) matters more than raw hours, and conversational speech with real pauses/breaths eliminates the robotic news-anchor cadence.",
        "",
        "## Target Time Budget",
        "",
        "| Section | Items | Target Pace | Est. Duration | Purpose |",
        "|---|---:|---|---:|---|",
        f"| **1. Unscripted Monologues** | {len(SECTION_1_MONOLOGUES)} prompts | 45–60 s each, think aloud naturally | 30–35 min | Natural breaths, pauses, fillers, wide pitch range |",
        f"| **2. Multi-Clause Conversational** | {len(SECTION_2_MULTI_CLAUSE)} sentences | Natural chat pace (~16–18 chars/s), honor `,` / `...` / `—` | 8–10 min | Clause pausing, questions, exclamations, 15 `ö`-initial sentences |",
        f"| **3. Short 1–3 Word Replies** | {len(SECTION_3_SHORT_REPLIES)} replies | Crisp, natural conversational reaction | 3–4 min | Eliminates short-utterance collapse in Stage-3 SFT |",
        f"| **4. Numbers, Times, Dates & Tech** | {len(SECTION_4_NUMBERS_TECH)} sentences | Read digits/acronyms naturally as spoken Turkish | 5–6 min | Ground-truth pronunciation for numbers, dates, units, acronyms |",
        f"| **Total** | **{len(all_items())} items** | **Single consistent mic/room** | **~46–55 min** | Complete Alperen conversational dataset |",
        "",
        "## Mic, Room & Session Consistency Checklist",
        "",
        "- [ ] **Format:** Mono WAV, **48 kHz / 24-bit** (or 48 kHz / 16-bit PCM). Never record to MP3/M4A.",
        "- [ ] **Single Room & Acoustic Setup:** Choose a quiet, soft room (curtains, rug, closet/bookshelf behind you). Turn OFF AC, fans, fridge buzz, and computer notifications.",
        "- [ ] **Fixed Mic Position:** Keep microphone **15–20 cm** from your mouth, slightly off-axis (~15°) with a pop filter. Do **NOT** change mic, gain knob, chair height, or room between sections.",
        "- [ ] **Gain & Headroom:** Speak at normal conversational volume; set preamp gain so peaks hit **-18 dBFS to -12 dBFS** (never clip above -3 dBFS). Record 5 seconds of room silence at the start to verify noise floor (< -55 dBFS).",
        "- [ ] **No Noise Suppression / No Auto-Gain:** Disable macOS Voice Isolation, Zoom/Discord filters, AGC, and heavy denoising — raw clean audio preserves the 3.2–12 kHz timbre bands (`exp/timbre.py`).",
        "- [ ] **Delivery Style:** Talk like you are sending a voice note to a close friend, NOT reading an audiobook. Let natural micro-pauses, commas, and gentle breaths happen. Never rush.",
        "- [ ] **Breaks & Hydration:** Keep room-temperature water nearby. Take a 3–5 minute break every 15 minutes so vocal timbre stays fresh — return to the exact same mic distance.",
        "- [ ] **Mistakes:** If you stumble in Sections 2–4, pause 1 second and re-say the sentence cleanly (or re-record that clip).",
        "",
        "---",
        "",
        "## Section 1: 40 Unscripted Conversational Monologue Prompts (30–35 min)",
        "",
        "*Read the prompt silently, then answer out loud for **45–60 seconds** in your own words. Pause, breathe, smile, and vary your intonation naturally. Transcribe afterward with Whisper (`large-v3-turbo`) + quick human check.*",
        "",
    ]
    for i, r in enumerate(SECTION_1_MONOLOGUES, 1):
        lines.append(f"{i:02d}. `{r['id']}` *({r['topic']})* — {r['prompt']}")

    lines.extend([
        "",
        "---",
        "",
        "## Section 2: 60 Natural Multi-Clause Conversational Sentences (8–10 min)",
        "",
        "*Read aloud naturally. Honor commas (`,`), ellipses (`...`), and em-dashes (`—`) with real 150–400 ms pauses. Items `mc_01`–`mc_15` start with `Ö` to anchor clean `ö`-initial articulation.*",
        "",
    ])
    for i, r in enumerate(SECTION_2_MULTI_CLAUSE, 1):
        lines.append(f"{i:02d}. `{r['id']}` *({r['tag']})* — {r['text']}")

    lines.extend([
        "",
        "---",
        "",
        "## Section 3: 50 Short 1–3 Word Conversational Replies (3–4 min)",
        "",
        "*Say each reply as a standalone natural reaction with 0.5 s quiet margin before and after.*",
        "",
    ])
    for i, r in enumerate(SECTION_3_SHORT_REPLIES, 1):
        lines.append(f"{i:02d}. `{r['id']}` — {r['text']}")

    lines.extend([
        "",
        "---",
        "",
        "## Section 4: 30 Numbers, Times, Dates, Acronyms & Tech Sentences (5–6 min)",
        "",
        "*Speak naturally as you would say them in Turkish conversation (e.g., `14:30'da` → \"on dört otuzda\", `%4,2` → \"yüzde dört virgül iki\", `TÜBİTAK` → \"Tübitak\").*",
        "",
    ])
    for i, r in enumerate(SECTION_4_NUMBERS_TECH, 1):
        lines.append(f"{i:02d}. `{r['id']}` — {r['text']}")

    lines.extend([
        "",
        "---",
        "",
        "## Post-Recording Verification & Pipeline Commands",
        "",
        "```bash",
        "# 1. Confirm zero overlap with Freya-TR-Eval, Antalia-eval, and me_read/val",
        "python3 -m pipeline.recording_script_alperen --check-leak",
        "",
        "# 2. Export recorder sentences.json for Sections 2-4",
        "python3 -m pipeline.recording_script_alperen --export-json me_conv/sentences.json",
        "",
        "# 3. Prepare calibrated VoxCPM2 rank-32 LoRA (merges me_read + me_conv, 48 kHz out, 200-400 steps)",
        "python3 -m pipeline.distill_v2 --me $D/me_raw --conv_me $D/me_conv --out $D/voxcpm2_lora --prep_lora /content/VoxCPM2",
        "",
        "# 4. Run Distillation v2 (Best-of-3 Naturalness-First, 11-band timbre_z + clip-start + pause gates + AudioVAE2 cache)",
        "python3 -m pipeline.distill_v2 --me $D/me_raw --conv_me $D/me_conv --lora $D/voxcpm2_lora/ckpt/latest \\",
        "    --out $D/me_distill_v2 --n 3000 --k 3 --out_sr 48000 --cache_audiovae2",
        "",
        "# 5. Mine 1-3 word short utterances (0.35-1.60 s) via MMS forced alignment + AudioVAE2 cache for Stage-3 SFT",
        "python3 -m pipeline.short_utterances --in_dir $D/me_raw $D/me_conv $D/me_distill_v2 --out $D/me_short_sft --cache_audiovae2",
        "```",
        "",
    ])
    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Alperen Conversational Recording Script & LeakCheck')
    ap.add_argument('--check-leak', action='store_true', help='Verify zero overlap with Freya-TR-Eval, Antalia-eval, and me_read/val')
    ap.add_argument('--offline', action='store_true', help='Use local HF cache + HELD_OUT without network calls')
    ap.add_argument('--val_texts', default=None, help='Optional extra val texts file (.jsonl or .txt)')
    ap.add_argument('--export-json', default=None, help='Export Sections 2-4 as recorder-compatible sentences.json')
    ap.add_argument('--write-guide', default=None, help='Write/sync markdown guide (e.g. docs/ALPEREN_RECORDING_GUIDE.md)')
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.write_guide:
        os.makedirs(os.path.dirname(os.path.abspath(a.write_guide)), exist_ok=True)
        with open(a.write_guide, 'w', encoding='utf-8') as f:
            f.write(render_recording_guide_markdown())
        print(f'[recording_script] wrote {a.write_guide} ({len(all_items())} items)')

    if a.export_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.export_json)), exist_ok=True)
        rows = [
            {"id": r["id"], "text": r["text"], "src": "alperen_conv", "section": r["section"], "tag": r["tag"]}
            for r in all_scripted_sentences()
        ]
        with open(a.export_json, 'w', encoding='utf-8') as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f'[recording_script] exported {len(rows)} scripted sentences -> {a.export_json}')

    if a.check_leak or (not a.write_guide and not a.export_json):
        extra: list[str] = []
        if a.val_texts and os.path.exists(a.val_texts):
            for line in open(a.val_texts, encoding='utf-8'):
                line = line.strip()
                if not line:
                    continue
                if line.startswith('{'):
                    extra.append(str(json.loads(line).get('text', '')))
                else:
                    extra.append(line)
        ok, hits, counts = verify_leak_free(extra_eval_texts=extra, offline=a.offline)
        print(f'[recording_script] LeakCheck counts={counts} | hits={len(hits)}')
        if not ok:
            for h in hits:
                print('  LEAK HIT:', h)
            return 1
        print('[recording_script] PASS: zero eval leakage detected.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
