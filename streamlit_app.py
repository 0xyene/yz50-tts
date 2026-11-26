# YZ50 Demo Day: sıfırdan eğitilmiş 99M Türkçe TTS, Streamlit arayüzü.
import threading, time
import streamlit as st
import tts

st.set_page_config(page_title='YZ50 · Sıfırdan Türkçe TTS', page_icon='🗣️', layout='centered')

@st.cache_resource(show_spinner='Model yükleniyor. İlk açılışta model indirilir, biraz sürer.')
def get_model():
    model, mimi = tts.load()
    return model, mimi, threading.Lock()                               # tek CPU: aynı anda tek üretim

EXAMPLES = ['Merhaba, ben Alperen. Bu sesi sıfırdan eğittiğim bir model üretiyor.',
            'Yapay zekâ öğrenmek için önce küçük bir model yazmak gerekir.',
            'Bugün hava çok güzel, dışarı çıkalım mı?']

st.title('Sıfırdan Türkçe TTS (99M), benim sesimle')
st.markdown('YZ50 Demo Day projesi. GPT-2 mimarisini sıfırdan yazdım, Türkçe konuşma verisinde ön eğittim, '
            'sonra kendi ses kayıtlarımla ince ayar yaptım. Model metni Mimi codec token\'larına çevirir, '
            'Mimi çözücü sesi üretir. **Bu ses yapaydır.**\n\n'
            '[Demo Day sayfası](https://0xyene.github.io/yz50/demo-day/page/) · '
            '[Kod](https://github.com/0xyene/yz50/tree/main/demo-day) · '
            '[Model](https://huggingface.co/oxyene/yz50-tts)')

model, mimi, lock = get_model()

if 'text' not in st.session_state:
    st.session_state.text = EXAMPLES[0]

def pick_example():
    if st.session_state.example:
        st.session_state.text = st.session_state.example

st.pills('Örnek cümleler', EXAMPLES, key='example', on_change=pick_example)

with st.form('speak'):
    text = st.text_area('Cümle', key='text', max_chars=tts.MAX_CHARS, height=100,
                        placeholder='Türkçe bir cümle yaz, sonuna nokta koy.')
    seed = st.number_input('Seed (farklı okuma için değiştir)', min_value=0, value=0, step=1)
    go = st.form_submit_button('Konuştur', type='primary')

if go:
    clean = tts.clean(text)
    if not tts.encode_text(clean):
        st.error('Türkçe bir cümle yaz.')
        st.stop()
    bar = st.progress(0.0, text='Sırada bekliyor, başka biri ses üretiyor.' if lock.locked() else 'Ses üretiliyor.')
    n_max = tts.MAX_SECONDS * tts.TOK_PER_S
    with lock:
        t0 = time.time()
        a = tts.synth(model, mimi, clean, seed=int(seed),
                      on_step=lambda n: bar.progress(min(n / n_max, 1.0), text=f'{n / tts.TOK_PER_S:.1f} sn ses üretildi.'))
        dt = time.time() - t0
    bar.empty()
    st.session_state.result = (tts.to_wav(a), f'Model şunu okudu: “{tts.norm_text(clean)}” · '
                                              f'{len(a) / tts.SR:.1f} sn ses, {dt:.1f} sn’de üretildi (CPU)')

if 'result' in st.session_state:
    wav, info = st.session_state.result
    st.audio(wav, format='audio/wav', autoplay=go)
    st.caption(info)
