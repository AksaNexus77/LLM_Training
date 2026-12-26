"""Streamlit interface: streamlit run app.py"""
import html

import streamlit as st

from translation.inference import Translator

st.set_page_config(page_title="English to Urdu Translation", page_icon="📘")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
.urdu {direction: rtl; text-align: right; font-family: 'Noto Nastaliq Urdu', serif;
       font-size: 1.7rem; line-height: 2.6; padding: .5rem 1rem;
       border-right: 4px solid #1f6f50;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained model...")
def load_translator():
    return Translator()


st.title("English to Urdu translation")
st.write("Artificial Neural Network project: a Seq2Seq LSTM with attention, "
         "trained from scratch.")

with st.sidebar:
    st.header("Decoding")
    method = st.radio("Method", ["Greedy", "Beam search"])
    width = st.slider("Beam width", 2, 8, 3, disabled=method == "Greedy")
    st.caption("This is a small student model. It works best on short, simple sentences.")

try:
    translator = load_translator()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"The checkpoint could not be loaded. Train the model again. Details: {error}")
    st.stop()

text = st.text_area("English sentence", placeholder="How are you?", max_chars=300)
if st.button("Translate", type="primary"):
    try:
        with st.spinner("Translating..."):
            urdu = translator.translate(text, "greedy" if method == "Greedy" else "beam", width)
        st.subheader("Urdu translation")
        if urdu:
            st.markdown(f'<div class="urdu" lang="ur">{html.escape(urdu)}</div>', unsafe_allow_html=True)
        else:
            st.warning("The model produced no words. Try a shorter, simpler sentence.")
    except ValueError as error:
        st.warning(str(error))
