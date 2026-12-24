import streamlit as st

from pashto_gpt import GPT, generate, load_checkpoint
from pashto_gpt.config import DEFAULT_CHECKPOINT, LEGACY_CHECKPOINT

CHECKPOINT_PATHS = (DEFAULT_CHECKPOINT, LEGACY_CHECKPOINT)


@st.cache_resource(show_spinner=False)
def load_model() -> tuple[GPT, list[str]]:
    checkpoint_path = next((p for p in CHECKPOINT_PATHS if p.exists()), None)
    if checkpoint_path is None:
        raise FileNotFoundError(
            "No model checkpoint found. Expected checkpoints/pashto_gpt.pt."
        )
    return load_checkpoint(checkpoint_path)


st.set_page_config(
    page_title="Roman Pashto Text Generator",
    page_icon=":material/edit_note:",
)

st.title("Roman Pashto text generator")
st.caption(
    "A small Transformer trained from scratch. It continues text and is not a chatbot."
)

prompt = st.text_input(
    "Start the text",
    value="za ",
    key="prompt",
    help="Romanized Pashto seed text. Characters outside the model vocabulary are ignored.",
)
length = st.slider(
    "Characters to generate",
    min_value=50,
    max_value=500,
    value=200,
    step=10,
    key="length",
)
temperature = st.slider(
    "Temperature (creativity)",
    min_value=0.2,
    max_value=1.5,
    value=0.8,
    step=0.05,
    key="temperature",
)

if st.button(
    "Generate",
    type="primary",
    icon=":material/auto_awesome:",
    key="generate",
):
    try:
        with st.spinner("Generating text..."):
            model, chars = load_model()
            st.session_state["output"] = generate(
                model, chars, prompt, length, temperature
            )
    except FileNotFoundError as exc:
        st.error(str(exc), title="Model checkpoint missing")
    except Exception as exc:  # noqa: BLE001 - surface load/runtime failures on page
        st.error(f"Could not generate text: {exc}", title="Generation failed")

st.text_area(
    "Output",
    value=st.session_state.get("output", ""),
    height=250,
    placeholder="Your generated text will appear here.",
    help="The output starts with the prompt and continues it. It is not a chat reply.",
)
