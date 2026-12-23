from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

# These settings must match the notebook that trained the checkpoint.
BLOCK_SIZE, N_LAYER, N_HEAD, N_EMBD = 128, 4, 4, 128

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATHS = (
    BASE_DIR / "pashto_gpt.pt",
    BASE_DIR / "pashto_gpt (2).pt",
)


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.attn = nn.MultiheadAttention(N_EMBD, N_HEAD, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), 1
        )
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.tok(idx) + self.pos(positions)
        return self.head(self.ln(self.blocks(x)))


@st.cache_resource(show_spinner=False)
def load_model() -> tuple[GPT, list[str]]:
    checkpoint_path = next((p for p in CHECKPOINT_PATHS if p.exists()), None)
    if checkpoint_path is None:
        raise FileNotFoundError(
            "No model checkpoint found. Expected pashto_gpt.pt in the app folder."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    chars: list[str] = checkpoint["chars"]
    model = GPT(len(chars))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, chars


@torch.inference_mode()
def generate(
    model: GPT,
    chars: list[str],
    prompt: str,
    length: int,
    temperature: float,
) -> str:
    stoi = {char: index for index, char in enumerate(chars)}
    ids = [stoi[char] for char in prompt.lower() if char in stoi] or [
        stoi.get("\n", 0)
    ]
    ids_tensor = torch.tensor([ids], dtype=torch.long)

    for _ in range(length):
        logits = model(ids_tensor[:, -BLOCK_SIZE:])[:, -1]
        probs = F.softmax(logits / temperature, dim=-1)
        next_id = torch.multinomial(probs, 1)
        ids_tensor = torch.cat([ids_tensor, next_id], dim=1)

    return "".join(chars[index] for index in ids_tensor[0].tolist())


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
