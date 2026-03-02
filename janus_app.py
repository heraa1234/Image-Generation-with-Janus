import io
import streamlit as st
import torch
import numpy as np
from transformers import AutoConfig, AutoModelForCausalLM
from janus.models import MultiModalityCausalLM, VLChatProcessor
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Janus Vision Demo",
    page_icon="🧿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────
AVAILABLE_MODELS = {
    "Janus 1.3B (fast)": "deepseek-ai/Janus-1.3B",
    "Janus Pro 7B (best quality)": "deepseek-ai/Janus-Pro-7B",
}
DEFAULT_MODEL = "Janus Pro 7B (best quality)"
IMAGE_GEN_SIZE = 384
NUM_GENERATED_IMAGES = 4          # show 4 images in a 2×2 grid


# ── Model loading ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model weights… this may take a minute.")
def load_model(model_path: str):
    cfg = AutoConfig.from_pretrained(model_path)
    cfg.language_config._attn_implementation = "eager"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        language_config=cfg.language_config,
        trust_remote_code=True,
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    model = model.to(dtype)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()

    processor = VLChatProcessor.from_pretrained(model_path)
    return model, processor


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ── Visual Q&A ─────────────────────────────────────────────────────────────────
@torch.inference_mode()
def answer_visual_question(
    model,
    processor,
    pil_image: Image.Image,
    question: str,
    *,
    seed: int = 42,
    top_p: float = 0.95,
    temperature: float = 0.1,
) -> str:
    device = get_device()
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16

    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.empty_cache()

    conversation = [
        {"role": "User", "content": f"<image_placeholder>\n{question}", "images": [pil_image]},
        {"role": "Assistant", "content": ""},
    ]

    inputs = processor(
        conversations=conversation,
        images=[pil_image],
        force_batchify=True,
    ).to(device, dtype=dtype)

    input_embeds = model.prepare_inputs_embeds(**inputs)

    output_ids = model.language_model.generate(
        inputs_embeds=input_embeds,
        attention_mask=inputs.attention_mask,
        pad_token_id=processor.tokenizer.eos_token_id,
        bos_token_id=processor.tokenizer.bos_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        max_new_tokens=512,
        do_sample=(temperature > 0),
        temperature=temperature,
        top_p=top_p,
    )

    return processor.tokenizer.decode(output_ids[0].cpu().tolist(), skip_special_tokens=True)


# ── Image generation helpers ───────────────────────────────────────────────────
@torch.inference_mode()
def _run_token_generation(
    model,
    processor,
    input_ids: torch.LongTensor,
    canvas_w: int,
    canvas_h: int,
    *,
    temperature: float = 1.0,
    batch_size: int = NUM_GENERATED_IMAGES,
    cfg_weight: float = 5.0,
    tokens_per_image: int = 576,
    patch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = get_device()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    seq_len = len(input_ids)
    # Two rows per sample: conditional (even) + unconditional (odd)
    token_batch = torch.zeros((batch_size * 2, seq_len), dtype=torch.int, device=device)
    for idx in range(batch_size * 2):
        token_batch[idx] = input_ids
        if idx % 2 != 0:
            token_batch[idx, 1:-1] = processor.pad_id  # blank out unconditional

    embeddings = model.language_model.get_input_embeddings()(token_batch)
    img_tokens = torch.zeros((batch_size, tokens_per_image), dtype=torch.int, device=device)
    past_kv = None

    for step in range(tokens_per_image):
        out = model.language_model.model(
            inputs_embeds=embeddings,
            use_cache=True,
            past_key_values=past_kv,
        )
        past_kv = out.past_key_values
        hidden = out.last_hidden_state
        logits_all = model.gen_head(hidden[:, -1, :])

        # Classifier-Free Guidance
        logits_cond   = logits_all[0::2]
        logits_uncond = logits_all[1::2]
        guided_logits = logits_uncond + cfg_weight * (logits_cond - logits_uncond)

        probs = torch.softmax(guided_logits / temperature, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        img_tokens[:, step] = next_tok.squeeze(-1)

        # Interleave conditional & unconditional for next step
        next_tok_paired = torch.cat([next_tok, next_tok], dim=1).view(-1)
        embeddings = model.prepare_gen_img_embeds(next_tok_paired).unsqueeze(1)

    patches = model.gen_vision_model.decode_code(
        img_tokens.to(torch.int),
        shape=[batch_size, 8, canvas_w // patch_size, canvas_h // patch_size],
    )
    return img_tokens, patches


def _patches_to_pil(patches: torch.Tensor, canvas_w: int, canvas_h: int, output_size: int = 1024) -> list[Image.Image]:
    arr = patches.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    arr = np.clip((arr + 1) / 2 * 255, 0, 255).astype(np.uint8)
    return [
        Image.fromarray(arr[i]).resize((output_size, output_size), Image.LANCZOS)
        for i in range(arr.shape[0])
    ]


@torch.inference_mode()
def create_images_from_prompt(
    model,
    processor,
    prompt: str,
    *,
    seed: int | None = None,
    cfg_weight: float = 5.0,
) -> list[Image.Image]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    canvas_w = (IMAGE_GEN_SIZE // 16) * 16
    canvas_h = canvas_w

    chat = [
        {"role": "User",      "content": prompt},
        {"role": "Assistant", "content": ""},
    ]
    prompt_text = processor.apply_sft_template_for_multi_turn_prompts(
        conversations=chat,
        sft_format=processor.sft_format,
        system_prompt="",
    ) + processor.image_start_tag

    input_ids = torch.LongTensor(processor.tokenizer.encode(prompt_text))
    _, patches = _run_token_generation(
        model, processor, input_ids, canvas_w, canvas_h, cfg_weight=cfg_weight
    )
    return _patches_to_pil(patches, canvas_w, canvas_h)


# ── PIL → bytes helper for download buttons ────────────────────────────────────
def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar() -> dict:
    with st.sidebar:
        st.title("🧿 Janus Demo")
        st.caption("Unified Vision-Language Model")

        st.divider()
        model_label = st.selectbox("Model", list(AVAILABLE_MODELS.keys()), index=0)

        st.divider()
        st.subheader("⚙️ Generation Settings")

        with st.expander("Visual Q&A", expanded=True):
            vqa_seed = st.number_input("Seed", min_value=0, value=42, step=1, key="vqa_seed")
            vqa_top_p = st.slider("Top-p", 0.0, 1.0, 0.95, 0.05, key="vqa_top_p")
            vqa_temp  = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="vqa_temp")

        with st.expander("Image Generation", expanded=True):
            gen_seed = st.number_input("Seed (0 = random)", min_value=0, value=0, step=1, key="gen_seed")
            cfg      = st.slider("CFG Weight", 1.0, 10.0, 5.0, 0.5, key="cfg")

        st.divider()
        st.caption("Built with Janus · DeepSeek-AI")

    return {
        "model_path": AVAILABLE_MODELS[model_label],
        "vqa_seed": vqa_seed,
        "vqa_top_p": vqa_top_p,
        "vqa_temp": vqa_temp,
        "gen_seed": gen_seed if gen_seed > 0 else None,
        "cfg": cfg,
    }


# ── Tab 1: Visual Q&A ──────────────────────────────────────────────────────────
def render_vqa_tab(model, processor, settings: dict):
    st.header("🖼️ Visual Q&A")
    st.write("Upload an image, then ask anything about it.")

    col_upload, col_chat = st.columns([1, 1], gap="large")

    with col_upload:
        uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "webp"])
        if uploaded:
            pil_img = Image.open(uploaded).convert("RGB")
            st.image(pil_img, use_column_width=True)

    with col_chat:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        # Render previous turns
        for turn in st.session_state.chat_history:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])

        user_question = st.chat_input("Ask about the image…")

        if user_question:
            if not uploaded:
                st.warning("⚠️ Please upload an image first.")
            else:
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                with st.chat_message("user"):
                    st.write(user_question)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking…"):
                        reply = answer_visual_question(
                            model, processor, pil_img, user_question,
                            seed=settings["vqa_seed"],
                            top_p=settings["vqa_top_p"],
                            temperature=settings["vqa_temp"],
                        )
                    st.write(reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})

        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat"):
                st.session_state.chat_history = []
                st.rerun()


# ── Tab 2: Text-to-Image ───────────────────────────────────────────────────────
EXAMPLE_PROMPTS = [
    "A cyberpunk samurai meditating under a cherry blossom tree, neon reflections on wet pavement, cinematic lighting",
    "A magical floating library with books orbiting a glowing crystal orb, volumetric light rays, hyper-detailed",
    "A steampunk greenhouse full of mechanical flowers, brass and copper tones, morning mist, golden hour",
    "An astronaut riding a majestic horse through a nebula, oil painting style, vivid colours",
]

def render_image_gen_tab(model, processor, settings: dict):
    st.header("🎨 Text-to-Image Generation")
    st.write("Describe a scene and Janus will create multiple variations for you.")

    with st.expander("💡 Example prompts"):
        for i, ex in enumerate(EXAMPLE_PROMPTS):
            if st.button(f"Use example {i+1}", key=f"ex_{i}"):
                st.session_state["gen_prompt"] = ex

    prompt = st.text_area(
        "Your prompt",
        value=st.session_state.get("gen_prompt", "A cute baby fox playing in autumn leaves, soft bokeh, digital art"),
        height=100,
        key="gen_prompt_area",
    )

    if st.button("✨ Generate Images", type="primary"):
        if not prompt.strip():
            st.warning("Please enter a prompt first.")
            return

        with st.spinner(f"Generating {NUM_GENERATED_IMAGES} images… this may take a while."):
            images = create_images_from_prompt(
                model, processor, prompt,
                seed=settings["gen_seed"],
                cfg_weight=settings["cfg"],
            )

        st.success("Done! Here are your images:")
        cols = st.columns(2)
        for idx, img in enumerate(images[:NUM_GENERATED_IMAGES]):
            with cols[idx % 2]:
                st.image(img, use_column_width=True, caption=f"Variation {idx + 1}")
                st.download_button(
                    label=f"⬇️ Download #{idx + 1}",
                    data=pil_to_bytes(img),
                    file_name=f"janus_gen_{idx + 1}.png",
                    mime="image/png",
                    key=f"dl_{idx}",
                )


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    settings = render_sidebar()

    # Load (or retrieve cached) model
    model, processor = load_model(settings["model_path"])

    tab_vqa, tab_gen = st.tabs(["🖼️ Visual Q&A", "🎨 Image Generation"])

    with tab_vqa:
        render_vqa_tab(model, processor, settings)

    with tab_gen:
        render_image_gen_tab(model, processor, settings)


if __name__ == "__main__":
    main()
