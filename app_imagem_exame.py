"""
Streamlit: geração de imagens sintéticas no estilo de exames médicos (ilustração),
usando Stable Diffusion via Hugging Face Diffusers, executado localmente.

As imagens são artificiais e não substituem exames reais nem embasam diagnóstico.
"""

from __future__ import annotations

import io
import os
import random
from pathlib import Path

_HF_HOME = Path(__file__).resolve().parent / ".hf_cache"
_HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_HOME))

import streamlit as st
import torch
from diffusers import StableDiffusionPipeline

# SD 1.5 — amplamente usado; exige aceite de licença no Hub para alguns ambientes.
DEFAULT_MODEL = "runwayml/stable-diffusion-v1-5"

PRESET_PROMPTS_PT: dict[str, str] = {
    "Radiografia de tórax (ilustração didática)": (
        "educational medical illustration, schematic frontal chest x-ray style, "
        "clean grayscale, anatomical diagram, high contrast, no text, no watermark, "
        "clinical textbook style"
    ),
    "Ultrassom (estilo ilustrativo, não fotorrealista)": (
        "medical educational diagram, ultrasound monitor style illustration, "
        "simplified grayscale image, abstract organs silhouette, didactic, no text"
    ),
    "Eletrocardiograma em papel milimetrado (ilustração)": (
        "illustration of ecg graph on millimeter paper, clean vector-like lines, "
        "medical education poster, grayscale, no readable patient data"
    ),
    "Visão geral de sala de exames (sem pessoas identificáveis)": (
        "wide shot illustration of empty modern medical examination room, "
        "bright neutral lighting, educational 3d render style, no people, no text"
    ),
}


def _hub_token() -> str | None:
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return t if (t and t.strip()) else None


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype_for(device: str) -> torch.dtype:
    return torch.float16 if device == "cuda" else torch.float32


@st.cache_resource(show_spinner="Carregando modelo de difusão (pode demorar na 1ª vez)…")
def load_pipeline(model_id: str) -> StableDiffusionPipeline:
    device = _pick_device()
    dtype = _dtype_for(device)
    token = _hub_token()

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        token=token,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)

    if device == "mps":
        pipe.enable_attention_slicing()

    if device == "cpu":
        pipe.enable_attention_slicing()

    return pipe


def main() -> None:
    st.set_page_config(
        page_title="Imagens sintéticas — exames (HF local)",
        page_icon="🩻",
        layout="wide",
    )

    st.title("Gerador de imagens sintéticas — estilo exame médico")
    st.error(
        "**Aviso legal:** as imagens são **100% sintéticas** (geradas por IA). "
        "Não são exames reais, não possuem valor clínico e **não** devem ser usadas "
        "para diagnóstico, laudo ou decisão assistencial. Uso apenas educacional ou "
        "de interface (mockups)."
    )

    dev = _pick_device()
    st.caption(f"Dispositivo de inferência: **{dev}** (CUDA > MPS Apple > CPU).")

    with st.sidebar:
        st.header("Modelo e geração")
        model_id = st.text_input("ID do modelo (Diffusers SD 1.x)", value=DEFAULT_MODEL)
        st.caption(
            "Outras opções compatíveis: `CompVis/stable-diffusion-v1-4`. "
            "Modelos SDXL exigem mais VRAM/RAM. Token: `HF_TOKEN` se o Hub pedir."
        )

        steps = st.slider("Passos de difusão", min_value=15, max_value=50, value=28)
        guidance = st.slider("Guidance (aderência ao texto)", 5.0, 15.0, 7.5)
        seed_in = st.number_input(
            "Semente (vazio = aleatório)",
            min_value=0,
            max_value=2**31 - 1,
            value=0,
            step=1,
            help="Use 0 e marque aleatório abaixo, ou fixe um número para repetir.",
        )
        random_seed = st.checkbox("Semente aleatória a cada geração", value=True)

        st.subheader("Desempenho")
        if dev == "cpu":
            st.warning("CPU será muito lenta (vários minutos por imagem).")

    col_prompt, col_out = st.columns((1, 1))

    with col_prompt:
        st.subheader("Prompt")
        preset = st.selectbox("Presets (texto em inglês — melhor para o modelo)", list(PRESET_PROMPTS_PT.keys()))
        base = PRESET_PROMPTS_PT[preset]
        extra = st.text_area(
            "Prompt extra (opcional, em inglês recomendado)",
            placeholder="e.g.: subtle noise, soft vignette, 512x512 composition",
            height=100,
        )
        negative = st.text_area(
            "Prompt negativo (opcional)",
            value=(
                "photorealistic patient, gore, blood, identifiable face, watermark, "
                "text, letters, logo, blurry, deformed anatomy, nsfw"
            ),
            height=120,
        )

    prompt = base if not extra.strip() else f"{base} {extra.strip()}"

    with col_out:
        st.subheader("Resultado")
        gen = st.button("Gerar imagem sintética", type="primary")

    if not gen:
        st.info("Monte o prompt à esquerda e clique em **Gerar imagem sintética**.")
        return

    mid = (model_id or DEFAULT_MODEL).strip()
    if not mid:
        st.warning("Informe um ID de modelo válido.")
        return

    seed = random.randint(0, 2**31 - 1) if random_seed else int(seed_in)
    # MPS: gerador em CPU evita incompatibilidades com torch.Generator em algumas versões.
    dev = _pick_device()
    gen_device = "cpu" if dev == "mps" else dev
    generator = torch.Generator(device=gen_device).manual_seed(seed)

    try:
        with st.spinner("Gerando (local)…"):
            pipe = load_pipeline(mid)
            out = pipe(
                prompt=prompt,
                negative_prompt=negative.strip() or None,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                generator=generator,
                height=512,
                width=512,
            )
        image = out.images[0]
    except Exception as e:
        st.error(f"Falha na geração: {e}")
        st.caption(
            "Dicas: aceite a licença do modelo no site do Hugging Face; "
            "defina `HF_TOKEN`; reduza passos; em Mac, use MPS com modelo SD1.x."
        )
        return

    with col_out:
        st.image(image, caption=f"Imagem sintética (somente ilustração) — seed {seed}", use_container_width=True)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        st.download_button(
            "Baixar PNG",
            data=buf.getvalue(),
            file_name=f"synthetic_exam_seed_{seed}.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
