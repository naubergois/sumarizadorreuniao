"""
Streamlit: triagem informativa de risco a partir de sintomas em português,
usando classificação zero-shot com modelo Hugging Face executado localmente.

Não é dispositivo médico nem substitui avaliação profissional.
"""

from __future__ import annotations

import os
from pathlib import Path

_HF_HOME = Path(__file__).resolve().parent / ".hf_cache"
_HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_HOME))

import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

# NLI multilíngue (MNLI + XNLI) — zero-shot em português; alternativa leve: MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli
DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

# Hipótese em português: o rótulo é inserido no {}.
HYPOTHESIS_PT = "Com base neste relato, a situação clínica descrita corresponde a {}."

# Rótulos contrastivos para o modelo escolher o mais compatível com o texto.
RISK_CANDIDATES: list[str] = [
    "risco baixo, sintomas leves ou inespecíficos, sem sinais de alarme",
    "risco moderado, sintomas que justificam avaliação médica em breve",
    "risco alto ou emergência, sinais graves ou potencialmente graves",
]

RISK_HELP: dict[str, str] = {
    RISK_CANDIDATES[0]: (
        "Orientação geral: repouso, hidratação, observação. "
        "Se piorar ou surgirem sinais de alerta, reavalie."
    ),
    RISK_CANDIDATES[1]: (
        "Procure um serviço de saúde (UBS, pronto-socorro ou consulta) "
        "conforme a gravidade e o tempo de evolução."
    ),
    RISK_CANDIDATES[2]: (
        "Situação possivelmente urgente: procure emergência ou acione o SAMU (192) "
        "conforme as regras da sua região."
    ),
}

EXAMPLE_SYMPTOMS: dict[str, str] = {
    "Ex.: resfriado leve": (
        "Há 2 dias: coriza leve, espirros, sem febre, sem falta de ar. "
        "Estado geral bom."
    ),
    "Ex.: dor abdominal moderada": (
        "Dor na barriga há 12 horas, moderada, sem febre alta. "
        "Consegue comer líquidos. Sem sangue nas fezes."
    ),
    "Ex.: sinais de alerta (simulado)": (
        "Dor no peito forte irradiando para braço esquerdo, suor frio e falta de ar "
        "de início há 20 minutos."
    ),
}


def _hub_token() -> str | None:
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return t if (t and t.strip()) else None


@st.cache_resource(show_spinner=False)
def load_classifier(model_id: str):
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "zero-shot-classification",
        model=model_id,
        device=device,
        token=_hub_token(),
    )


def classify_risk(symptoms: str, model_id: str, hypothesis_template: str) -> dict:
    clf = load_classifier(model_id)
    return clf(
        symptoms,
        candidate_labels=RISK_CANDIDATES,
        hypothesis_template=hypothesis_template,
        multi_label=False,
    )


def main() -> None:
    st.set_page_config(
        page_title="Triagem informativa (HF local)",
        page_icon="⚕️",
        layout="wide",
    )

    st.title("Triagem informativa de sintomas (modelo local)")
    st.warning(
        "**Aviso importante:** esta ferramenta é apenas uma **simulação educacional**. "
        "Não constitui diagnóstico, conduta médica ou emergência. "
        "Em caso de risco à vida, procure serviço de urgência ou ligue **192 (SAMU)** "
        "conforme sua região."
    )

    with st.sidebar:
        st.header("Modelo Hugging Face")
        model_id = st.text_input("ID do modelo", value=DEFAULT_MODEL)
        st.caption(
            "Classificação **zero-shot** (NLI multilíngue). A primeira execução baixa o modelo "
            "para `.hf_cache/` (~1,2 GB para o mDeBERTa base). Modelo mais leve: "
            "`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`."
        )
        st.caption(
            "Se o Hub exigir login: defina `HF_TOKEN` ou `HUGGING_FACE_HUB_TOKEN` e reinicie o app."
        )
        hypothesis_template = st.text_input(
            "Template da hipótese (deve conter `{}` para o rótulo)",
            value=HYPOTHESIS_PT,
        )
        if "{}" not in hypothesis_template:
            st.error("O template precisa incluir `{}` onde o rótulo será inserido.")

    col_a, col_b = st.columns((1, 1))

    with col_a:
        st.subheader("Seus sintomas")
        example = st.selectbox(
            "Carregar exemplo (opcional)",
            options=["(nenhum)"] + list(EXAMPLE_SYMPTOMS.keys()),
        )
        default_text = (
            EXAMPLE_SYMPTOMS[example] if example != "(nenhum)" else ""
        )
        symptoms = st.text_area(
            "Descreva os sintomas em português (idade, tempo de evolução, intensidade ajudam)",
            value=default_text,
            height=280,
            placeholder="Ex.: Febre 38,5°C há 1 dia, dor de garganta, sem falta de ar...",
        )

    with col_b:
        st.subheader("Seleção de risco (saída do modelo)")
        run = st.button("Analisar com o modelo local", type="primary")

    if not run:
        st.info(
            "Descreva os sintomas à esquerda e clique em **Analisar com o modelo local**."
        )
        return

    symptoms_clean = symptoms.strip()
    if not symptoms_clean:
        st.warning("Digite ou cole uma descrição dos sintomas.")
        return

    if "{}" not in hypothesis_template:
        return

    with st.spinner("Carregando modelo (se necessário) e classificando…"):
        try:
            result = classify_risk(
                symptoms_clean,
                (model_id or DEFAULT_MODEL).strip(),
                hypothesis_template,
            )
        except Exception as e:
            st.error(f"Falha na execução: {e}")
            return

    labels: list[str] = result["labels"]
    scores: list[float] = result["scores"]
    top_label = labels[0]
    top_score = scores[0]

    with col_b:
        tier = "—"
        if top_label == RISK_CANDIDATES[0]:
            tier = "Risco aparentemente baixo (pelo modelo)"
        elif top_label == RISK_CANDIDATES[1]:
            tier = "Risco moderado (pelo modelo)"
        else:
            tier = "Possível alto risco / emergência (pelo modelo)"

        st.metric("Categoria mais compatível", tier, delta=f"{top_score:.1%} confiança no rótulo")
        st.caption(RISK_HELP.get(top_label, ""))

    st.subheader("Distribuição entre os rótulos")
    df_scores = pd.DataFrame(
        {"Probabilidade (modelo)": scores},
        index=labels,
    )
    st.bar_chart(df_scores)

    with st.expander("Detalhes técnicos (rótulos e probabilidades)"):
        for lab, sc in zip(labels, scores, strict=True):
            st.write(f"- **{sc:.4f}** — {lab}")


if __name__ == "__main__":
    main()
