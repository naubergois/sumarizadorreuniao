"""
Streamlit: simula transcrições de reuniões e usa um modelo Hugging Face local
(seq2seq) para resumo e extração de insights em português.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

# Cache do Hugging Face no projeto — evita PermissionError quando ~/.cache
# pertence a outro usuário ou está com permissões incorretas.
_HF_HOME = Path(__file__).resolve().parent / ".hf_cache"
_HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_HOME))

import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_MODEL = "google/flan-t5-base"

SIMULATED_MEETINGS: dict[str, str] = {
    "Planejamento de sprint (produto)": """
Ana (PM): Boa tarde, time. Vamos fechar o escopo da sprint 24. Prioridade é o checkout com PIX e o relatório de churn.

Bruno (Eng): O PIX está 80% pronto. Falta webhooks de confirmação e testes de idempotência. Estimo mais três dias.

Carla (Design): Posso entregar os estados de erro e o fluxo de timeout até quarta. Preciso de copy final da legal.

Ana: Legal manda até amanhã. Sobre churn, precisamos do gráfico por cohort e export CSV.

Diego (Data): A query está pesada; vou materializar uma tabela diária. Primeira versão na sexta; se atrasar, aviso na daily.

Ana: Decidido: PIX e churn na sprint; se churn atrasar, entramos só com cohort sem export e deixamos CSV para a próxima.

Bruno: Risco: ambiente de homologação do PSP instável — vou abrir chamado e pedir janela de teste.

Todos: Combinado. Próximos passos: Bruno finaliza PIX, Carla entrega UI, Diego materializa churn, Ana alinha com legal.
""".strip(),
    "Kickoff com cliente (consultoria)": """
Mariana (Cliente): Queremos reduzir tempo de onboarding de 14 para 7 dias sem perder qualidade.

Rafael (Consultor): Mapeamos gargalos: contratos manuais, treinamento presencial único e falta de sandbox.

Mariana: Sandbox é prioridade; compliance precisa auditar logs de acesso.

Juliana (Consultora): Proposta: contrato eletrônico na semana 1, vídeos assíncronos + Q&A na semana 2, sandbox com dados sintéticos na semana 3.

Mariana: Aprovado com ressalva: logs retidos 90 dias e relatório mensal para auditoria.

Rafael: Métrica de sucesso: tempo médio até primeira transação válida < 7 dias e NPS onboarding > 40.

Mariana: Budget extra só se sandbox atrasar mais de uma semana — preciso avisar o board.

Rafael: Action items: Rafael fecha cronograma detalhado até sexta; Juliana inicia especificação do sandbox; Mariana envia política de retenção de logs.
""".strip(),
    "Postmortem de incidente (infra)": """
Fernando (SRE): Incidente P1: API de pagamentos com latência > 10s por 42 minutos. Causa raiz: pool de conexões esgotado após deploy da v2.3.1.

Patrícia (Backend): Bug na config — max_connections caiu para 20 em produção por variável de ambiente incorreta.

Fernando: Mitigação imediata: rollback e aumento temporário do pool. Usuários impactados ~12% das transações; nenhuma perda financeira confirmada.

Patrícia: Correção permanente: validação de env no pipeline e alerta se pool < 50.

Fernando: Follow-ups: ticket INFRA-441 para guardrails de deploy; runbook atualizado; simulação de carga na próxima terça.

Lucas (Produto): Comunicação externa foi tardia; precisamos template de status em até 1h para P1.

Fernando: Decisões: Patrícia corrige env e abre PR hoje; SRE agenda load test; Produto define template com marketing até quarta.
""".strip(),
}


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())


@lru_cache(maxsize=2)
def load_model_and_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return tokenizer, model, device


def generate_text(
    tokenizer,
    model,
    device: torch.device,
    prompt: str,
    max_input_tokens: int,
    max_new_tokens: int,
    num_beams: int,
) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            early_stopping=True,
        )
    text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    return _clean_whitespace(text)


def summarize_meeting(
    transcript: str,
    model_id: str,
    max_input_tokens: int,
    max_new_tokens: int,
    num_beams: int,
) -> str:
    tokenizer, model, device = load_model_and_tokenizer(model_id)
    prompt = (
        "Resuma a reunião abaixo em português em um único parágrafo claro, "
        "mencionando objetivo, decisões principais e riscos se houver:\n\n"
        f"{transcript}"
    )
    return generate_text(
        tokenizer,
        model,
        device,
        prompt,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )


def extract_insights(
    transcript: str,
    model_id: str,
    max_input_tokens: int,
    max_new_tokens: int,
    num_beams: int,
) -> str:
    tokenizer, model, device = load_model_and_tokenizer(model_id)
    prompt = (
        "Com base na transcrição, liste em português, com marcadores curtos, "
        "nesta ordem: 1) Decisões 2) Próximos passos (com responsável se citado) "
        "3) Riscos ou bloqueios 4) Métricas ou prazos mencionados:\n\n"
        f"{transcript}"
    )
    return generate_text(
        tokenizer,
        model,
        device,
        prompt,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )


def main() -> None:
    st.set_page_config(
        page_title="Sumarizador de reuniões (HF local)",
        page_icon="📝",
        layout="wide",
    )
    st.title("Sumarizador e insights de reuniões (modelo local)")
    st.caption(
        "Usa um modelo seq2seq do Hugging Face carregado na máquina (CPU ou GPU). "
        "Primeira execução baixa os pesos do modelo."
    )

    with st.sidebar:
        st.header("Configuração")
        model_id = st.text_input("ID do modelo no Hugging Face", value=DEFAULT_MODEL)
        max_input_tokens = st.slider("Máx. tokens de entrada", 256, 1024, 512, 64)
        max_new_tokens = st.slider("Máx. tokens gerados (saída)", 64, 512, 256, 32)
        num_beams = st.slider("Beam search (qualidade ↑, tempo ↑)", 1, 8, 4)
        if torch.cuda.is_available():
            st.success("GPU CUDA disponível — inferência mais rápida.")
        else:
            st.info("Rodando em CPU — a primeira geração pode levar um minuto.")

    col_left, col_right = st.columns((1, 1))

    with col_left:
        st.subheader("Transcrição simulada")
        preset = st.selectbox(
            "Cenário de reunião",
            options=list(SIMULATED_MEETINGS.keys()),
        )
        custom = st.checkbox("Editar / colar transcrição personalizada")
        if custom:
            transcript = st.text_area(
                "Transcrição",
                value=SIMULATED_MEETINGS[preset],
                height=320,
            )
        else:
            transcript = SIMULATED_MEETINGS[preset]
            st.text_area(
                "Transcrição (somente leitura — marque editar para alterar)",
                value=transcript,
                height=320,
                disabled=True,
            )

    with col_right:
        st.subheader("Resultados")
        run = st.button("Gerar resumo e insights", type="primary")

    if run:
        transcript = transcript.strip()
        if not transcript:
            st.warning("Cole ou selecione uma transcrição não vazia.")
            return
        with st.spinner("Carregando modelo (se necessário) e gerando texto…"):
            try:
                summary = summarize_meeting(
                    transcript,
                    model_id.strip() or DEFAULT_MODEL,
                    max_input_tokens,
                    max_new_tokens,
                    num_beams,
                )
                insights = extract_insights(
                    transcript,
                    model_id.strip() or DEFAULT_MODEL,
                    max_input_tokens,
                    max_new_tokens,
                    num_beams,
                )
            except Exception as e:
                st.error(f"Falha na geração: {e}")
                return

        tab_sum, tab_ins = st.tabs(["Resumo", "Insights"])
        with tab_sum:
            st.markdown(summary)
        with tab_ins:
            st.markdown(insights)
    else:
        st.info(
            "Escolha um cenário à esquerda e clique em **Gerar resumo e insights**."
        )


if __name__ == "__main__":
    main()
