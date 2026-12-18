from __future__ import annotations

from typing import Any

import streamlit as st
from dotenv import load_dotenv

from analyzer import analyze_experiment, get_api_key, get_model_name, test_connection
from documents import extract_uploaded_file

load_dotenv()

st.set_page_config(page_title="BioQuimIA", page_icon="🔬", layout="wide")

st.title("🔬 BioQuimIA")
st.caption(
    "Asistente educativo para revisar protocolos de química y biología. "
    "No certifica seguridad ni sustituye a un docente o responsable de laboratorio."
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Configuración")

    api_key = get_api_key()
    if not api_key:
        st.error("⚠️ No se encontró OPENAI_API_KEY. Crea un archivo `.env` o define la variable de entorno.")
        st.stop()

    st.success("✅ Clave de Groq cargada")
    st.caption(f"Modelo activo: `{get_model_name()}`")

    if st.button("🔌 Probar conexión con Groq"):
        try:
            reply = test_connection(api_key)
            st.success(f"Conexión OK. Respuesta del modelo: «{reply}»")
        except Exception as e:
            st.error(f"Error: {e}")

    st.divider()
    st.markdown(
        "**Consejo:** cuanto más completa sea la descripción y el protocolo, "
        "mejor será la detección de omisiones."
    )

# ---------- Entrada ----------
col1, col2 = st.columns(2)
with col1:
    area = st.selectbox(
        "Área",
        ["Química", "Biología", "Bioquímica", "Microbiología (bajo riesgo)", "Otro"],
    )
    experiment = st.text_input("Nombre del experimento", placeholder="Ej.: Prueba de almidón con lugol")
with col2:
    objective = st.text_area(
        "Objetivo o descripción breve",
        placeholder="Ej.: Identificar almidón en muestras vegetales mediante tinción con lugol.",
        height=80,
    )

st.subheader("🧪 Protocolo del usuario")
protocol_mode = st.radio(
    "¿Cómo quieres ingresar el protocolo?",
    ["Escribir texto", "Subir archivo"],
    horizontal=True,
    key="protocol_mode",
)

protocol_text = ""
if protocol_mode == "Escribir texto":
    protocol_text = st.text_area(
        "Pega aquí tu protocolo",
        height=220,
        placeholder="Describe materiales, pasos y observaciones...",
    )
else:
    protocol_file = st.file_uploader(
        "Sube el protocolo (PDF, DOCX, TXT o MD)",
        type=["pdf", "docx", "txt", "md"],
        key="protocol_file",
    )
    if protocol_file is not None:
        try:
            protocol_text = extract_uploaded_file(protocol_file)
            with st.expander("👁️ Texto extraído del protocolo"):
                st.text(protocol_text[:5000] + ("..." if len(protocol_text) > 5000 else ""))
        except Exception as e:
            st.error(f"No se pudo leer el protocolo: {e}")

st.subheader("📚 Fuente de referencia (opcional)")
st.caption(
    "Si aportas una fuente (libro, guía, paper), BioQuimIA puede señalar omisiones "
    "concretas con evidencia citada. Sin fuente, solo marcará posibles omisiones."
)
reference_mode = st.radio(
    "¿Cómo quieres ingresar la referencia?",
    ["Sin referencia", "Escribir texto", "Subir archivo"],
    horizontal=True,
    key="reference_mode",
)

reference_text = ""
if reference_mode == "Escribir texto":
    reference_text = st.text_area(
        "Pega aquí la referencia",
        height=200,
        placeholder="Fragmento de libro, guía de laboratorio, paper, etc.",
    )
elif reference_mode == "Subir archivo":
    reference_file = st.file_uploader(
        "Sube la referencia (PDF, DOCX, TXT o MD)",
        type=["pdf", "docx", "txt", "md"],
        key="reference_file",
    )
    if reference_file is not None:
        try:
            reference_text = extract_uploaded_file(reference_file)
            with st.expander("👁️ Texto extraído de la referencia"):
                st.text(reference_text[:5000] + ("..." if len(reference_text) > 5000 else ""))
        except Exception as e:
            st.error(f"No se pudo leer la referencia: {e}")

# ---------- Análisis ----------
st.divider()
analyze_btn = st.button("🚀 Analizar experimento", type="primary", width="stretch")

if analyze_btn:
    if not protocol_text.strip():
        st.warning("Debes proporcionar al menos el protocolo (texto o archivo).")
        st.stop()

    payload = {
        "area": area,
        "experiment": experiment or "(sin nombre)",
        "objective": objective or "(sin objetivo)",
        "protocol": protocol_text,
        "reference": reference_text or "[No se proporcionó referencia]",
    }

    with st.spinner("Analizando con Groq..."):
        try:
            result = analyze_experiment(api_key=api_key, payload=payload)
        except Exception as e:
            st.error(f"❌ {e}")
            st.stop()

    # -------- Renderizado del informe --------
    st.success("✅ Análisis completado")

    scope = result.get("scope_status", "requiere_revision")
    scope_colors = {
        "educativo_bajo_riesgo": "🟢",
        "requiere_revision": "🟡",
        "no_apto_para_instrucciones": "🔴",
    }
    st.markdown(
        f"### {scope_colors.get(scope, '🟡')} {result.get('experiment_title', 'Sin título')}"
    )
    st.markdown(f"**Estado del alcance:** `{scope}`")
    st.info(result.get("summary", ""))

    # Materiales
    st.subheader("🧫 Materiales y reactivos")
    materials = result.get("materials", [])
    if materials:
        st.dataframe(
            [
                {
                    "Nombre": m.get("name", ""),
                    "Categoría": m.get("category", ""),
                    "Estado": m.get("status", ""),
                    "Motivo": m.get("reason", ""),
                    "Evidencia": m.get("evidence", ""),
                    "Nota de seguridad": m.get("safety_note", ""),
                }
                for m in materials
            ],
            width="stretch",
        )
    else:
        st.write("No se listaron materiales.")

    # Pasos
    st.subheader("📋 Pasos del protocolo")
    steps = result.get("protocol_steps", [])
    if steps:
        for s in steps:
            st.markdown(
                f"**{s.get('number', '?')}.** {s.get('step', '')}  \n"
                f"<small>Origen: `{s.get('origin', '')}`</small>",
                unsafe_allow_html=True,
            )
    else:
        st.write("No se organizaron pasos (puede ser un protocolo no apto o vacío).")

    # Omisiones
    st.subheader("⚠️ Pasos o temas faltantes / ambiguos")
    missing = result.get("missing_or_unclear_steps", [])
    if missing:
        for item in missing:
            sev = item.get("severity", "")
            color = {"alta": "🔴", "media": "🟡", "baja": "🟢"}.get(sev, "⚪")
            with st.expander(f"{color} {item.get('step_or_topic', '')} — severidad {sev}"):
                st.markdown(f"**Por qué importa:** {item.get('why_it_matters', '')}")
                st.markdown(f"**Estado:** `{item.get('status', '')}`")
    else:
        st.write("No se detectaron omisiones relevantes.")

    # Seguridad
    st.subheader("🛡️ Alertas de seguridad")
    alerts = result.get("safety_alerts", [])
    if alerts:
        for a in alerts:
            st.warning(a)
    else:
        st.write("Sin alertas adicionales.")

    # Preguntas al supervisor
    st.subheader("❓ Preguntas para tu docente o responsable")
    questions = result.get("questions_for_supervisor", [])
    if questions:
        for q in questions:
            st.markdown(f"- {q}")
    else:
        st.write("Sin preguntas sugeridas.")

    # Residuos
    st.subheader("♻️ Residuos y limpieza")
    st.write(result.get("waste_and_cleanup", "No especificado."))

    # Comparación con la fuente
    st.subheader("🔍 Comparación con la fuente de referencia")
    st.write(result.get("source_comparison", "No especificado."))

    # Confianza
    st.caption(f"**Nota de confianza:** {result.get('confidence_note', '')}")

    # Descargar JSON
    import json as _json
    st.download_button(
        "💾 Descargar informe (JSON)",
        data=_json.dumps(result, ensure_ascii=False, indent=2),
        file_name=f"informe_{experiment or 'experimento'}.json",
        mime="application/json",
    )