import os
from io import BytesIO

import pymupdf as fitz
import streamlit as st
from docx import Document
from dotenv import load_dotenv
from google import genai


load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def extract_pdf_text(file_bytes: bytes) -> str:
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        sections = []
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                sections.append(f"\n--- Page {page_number} ---\n{text}")
    return "\n".join(sections)


def extract_docx_text(file_bytes: bytes) -> str:
    document = Document(BytesIO(file_bytes))
    sections = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            sections.append(paragraph.text.strip())
    for table in document.tables:
        for row in table.rows:
            sections.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(sections)


def split_text(text: str, chunk_size: int = 18000) -> list[str]:
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            split_at = text.rfind("\n", start, end)
            if split_at > start:
                end = split_at
        chunks.append(text[start:end].strip())
        start = end
    return [chunk for chunk in chunks if chunk]


def summarize_text(client, text: str, summary_length: str, language: str) -> str:
    length_instructions = {
        "Short": "Write a concise summary of approximately 150 words.",
        "Medium": "Write a clear summary of approximately 300-500 words.",
        "Detailed": "Write a comprehensive summary with detailed explanations.",
    }
    prompt = f"""
You are an expert document summarization assistant.
Analyze only the supplied document. Do not invent facts or references.
Preserve important technical terms and report unclear information as unclear.

SUMMARY LENGTH:
{length_instructions[summary_length]}

OUTPUT LANGUAGE:
{language}

Organize the response with these sections:
# 1. Document Overview
# 2. Main Summary
# 3. Key Points
# 4. Important Concepts and Definitions
# 5. Conclusion

DOCUMENT CONTENT:
{text}
"""
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return response.text


def generate_summary(client, text: str, summary_length: str, language: str) -> str:
    chunks = split_text(text)
    if not chunks:
        raise ValueError("No readable text was found.")
    if len(chunks) == 1:
        return summarize_text(client, chunks[0], summary_length, language)

    partial_summaries = []
    progress = st.progress(0)
    status = st.empty()
    for index, chunk in enumerate(chunks, start=1):
        status.write(f"Analyzing section {index} of {len(chunks)}...")
        partial_summaries.append(summarize_text(client, chunk, "Medium", language))
        progress.progress(index / len(chunks))

    status.write("Combining all section summaries...")
    combined = "\n\n".join(partial_summaries)
    final_summary = summarize_text(client, combined, summary_length, language)
    progress.empty()
    status.empty()
    return final_summary


def create_word_file(summary: str) -> bytes:
    document = Document()
    document.add_heading("AI Document Summary", level=0)
    for line in summary.splitlines():
        text = line.strip()
        if not text:
            document.add_paragraph("")
        elif text.startswith("#"):
            document.add_heading(text.lstrip("#").strip(), level=1)
        elif text.startswith("- "):
            document.add_paragraph(text[2:], style="List Bullet")
        else:
            document.add_paragraph(text)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def render_ai_summarizer():
    st.divider()
    st.subheader("AI Document Summarizer")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.warning("Gemini API key is not configured.")
        return

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        st.error(f"Unable to initialize Gemini: {exc}")
        return

    settings = st.columns(2)
    summary_length = settings[0].selectbox(
        "Summary length",
        ["Short", "Medium", "Detailed"],
        key="ai_summary_length",
    )
    language = settings[1].selectbox(
        "Summary language",
        ["English", "Myanmar", "Both English and Myanmar"],
        key="ai_summary_language",
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF or Word document",
        type=["pdf", "docx"],
        key="ai_summary_upload",
    )
    if uploaded_file is None:
        return

    st.caption(f"{uploaded_file.name} - {uploaded_file.size / 1024:.2f} KB")
    if st.button(
        "Generate AI Summary",
        type="primary",
        width="stretch",
        key="ai_summary_generate",
    ):
        try:
            file_bytes = uploaded_file.getvalue()
            if uploaded_file.name.lower().endswith(".pdf"):
                extracted_text = extract_pdf_text(file_bytes)
            else:
                extracted_text = extract_docx_text(file_bytes)
            if not extracted_text.strip():
                st.error("No readable text was found in the document.")
                return
            with st.spinner("Reading and analyzing your document..."):
                summary = generate_summary(
                    client,
                    extracted_text,
                    summary_length,
                    language,
                )
            st.session_state.ai_generated_summary = summary
            st.session_state.ai_summary_filename = uploaded_file.name
        except Exception as exc:
            st.error(f"An error occurred: {exc}")

    if "ai_generated_summary" in st.session_state:
        st.divider()
        st.markdown("### AI Generated Summary")
        st.html(
            """
            <style>
              .st-key-ai_summary_result {
                background-color: #FFFFFF;
                color: #111827;
              }
            </style>
            """
        )
        with st.container(border=True, key="ai_summary_result"):
            st.markdown(st.session_state.ai_generated_summary)
        download_columns = st.columns(2)
        download_columns[0].download_button(
            "Download TXT",
            data=st.session_state.ai_generated_summary,
            file_name="AI_Summary.txt",
            mime="text/plain",
            width="stretch",
            key="ai_summary_download_txt",
        )
        download_columns[1].download_button(
            "Download Word",
            data=create_word_file(st.session_state.ai_generated_summary),
            file_name="AI_Summary.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            width="stretch",
            key="ai_summary_download_docx",
        )
