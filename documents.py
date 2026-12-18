from __future__ import annotations

from io import BytesIO
from typing import Any

MAX_EXTRACTED_CHARS = 35_000


def extract_uploaded_file(uploaded_file: Any) -> str:
    """Extrae texto de PDF, DOCX, TXT o Markdown subido."""
    if uploaded_file is None:
        return ""

    filename = getattr(uploaded_file, "name", "archivo").lower()
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("El archivo seleccionado está vacío.")

    try:
        if filename.endswith((".txt", ".md")):
            text = raw.decode("utf-8-sig")
        elif filename.endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(raw))
            chunks = []
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                chunks.append(f"--- Página {page_number} ---\n{page_text}")
            text = "\n\n".join(chunks)
            if not text.strip():
                raise ValueError(
                    "No se pudo extraer texto del PDF. Puede ser un documento escaneado; "
                    "usa una versión con texto seleccionable o transcribe el fragmento autorizado."
                )
        elif filename.endswith(".docx"):
            from docx import Document

            document = Document(BytesIO(raw))
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            for table in document.tables:
                for row in table.rows:
                    text += "\n" + " | ".join(cell.text for cell in row.cells)
        else:
            raise ValueError("Formato no compatible. Usa PDF, DOCX, TXT o MD.")
    except UnicodeDecodeError as exc:
        raise ValueError("No se pudo leer el archivo de texto como UTF-8.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "No se pudo extraer el contenido del archivo. Comprueba el formato y vuelve a intentarlo."
        ) from exc

    text = text.strip()
    if len(text) > MAX_EXTRACTED_CHARS:
        text = text[:MAX_EXTRACTED_CHARS]
        text += "\n\n[Texto truncado por superar el límite de extracción de BioQuimIA.]"
    if not text:
        raise ValueError("El archivo no contiene texto que pueda analizarse.")
    return text