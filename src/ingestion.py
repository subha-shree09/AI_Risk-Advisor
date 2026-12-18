import os
import io
import re
import csv
from typing import List, Dict, Any, Optional
import pypdf
import docx
import pandas as pd

class DocumentIngestionEngine:
    """
    Ingests and parses varied project artifacts:
    - PDF (Proposals, SRS, Design specs)
    - DOCX (Meeting minutes, technical architectures)
    - CSV (Sprint tasks, bug trackers, action item logs)
    - Plain text / Markdown (Sprint updates, developer notes)
    """

    SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".csv", ".txt", ".md"]

    @classmethod
    def parse_file(cls, file_name: str, file_bytes: bytes) -> Dict[str, Any]:
        """
        Parses a single file byte stream into structured text and metadata.
        """
        ext = os.path.splitext(file_name)[1].lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {ext}. Supported: {cls.SUPPORTED_EXTENSIONS}")

        content_text = ""
        metadata: Dict[str, Any] = {
            "filename": file_name,
            "file_type": ext.lstrip("."),
            "char_count": 0,
            "line_count": 0,
            "inferred_doc_type": cls._infer_document_type(file_name)
        }

        if ext == ".pdf":
            content_text = cls._extract_pdf(file_bytes)
        elif ext == ".docx":
            content_text = cls._extract_docx(file_bytes)
        elif ext == ".csv":
            content_text = cls._extract_csv(file_bytes)
        elif ext in [".txt", ".md"]:
            content_text = cls._extract_text(file_bytes)

        # Normalize whitespace
        content_text = re.sub(r'\r\n', '\n', content_text)
        metadata["char_count"] = len(content_text)
        metadata["line_count"] = len(content_text.splitlines())

        return {
            "metadata": metadata,
            "text": content_text
        }

    @staticmethod
    def _extract_pdf(file_bytes: bytes) -> str:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"--- [Page {idx+1}] ---\n{text.strip()}")
        return "\n\n".join(pages_text)

    @staticmethod
    def _extract_docx(file_bytes: bytes) -> str:
        doc = docx.Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        
        # Also extract table cells
        tables_text = []
        for table in doc.tables:
            for row in table.rows:
                row_str = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                if row_str:
                    tables_text.append(row_str)
        
        combined = []
        if paragraphs:
            combined.append("\n".join(paragraphs))
        if tables_text:
            combined.append("\n[Structured Tables]:\n" + "\n".join(tables_text))
        return "\n\n".join(combined)

    @staticmethod
    def _extract_csv(file_bytes: bytes) -> str:
        # Try decoding as utf-8 or latin-1
        try:
            decoded = file_bytes.decode('utf-8')
        except UnicodeDecodeError:
            decoded = file_bytes.decode('latin-1')

        try:
            df = pd.read_csv(io.StringIO(decoded))
            # Format nicely as readable text representation
            output = [f"CSV Task/Data Records (Columns: {', '.join(df.columns)}):"]
            for idx, row in df.iterrows():
                row_items = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
                output.append(f"Row {idx+1}: " + " | ".join(row_items))
            return "\n".join(output)
        except Exception:
            return decoded

    @staticmethod
    def _extract_text(file_bytes: bytes) -> str:
        try:
            return file_bytes.decode('utf-8')
        except UnicodeDecodeError:
            return file_bytes.decode('latin-1', errors='replace')

    @staticmethod
    def _infer_document_type(filename: str) -> str:
        name = filename.lower()
        if any(k in name for k in ["srs", "requirement", "spec", "specification"]):
            return "SRS / Requirements"
        if any(k in name for k in ["proposal", "project_charter", "charter"]):
            return "Project Proposal"
        if any(k in name for k in ["meeting", "minutes", "mom", "sync"]):
            return "Meeting Notes"
        if any(k in name for k in ["task", "sprint", "backlog", "jira", "todo"]):
            return "Task List / Sprint Backlog"
        if any(k in name for k in ["status", "update", "progress", "report"]):
            return "Progress Update"
        return "General Project Artifact"
