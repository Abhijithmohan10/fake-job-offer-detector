from __future__ import annotations

from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image
from pypdf import PdfReader


class ExtractionResult:
    def __init__(self, text: str, metadata: dict[str, str], ocr_required_on_client: bool = False) -> None:
        self.text = text
        self.metadata = metadata
        self.ocr_required_on_client = ocr_required_on_client


def _extract_pdf(content: bytes) -> tuple[str, dict[str, str]]:
    reader = PdfReader(BytesIO(content))
    pages_text: list[str] = []
    for idx, page in enumerate(reader.pages[:25], start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append(txt)
    meta = {
        "format": "pdf",
        "pages": str(len(reader.pages)),
    }
    return "\n\n".join(pages_text).strip(), meta


def _extract_docx(content: bytes) -> tuple[str, dict[str, str]]:
    paragraphs: list[str] = []
    with zipfile.ZipFile(BytesIO(content)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid DOCX archive: missing word/document.xml")
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for para in root.findall(".//w:p", ns):
        runs = [node.text for node in para.findall(".//w:t", ns) if node.text]
        if runs:
            paragraphs.append("".join(runs))
    return "\n".join(paragraphs).strip(), {"format": "docx", "paragraphs": str(len(paragraphs))}


def _extract_eml(content: bytes) -> tuple[str, dict[str, str]]:
    msg = BytesParser(policy=policy.default).parsebytes(content)
    subject = str(msg.get("Subject", "") or "")
    sender = str(msg.get("From", "") or "")
    reply_to = str(msg.get("Reply-To", "") or "")

    body_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                body_parts.append(part.get_content())
    else:
        if msg.get_content_type() == "text/plain":
            body_parts.append(msg.get_content())

    header_lines = [
        f"Subject: {subject}" if subject else "",
        f"From: {sender}" if sender else "",
        f"Reply-To: {reply_to}" if reply_to else "",
    ]
    combined = "\n".join(line for line in header_lines if line) + "\n\n" + "\n".join(body_parts)
    return combined.strip(), {
        "format": "eml",
        "from": sender,
        "reply_to": reply_to,
        "subject": subject,
    }


def _extract_image_ocr(content: bytes, suffix: str) -> ExtractionResult:
    with Image.open(BytesIO(content)) as img:
        width, height = img.size
        img_format = img.format or suffix.lstrip(".").upper()

    meta = {
        "format": img_format.lower(),
        "dimensions": f"{width}x{height}",
    }
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        meta["ocr_engine"] = "client_tesseract_recommended"
        return ExtractionResult(text="", metadata=meta, ocr_required_on_client=True)

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(content)
        tmp.flush()
        proc = subprocess.run(
            [tesseract_bin, tmp.name, "stdout"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        extracted = (proc.stdout or "").strip()
        meta["ocr_engine"] = "server_tesseract"
        return ExtractionResult(text=extracted, metadata=meta, ocr_required_on_client=not bool(extracted))


def extract_text_from_file(filename: str, content: bytes) -> ExtractionResult:
    suffix = Path(filename or "upload.txt").suffix.lower()

    if suffix in (".txt", ".md", ".csv", ".log", ""):
        text = content.decode("utf-8", errors="replace").strip()
        return ExtractionResult(text=text, metadata={"format": suffix.lstrip(".") or "txt"})

    if suffix == ".pdf":
        text, meta = _extract_pdf(content)
        return ExtractionResult(text=text, metadata=meta)

    if suffix == ".docx":
        text, meta = _extract_docx(content)
        return ExtractionResult(text=text, metadata=meta)

    if suffix == ".eml":
        text, meta = _extract_eml(content)
        return ExtractionResult(text=text, metadata=meta)

    if suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
        return _extract_image_ocr(content, suffix)

    raise ValueError(f"Unsupported file format '{suffix}'. Supported: .pdf, .docx, .eml, .txt, .png, .jpg, .webp")
