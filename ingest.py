"""Read the original PDFs and build one reusable vector index per report."""
import hashlib
import os
import re
from functools import lru_cache
from errno import EXDEV
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf
from filelock import FileLock

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "Annual Reports"
UPLOADS = Path(os.environ.get("ASYNCSQUAD_UPLOADS", ROOT / "uploads"))
CACHE = Path(os.environ.get("ASYNCSQUAD_CACHE", ROOT / ".cache"))
DEFAULTS = ["TCS.pdf", "Infosys.pdf", "HCLTECH.pdf"]


def library():
    paths = [REPORTS / name for name in DEFAULTS]
    return [p for p in paths if p.is_file()] + sorted(UPLOADS.glob("*/*.pdf"))


@lru_cache(maxsize=128)
def _digest(path, size, modified):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fingerprint(path):
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns)


def save_upload(name, data):
    digest = hashlib.sha256(data).hexdigest()
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if not pdf.is_pdf or pdf.needs_pass or not len(pdf):
            raise ValueError("Choose a readable, unencrypted PDF.")
    UPLOADS.mkdir(exist_ok=True)
    with FileLock(str(UPLOADS / ".upload.lock")):
        for path in library():
            if fingerprint(path) == digest:
                return path
        folder = UPLOADS / digest
        folder.mkdir(exist_ok=True)
        title = re.sub(r"[^\w .()-]", "_", Path(name).stem).strip(" .")[:90]
        dest = folder / ((title or "Report") + ".pdf")
        for original in REPORTS.glob("*.pdf"):
            if fingerprint(original) == digest:
                try:
                    os.link(original, dest)
                except OSError as error:
                    if error.errno != EXDEV:
                        raise
                    break
                return dest
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, dest)
        return dest


@lru_cache(maxsize=1)
def vector_tools():
    import chromadb
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    from tokenizers import Tokenizer
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    model.DOWNLOAD_PATH = CACHE / "minilm"
    model(["annual report"])  # Fetch the model once and initialize its tokenizer.
    tokenizer = Tokenizer.from_file(str(model.DOWNLOAD_PATH / "onnx/tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, chunk_overlap=30,
        length_function=lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids),
    )
    db = chromadb.PersistentClient(path=str(CACHE / "chroma"))
    return db, model, splitter


def page_chunks(page, splitter):
    """Read blocks in page order. Keep detected table headers with their rows."""
    blocks = page.get_text("blocks", sort=True)
    tables = page.find_tables().tables
    items = []
    for table in tables:
        rows = table.extract()
        if not rows:
            continue
        headers = table.header.names
        above = [b[4].strip() for b in blocks if b[3] <= table.bbox[1]
                 and b[2] > table.bbox[0] and b[0] < table.bbox[2]]
        caption = " ".join(above[-1].split())[:120] if above else ""
        for row in rows if table.header.external else rows[1:]:
            cells = [f"{h or ''} {v}".strip() for h, v in zip(headers, row) if v]
            if cells:
                items.append((table.bbox[1], caption + "\n" + " | ".join(cells)))
    prose = []
    for b in blocks:
        if b[6] != 0:
            continue
        center = pymupdf.Point((b[0]+b[2])/2, (b[1]+b[3])/2)
        if any(center in pymupdf.Rect(t.bbox) for t in tables):
            continue
        prose.append(b[4].strip())
    parts = splitter.split_text("\n\n".join(prose))
    for _, row in items:
        parts.extend(splitter.split_text(row))
    return list(dict.fromkeys(text.strip() for text in parts if text.strip()))


def index_report(path, progress=lambda message: None):
    db, model, splitter = vector_tools()
    digest = fingerprint(path)
    name = "report-v1-" + digest[:48]
    with FileLock(str(CACHE / (name + ".lock"))):
        collection = db.get_or_create_collection(name, embedding_function=None,
            metadata={"ready": False}, configuration={"hnsw": {"space": "cosine"}})
        if collection.metadata.get("ready"):
            return collection
        pending = []
        def flush():
            if pending:
                ids, texts, pages = zip(*pending)
                collection.upsert(ids=list(ids), documents=list(texts),
                    metadatas=[{"page": n} for n in pages], embeddings=model(list(texts)))
                pending.clear()
        with pymupdf.open(path) as pdf:
            for page in pdf:
                for i, text in enumerate(page_chunks(page, splitter)):
                    pending.append((f"{page.number+1}-{i}", text, page.number+1))
                    if len(pending) >= 64:
                        flush()
                if page.number % 10 == 0:
                    progress(f"Indexing {path.stem} · page {page.number+1} of {len(pdf)}")
            flush()
        if not collection.count():
            raise ValueError(f"{path.name} has no extractable text. Choose a machine-readable report.")
        collection.modify(metadata={"ready": True})
        return collection


if __name__ == "__main__":
    for report in library():
        print(report.name, index_report(report, print).count(), "chunks", flush=True)
