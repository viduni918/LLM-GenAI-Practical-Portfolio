
from pathlib import Path
import hashlib
import re

# pyrefly: ignore[missing-import]
from langchain_community.document_loaders import PyMuPDFLoader
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore[missing-import]
from langchain_ollama import OllamaEmbeddings
# pyrefly: ignore[missing-import]
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION = "university_knowledge"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_vectorstore():
    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )


def ingest_pdf(uploaded_file):
    """Save and index a PDF uploaded through Streamlit."""

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    # Use a content hash to identify duplicate documents
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Clean the original filename
    filename = Path(uploaded_file.name).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    # Unique filename avoids overwriting other PDFs
    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    # Check whether this exact PDF has already been indexed
    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    if existing["ids"]:
        return f"Already indexed: {filename}"

    # Save PDF to data folder
    pdf_path.write_bytes(pdf_bytes)

    try:
        # Load PDF
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No extractable text found in PDF.")

        # Attach source information to every chunk
        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = saved_name

        # Stable IDs prevent duplicate entries
        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        return (
            f"Successfully indexed {filename} "
            f"({len(chunks)} chunks)"
        )

    except Exception:
        # Remove any partially indexed chunks
        partial = vectorstore.get(
            where={"file_hash": file_hash}
        )
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])

        # Remove PDF if ingestion failed
        pdf_path.unlink(missing_ok=True)
        raise


def list_documents():
    """Return the PDFs stored in the data folder."""
    return sorted(DATA_DIR.glob("*.pdf"))

class _LocalPDF:
    """Lets a PDF that is already on disk be passed to ingest_pdf()."""

    def __init__(self, path):
        self.name = path.name
        self._data = path.read_bytes()

    def getvalue(self):
        return self._data


def _is_managed(name):
    """True for files saved by ingest_pdf(), e.g. 'e420ab94c440_handbook.pdf'."""
    prefix, sep, _ = name.partition("_")
    return bool(sep) and len(prefix) == 12 and all(c in "0123456789abcdef" for c in prefix)


def ingest_existing_pdfs():
    """Index every new PDF that was placed manually in the data folder."""
    new_files = [p for p in sorted(DATA_DIR.glob("*.pdf")) if not _is_managed(p.name)]

    if not new_files:
        print("No new PDFs found in the data folder.")
        return

    for pdf_path in new_files:
        try:
            message = ingest_pdf(_LocalPDF(pdf_path))
            print(message)
            # ingest_pdf() saved a hash-named copy, so the original is no longer needed
            if message.startswith("Successfully"):
                pdf_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"Failed: {pdf_path.name} - {e}")


if __name__ == "__main__":
    ingest_existing_pdfs()