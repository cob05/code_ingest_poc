import os
import uuid
import logging
from llama_index.core import Document
from llama_index.core.node_parser import (
    CodeSplitter,
    MarkdownNodeParser,
    SentenceSplitter,
)
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEBUG = True  # Set to True for verbose logging during development
SUPPORTED_EXTENSIONS = {".sh", ".py", ".js", ".ts", ".md", 
                        ".txt", ".html", ".toml", ".css", 
                        ".json", ".sql"}
SKIP_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "venv", ".history", ".vscode", ".idea"}
EMBEDDING_MODEL = "jinaai/jina-embeddings-v2-base-code"
COLLECTION_NAME = "internal_project"
EMBEDDING_DIM = 768
BATCH_SIZE = 100
CHUNK_LINES = 50
CHUNK_LINES_OVERLAP = 10
SENTENCE_CHUNK_SIZE = 500
SENTENCE_CHUNK_OVERLAP = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_chunk_id(file_path: str, chunk_index: int) -> str:
    """Generate a stable, deterministic UUID so re-runs are idempotent."""
    key = f"{file_path}::{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def ensure_collection(client: QdrantClient, collection_name: str = COLLECTION_NAME) -> None:
    """Create the Qdrant collection if it doesn't already exist."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        logger.info(f"Created collection '{collection_name}'.")
    else:
        logger.info(f"Collection '{collection_name}' already exists — skipping creation.")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def process_document(file_path: str) -> list:
    """
    Read a file and return a list of LlamaIndex nodes, routed by extension.
    Returns an empty list if the file type is unsupported or unreadable.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        logger.debug(f"Skipping unsupported file type: {file_path}")
        return []

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except Exception as e:
        logger.warning(f"Could not read {file_path}: {e}")
        return []

    if not content.strip():
        logger.debug(f"Skipping empty file: {file_path}")
        return []

    doc = Document(
        text=content,
        metadata={
            "file_name": os.path.basename(file_path),
            "file_path": file_path,
        },
    )

    if ext == ".py":
        parser = CodeSplitter(
            language="python",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".js":
        parser = CodeSplitter(
            language="javascript",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".sh":
        parser = CodeSplitter(
            language="bash",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".ts":
        parser = CodeSplitter(
            language="typescript",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".html":
        parser = CodeSplitter(
            language="html",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".toml":
        parser = CodeSplitter(
            language="toml",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".css":
        parser = CodeSplitter(
            language="css",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".json":
        parser = CodeSplitter(
            language="json",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".sql":
        parser = CodeSplitter(
            language="sql",
            chunk_lines=CHUNK_LINES,
            chunk_lines_overlap=CHUNK_LINES_OVERLAP,
        )
    elif ext == ".md":
        parser = MarkdownNodeParser()
    else:  # .txt
        parser = SentenceSplitter(
            chunk_size=SENTENCE_CHUNK_SIZE,
            chunk_overlap=SENTENCE_CHUNK_OVERLAP,
        )

    try:
        return parser.get_nodes_from_documents([doc])
    except Exception as e:
        logger.warning(f"Failed to parse {file_path}: {e}")
        return []


# ---------------------------------------------------------------------------
# Main ingestion loop
# ---------------------------------------------------------------------------
def ingest_codebase(
    root_dir: str,
    collection_name: str = COLLECTION_NAME,
    qdrant_url: str = "http://localhost:6333",
) -> None:
    logger.info(f"Starting ingestion from: {root_dir}")

    qdrant_client = QdrantClient(url=qdrant_url)
    embed_model = FastEmbedEmbedding(model_name=EMBEDDING_MODEL)
    ensure_collection(qdrant_client, collection_name)

    # --- Collect all nodes across the entire codebase first ----------------
    all_nodes = []
    files_processed = 0
    files_skipped = 0

    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Prune unwanted directories in-place so os.walk won't descend into them
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]

        for file in filenames:
            file_path = os.path.join(dirpath, file)
            nodes = process_document(file_path)

            if nodes:
                all_nodes.extend(nodes)
                files_processed += 1
                logger.debug(f"  Parsed {len(nodes)} chunks from {file_path}")
            else:
                files_skipped += 1

    logger.info(
        f"Parsed {files_processed} files ({files_skipped} skipped) → "
        f"{len(all_nodes)} total chunks."
    )

    if not all_nodes:
        logger.warning("No chunks to embed. Exiting.")
        return

    # --- Batch embed --------------------------------------------------------
    logger.info("Embedding chunks...")
    texts = [node.get_content() for node in all_nodes]

    try:
        embeddings = embed_model.get_text_embedding_batch(texts, show_progress=True)
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise

    # --- Build Qdrant points ------------------------------------------------
    points = []
    for i, (node, embedding) in enumerate(zip(all_nodes, embeddings)):
        point = PointStruct(
            id=make_chunk_id(node.metadata["file_path"], i),
            vector=embedding,
            payload={
                "text": node.get_content(),
                "file_name": node.metadata["file_name"],
                "file_path": node.metadata["file_path"],
            },
        )
        points.append(point)

    # --- Upsert in batches --------------------------------------------------
    logger.info(f"Upserting {len(points)} points to Qdrant in batches of {BATCH_SIZE}...")
    for i in range(0, len(points), BATCH_SIZE):
        batch = points[i : i + BATCH_SIZE]
        qdrant_client.upsert(collection_name=collection_name, points=batch)
        logger.info(f"  Upserted points {i} – {min(i + BATCH_SIZE, len(points))}")

    logger.info(
        f"Ingestion complete. {len(points)} chunks stored in '{collection_name}'."
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if DEBUG:
        logging.getLogger().setLevel(logging.DEBUG)

    target_dir = "C:\\Users\\cobrien\\projects\\ad-integrated-sessions"

    ingest_codebase(root_dir=target_dir)