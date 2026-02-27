import os
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import (
    CodeSplitter,
    MarkdownNodeParser,
    SentenceSplitter,
)
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

import hashlib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# tree-sitter-bash
# tree-sitter-c
# tree-sitter-cpp
# tree-sitter-css
# tree-sitter-html
# tree-sitter-java
# tree-sitter-javascript
# tree-sitter-json
# tree-sitter-python
# tree-sitter-sql
# tree-sitter-toml
# tree-sitter-typescript

SUPPORTED_EXTENSIONS = {".sh", ".py", ".js", ".ts", ".md", 
                        ".txt", ".html", ".toml", ".css", 
                        ".json", ".sql"}

LANGUAGE_MAPPING = {
    ".sh": "bash",
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".md": "markdown",
    ".txt": "text",
    ".html": "html",
    ".toml": "toml",
    ".css": "css",
    ".json": "json",
    ".sql": "sql"
}

# 1. Initialization
qdrant_client = QdrantClient(url="http://localhost:6333")
embed_model = FastEmbedEmbedding(model_name="jinaai/jina-embeddings-v2-base-code")

# Ensure collection exists
collection_name = "internal_docs"

# Idempotent collection creation
if not qdrant_client.collection_exists(collection_name):
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

def make_chunk_id(file_path: str, chunk_index: int) -> str:
    key = f"{file_path}::{chunk_index}"
    return hashlib.md5(key.encode()).hexdigest()

# 2. File Routing and Parsing Function
def process_document(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext not in SUPPORTED_EXTENSIONS:
        return []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
    except Exception as e:
        logger.warning(f"Could not read {file_path}: {e}")
        return []
    
    # Read the raw file
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    doc = Document(text=content, metadata={"file_name": os.path.basename(file_path), "file_path": file_path})
    
    # 3. Routing
    if ext == ".py":
        parser = CodeSplitter(language="python", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
    
    elif ext == ".js":
        parser = CodeSplitter(language="javascript", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".sh":
        parser = CodeSplitter(language="bash", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".ts":
        parser = CodeSplitter(language="typescript", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".html":
        parser = CodeSplitter(language="html", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".toml":
        parser = CodeSplitter(language="toml", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".css":
        parser = CodeSplitter(language="css", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".json":
        parser = CodeSplitter(language="json", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
        
    elif ext == ".sql":
        parser = CodeSplitter(language="sql", chunk_lines=50, chunk_lines_overlap=10)
        return parser.get_nodes_from_documents([doc])
                
    elif ext == ".md":
        parser = MarkdownNodeParser()
        return parser.get_nodes_from_documents([doc])
        
    else: # .txt
        parser = SentenceSplitter(chunk_size=500, chunk_overlap=50)
        return parser.get_nodes_from_documents([doc])

# 4. Main Loop
def ingest_codebase(root_dir: str):
    all_nodes, all_paths = [], []
    points_to_upsert =[]
    chunk_id = 0
    
    for dirpath, _, filenames in os.walk(root_dir):
        if "node_modules" in dirpath or ".git" in dirpath or ".history" in dirpath \
            or ".vscode" in dirpath or "__pycache__" in dirpath \
                or ".venv" in dirpath or "venv" in dirpath:
                    continue # Skip junk directories
            
        for file in filenames:
            file_path = os.path.join(dirpath, file)
            
            try:
                # Get chunked nodes based on file type
                nodes = process_document(file_path)
                
                # 5. Embed and prepare for Qdrant
                for node in nodes:
                    embedding = embed_model.get_text_embedding(node.get_content())
                    
                    point = PointStruct(
                        id=chunk_id,
                        vector=embedding,
                        payload={
                            "text": node.get_content(),
                            "file_name": node.metadata["file_name"],
                            "file_path": node.metadata["file_path"]
                        }
                    )
                    points_to_upsert.append(point)
                    chunk_id += 1
                    
            except Exception as e:
                print(f"Skipping {file_path} due to error: {e}")

    # Upsert in batches to Qdrant
    batch_size = 100
    for i in range(0, len(points_to_upsert), batch_size):
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points_to_upsert[i:i+batch_size]
        )
        print(f"Upserted batch {i} to {i+batch_size}")

# Run it
ingest_codebase("/path/to/your/repo_data")