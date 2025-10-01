# Built-in imports
import os
import sys
from pathlib import Path

# Third-party imports
import torch
import ollama
from loguru import logger
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Local imports

load_dotenv()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXTENSION_WHITELIST_FILES = {
    ".txt",
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".jpg",
    ".jpeg",
    ".png",
}
# Logger configuration
logger.remove()
logger.add(sys.stdout, level="TRACE")


def generate_embeddings(
    model: SentenceTransformer, words: list[str]
) -> list[list[float]]:
    embeddings = model.encode(words)
    return embeddings


def crawl_directories(base_path: str) -> list[str]:
    all_items = os.listdir(base_path)
    directories = [d for d in all_items if os.path.isdir(os.path.join(base_path, d))]
    return directories


def main():
    model_id = "google/embeddinggemma-300M"
    hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")
    qdrant = QdrantClient(host="localhost", port=6333)
    model = SentenceTransformer(model_id, use_auth_token=hf_token).to(device=DEVICE)

    while True:
        user_input = input("Local Search Engine (type 'exit' to quit): ")
        if user_input.lower() == "exit":
            break

        user_input = [user_input]
        embedding = generate_embeddings(model, user_input)[0]

        logger.info("Generated Embedding:")
        logger.info(embedding)


def test_crawl():
    base_path = Path(
        r"C:\Users\user\OneDrive - Sampoerna University\Sampoerna University"
    )
    for file in base_path.rglob("*"):
        logger.info(file)


def test_embedding():
    # Generate embedding
    embedding = ollama.embed(model="embeddinggemma", input="Hello, world!")
    logger.info("Generated Embedding:")
    logger.info(embedding)


if __name__ == "__main__":
    main()
    # test_crawl()
    # test_embedding()
