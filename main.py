# Built-in imports
import os
import sys
from pathlib import Path

# Third-party imports
import torch
import ollama
import numpy as np
from loguru import logger
from dotenv import load_dotenv
from pymilvus import MilvusClient, model
from huggingface_hub import login
from transformers import pipeline
from sentence_transformers import SentenceTransformer

# Local imports

load_dotenv()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Logger configuration
logger.remove()
logger.add(sys.stdout, level="TRACE")


def crawl(base_path: str, only_dir=False) -> list[str]:
    all_items = os.listdir(base_path)

    names = []

    if only_dir:
        names = [d for d in all_items if os.path.isdir(os.path.join(base_path, d))]
        paths = [
            os.path.join(base_path, d)
            for d in all_items
            if os.path.isdir(os.path.join(base_path, d))
        ]
    else:
        names = [d for d in all_items if not os.path.isdir(os.path.join(base_path, d))]
        paths = [
            os.path.join(base_path, d)
            for d in all_items
            if not os.path.isdir(os.path.join(base_path, d))
        ]
    return paths, names


def generate_embeddings(
    embedding_fn: model.dense.SentenceTransformerEmbeddingFunction, subjects: list[str]
) -> list[list[float]]:
    return embedding_fn.encode_documents(subjects)


def generate_embeddings_for_database(
    embedding_fn: model.dense.SentenceTransformerEmbeddingFunction,
    subjects: list[str],
    paths: list[str],
) -> list[dict]:
    vectors = generate_embeddings(embedding_fn, subjects)
    data = [
        {"id": paths[i], "vector": vectors[i], "subject": subjects[i]}
        for i in range(len(vectors))
    ]

    return data


def search_files(client: MilvusClient, collection_name: str, subject_embeddings: str):
    raw = client.search(
        collection_name=collection_name, data=[subject_embeddings], limit=10
    )[0]
    only_texts = [d["id"] for d in raw]
    return raw, only_texts


def llm_process(llm_pipeline: pipeline, user_prompt: str, search_results: list[str]):

    search_results_str = ""
    for f in search_results:
        search_results_str += f + "\n"

    prompt = (
        f"{user_prompt}\n"
        "<search_result_from_database>\n"
        f"{search_results_str}"
        "<search_result_from_database>\n"
    )
    out = llm_pipeline(prompt)
    return out[0].get("generated_text")


def main():
    base_path = r"C:\Users\user\OneDrive - Sampoerna University\Sampoerna University"
    llm_model_name = "google/gemma-3n-e2b-it"
    embedding_model_name = "google/embeddinggemma-300M"
    milvus_client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")
    milvus_collection = "localsearch"
    login(token=os.getenv("HUGGINGFACE_HUB_TOKEN"))  # Login to HF
    embedding_fn = model.dense.SentenceTransformerEmbeddingFunction(
        model_name=embedding_model_name,
        device="cuda:0",  # 'cpu' or 'cuda:0'
    )
    llm_pipeline = pipeline(
        task="text-generation", model=llm_model_name, device_map="auto"
    )

    # # Setup embedding datas
    # directory_paths, directory_names = crawl(base_path, only_dir=True)
    # file_paths, file_names = crawl(base_path)
    # names = directory_names + file_names
    # paths = directory_paths + file_paths
    # logger.debug(f"directory_names: {directory_names}")
    # logger.debug(f"directory_names length: {len(directory_names)}")
    # logger.debug(f"file_name: {file_names}")
    # logger.debug(f"file_name: {len(file_names)}")

    # logger.debug(f"directory_paths: {directory_paths}")
    # logger.debug(f"directory_paths length: {len(directory_paths)}")
    # logger.debug(f"file_paths: {file_paths}")
    # logger.debug(f"file_paths length: {len(file_paths)}")

    # data_and_embeddings = generate_embeddings_for_database(
    #     embedding_fn=embedding_fn, subjects=names, paths=paths
    # )
    # res = milvus_client.upsert(collection_name=milvus_collection, data=data_and_embeddings)
    # logger.debug(f"Milvus response: {res}")

    while True:
        user_input = input("Local Search Engine (type 'exit' to quit): ")
        if user_input.lower() == "exit":
            break

        embedding = generate_embeddings(
            embedding_fn=embedding_fn, subjects=[user_input]
        )[0]
        logger.debug(f"User embedding format: {embedding}")

        raw_results, only_texts = search_files(
            client=milvus_client,
            collection_name=milvus_collection,
            subject_embeddings=embedding,
        )
        logger.debug(f"Search result: {raw_results}")

        llm_response = llm_process(
            llm_pipeline=llm_pipeline, user_prompt=user_input, search_results=only_texts
        )
        print("LLM Response")
        print(llm_response)


def test_pymilvus():
    client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")
    embedding_fn = model.dense.SentenceTransformerEmbeddingFunction(
        model_name="google/embeddinggemma-300M",  # Specify the model name
        device="cuda:0",  # Specify the device to use, e.g., 'cpu' or 'cuda:0'
    )

    # Text strings to search from.
    docs = [
        "Artificial intelligence was founded as an academic discipline in 1956.",
        "Alan Turing was the first person to conduct substantial research in AI.",
        "Born in Maida Vale, London, Turing was raised in southern England.",
    ]

    vectors = embedding_fn.encode_documents(docs)
    # The output vector has 768 dimensions, matching the collection that we just created.
    print("Dim:", embedding_fn.dim, vectors[0].shape)  # Dim: 768 (768,)

    # Each entity has id, vector representation, raw text, and a subject label that we use
    # to demo metadata filtering later.
    data = [
        {"id": i, "vector": vectors[i], "text": docs[i], "subject": "history"}
        for i in range(len(vectors))
    ]

    print("Data has", len(data), "entities, each with fields: ", data[0].keys())
    print("Vector dim:", len(data[0]["vector"]))
    logger.debug(data[0])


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


def test_hf_gemma3n():
    hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")
    login(token=hf_token)
    # choose the model id you want, e.g. "google/gemma-3n-E2B" or "google/gemma-3n-E4B"
    model_id = "google/gemma-3n-E2B"

    generator = pipeline(
        "text-generation", model=model_id, device=0
    )  # device=0 for GPU, omit or -1 for CPU
    out = generator("Write a short friendly intro about Gemma 3n.", max_new_tokens=150)
    print(out[0]["generated_text"])


if __name__ == "__main__":
    main()
    # test_crawl()
    # test_embedding()
    # test_hf_gemma3n()
    # test_fastembed()
    # test_pymilvus()
