"""Build or update a persistent Chroma index from screenplay scenes."""

import argparse
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

from screenplay_rag.ingest import load_screenplays


SCRIPT_PATH = REPO_ROOT / "data" / "script.txt"
PERSIST_DIRECTORY = REPO_ROOT / "data" / "chroma"
COLLECTION_NAME = "screenplay_scenes"


def build_index(
    script_paths: list[Path] | Path = SCRIPT_PATH,
    persist_directory: Path = PERSIST_DIRECTORY,
    collection_name: str = COLLECTION_NAME,
    vector_store=None,
    embeddings=None,
) -> int:
    """Upsert selected scripts and remove their obsolete scene IDs."""
    paths = [script_paths] if isinstance(script_paths, Path) else script_paths
    scenes = load_screenplays(paths)
    screenplay_ids = sorted({str(scene["screenplay_id"]) for scene in scenes})
    from langchain_core.documents import Document

    if vector_store is None:
        from langchain_chroma import Chroma
        from langchain_ollama import OllamaEmbeddings

        embeddings = embeddings or OllamaEmbeddings(
            model=os.environ.get("OLLAMA_EMBED_MODEL", "granite-embedding:278m"),
            base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        )
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_directory),
        )
    documents = [
        Document(
            page_content=str(scene["embedding_text"]),
            metadata={
                "scene_number": scene["scene_number"],
                "heading": scene["heading"],
                "source": scene["source"],
                "screenplay_id": scene["screenplay_id"],
                "screenplay_title": scene["screenplay_title"],
                "text": scene["text"],
            },
        )
        for scene in scenes
    ]
    ids = [
        f"{scene['screenplay_id']}:{scene['scene_number']}" for scene in scenes
    ]
    existing = vector_store.get(
        where={"screenplay_id": {"$in": screenplay_ids}}, include=[]
    )
    existing_ids = set(existing.get("ids", []))
    vector_store.add_documents(documents=documents, ids=ids)
    stale_ids = existing_ids.difference(ids)
    if stale_ids:
        vector_store.delete(ids=sorted(stale_ids))
    print(f"Indexed {len(documents)} scenes for {len(screenplay_ids)} screenplay(s) in {persist_directory}")
    return len(documents)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build or update the screenplay Chroma index.")
    parser.add_argument("--scripts", nargs="+", default=[str(SCRIPT_PATH)])
    parser.add_argument("--persist-directory", type=Path, default=PERSIST_DIRECTORY)
    arguments = parser.parse_args(argv)
    build_index(
        [Path(path) for path in arguments.scripts],
        persist_directory=arguments.persist_directory,
    )


if __name__ == "__main__":
    main()