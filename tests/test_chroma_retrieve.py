from screenplay_rag.chroma_retrieve import ChromaRetriever
from scripts.build_chroma_index import build_index


class FakeDocument:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class FakeVectorStore:
    def __init__(self):
        self.calls = []

    def similarity_search_with_relevance_scores(self, query, k, filter=None):
        self.calls.append((query, k, filter))
        return [
            (
                FakeDocument(
                    "EXT. FARM - EVENING\nThe farmer meets the general.",
                    {
                        "scene_number": 1,
                        "heading": "EXT. FARM - EVENING",
                        "source": "data/script.txt",
                        "text": "The farmer meets the general.",
                    },
                ),
                0.91,
            )
        ]


def test_chroma_retriever_maps_store_results_to_scene_shape():
    vector_store = FakeVectorStore()
    retriever = ChromaRetriever(vector_store=vector_store)

    results = retriever("Who meets the general?", [], top_k=1)

    assert vector_store.calls == [("Who meets the general?", 1, None)]
    assert results == [
        {
            "scene_number": 1,
            "heading": "EXT. FARM - EVENING",
            "source": "data/script.txt",
            "text": "The farmer meets the general.",
            "embedding_text": "EXT. FARM - EVENING\nThe farmer meets the general.",
            "score": 0.91,
        }
    ]


def test_chroma_retriever_filters_by_loaded_screenplay_ids():
    vector_store = FakeVectorStore()
    retriever = ChromaRetriever(vector_store=vector_store)
    scenes = [
        {"screenplay_id": "inception-2010"},
        {"screenplay_id": "tenet-2020"},
    ]

    retriever("Which scene?", scenes, top_k=2)

    assert vector_store.calls == [
        (
            "Which scene?",
            2,
            {"screenplay_id": {"$in": ["inception-2010", "tenet-2020"]}},
        )
    ]


class FakeIndexStore:
    def __init__(self):
        self.documents = {
            "sample:1": "old scene",
            "sample:2": "stale scene",
            "other:1": "unrelated screenplay",
        }
        self.deleted = []

    def get(self, where, include):
        screenplay_ids = set(where["screenplay_id"]["$in"])
        return {
            "ids": [
                document_id
                for document_id in self.documents
                if document_id.split(":", 1)[0] in screenplay_ids
            ]
        }

    def add_documents(self, documents, ids):
        self.documents.update(
            {
                document_id: document
                for document_id, document in zip(ids, documents)
            }
        )

    def delete(self, ids):
        self.deleted.extend(ids)
        for document_id in ids:
            self.documents.pop(document_id, None)


def test_build_index_upserts_stable_ids_and_prunes_stale_scenes(tmp_path):
    script_path = tmp_path / "sample.txt"
    script_path.write_text(
        "INT. ROOM - DAY\nThe first scene.\nEXT. STREET - NIGHT\nThe second scene.\n",
        encoding="utf-8",
    )
    vector_store = FakeIndexStore()

    assert build_index(script_path, vector_store=vector_store) == 2
    assert set(vector_store.documents) == {"sample:1", "sample:2", "other:1"}

    script_path.write_text("INT. ROOM - DAY\nThe revised scene.\n", encoding="utf-8")
    assert build_index(script_path, vector_store=vector_store) == 1
    assert set(vector_store.documents) == {"sample:1", "other:1"}
    assert vector_store.deleted == ["sample:2"]
    assert vector_store.documents["sample:1"].metadata["screenplay_id"] == "sample"
    assert vector_store.documents["sample:1"].metadata["text"].strip() == "The revised scene."

    assert build_index(script_path, vector_store=vector_store) == 1
    assert set(vector_store.documents) == {"sample:1", "other:1"}