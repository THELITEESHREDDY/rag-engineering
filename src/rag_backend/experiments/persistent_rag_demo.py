from rag_backend.persistent_vector_store import PersistentVectorStore
from rag_backend.pipeline import RAGPipeline

store = PersistentVectorStore(
    path="./data/qdrant_search_demo"
)

try:
    pipeline = RAGPipeline(store=store)

    answer = pipeline.ask(
        "How much annual vacation do I get?",
        top_k=1
    )

    print(answer)

finally:
    store.close()