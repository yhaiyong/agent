"""Run a real OpenSearch BM25 + kNN + RRF smoke integration."""
import os
import sys
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("ECHOMIND_ENV", "development")
os.environ.setdefault("ECHOMIND_SEED_DEMO_DOCS", "false")
os.environ.setdefault("OPENSEARCH_MIGRATE_FROM_CHROMA", "false")
os.environ["OPENSEARCH_INDEX"] = "echomind-it-" + hashlib.sha1(os.urandom(16)).hexdigest()[:12]
KnowledgeIndex = os.environ["OPENSEARCH_INDEX"]

from tooling.knowledge_base import KnowledgeBase


class Embeddings:
    """Deterministic 384-d test embedding; exercises OpenSearch kNN end to end."""
    def __call__(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 384
            for token in set(text.lower().split()):
                index = sum(token.encode("utf-8")) % len(vector)
                vector[index] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


def main():
    kb = KnowledgeBase.__new__(KnowledgeBase)
    from opensearchpy import OpenSearch
    endpoint = os.getenv("OPENSEARCH_URL", "http://localhost:19200")
    kb._opensearch = OpenSearch(hosts=[endpoint], timeout=10)
    kb.OPENSEARCH_INDEX = KnowledgeIndex
    kb._embedding_function = Embeddings()
    kb._write_lock = __import__("threading").RLock()
    assert kb._opensearch.ping(), "OpenSearch ping failed"
    kb._ensure_opensearch_index()
    docs = [
        {"document_id": "it-login", "title": "登录故障",
         "content": "HTTP 401 登录认证失败，检查令牌有效期并重新授权。"},
        {"document_id": "it-refund", "title": "退款规则",
         "content": "购买后七天内可申请退款，审核通过后退回原支付账户。"},
    ]
    kb.add_documents(docs)
    count = kb._opensearch.count(index=kb.OPENSEARCH_INDEX)["count"]
    assert count == 2, f"expected 2 indexed chunks, got {count}"
    kb._opensearch.indices.refresh(index=kb.OPENSEARCH_INDEX)

    bm25 = kb._opensearch_search("HTTP 401", 10)
    knn = kb._opensearch_vector_search("HTTP 401", 10)
    assert bm25, "BM25 exact-term search failed"
    assert any(item["title"] == "登录故障" for item in bm25), \
        f"BM25 missed the expected chunk: {bm25!r}"
    assert knn, "kNN search returned no candidates"
    fused = kb.search("HTTP 401", top_k=2)
    assert fused and fused[0]["retrieval_method"] == "opensearch_bm25+vector_rrf"
    assert fused[0]["title"] == "登录故障"
    replaced = kb.add_documents([{"document_id": "it-login", "title": "登录故障",
                                  "content": "HTTP 500 服务暂不可用，请稍后重试。"}])
    assert replaced == 1
    assert kb._opensearch.count(index=kb.OPENSEARCH_INDEX)["count"] == 2
    assert not any(item["title"] == "登录故障" for item in kb._opensearch_search("401", 10)), \
        "stale version remained searchable"
    final_count = kb._opensearch.count(index=kb.OPENSEARCH_INDEX)["count"]
    print({"index": kb.OPENSEARCH_INDEX, "count": count, "bm25_hits": len(bm25),
           "knn_hits": len(knn), "rrf_method": fused[0]["retrieval_method"],
           "replacement_count": final_count})
    kb._opensearch.indices.delete(index=kb.OPENSEARCH_INDEX)
    assert final_count == count


if __name__ == "__main__":
    main()
