"""
RAG 知识库 —— 基于 ChromaDB 的真实检索实现。

功能：
  1. 文档导入：将文本切片后存入 ChromaDB（自动生成 Embedding）
  2. 语义检索：根据 query 从知识库中检索最相关的文档片段
  3. 与 MCP 工具框架集成：作为 knowledge_search 工具的真实 handler

ChromaDB 在这里的角色：
  - memory/ 中用于存储对话记忆（情景记忆 + 用户画像）
  - 这里用于存储知识库文档（RAG 检索）
  两者是不同的 collection，互不干扰。
"""
import asyncio
import hashlib
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

try:
    import chromadb
except ModuleNotFoundError:  # OpenSearch-only deployment does not need the Chroma client.
    chromadb = None

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    基于 ChromaDB 的 RAG 知识库。

    ChromaDB 内置了 Embedding 模型（all-MiniLM-L6-v2），
    调用 add() 时自动生成向量，query() 时自动做语义匹配。
    不需要额外调用 Anthropic Embeddings API。
    """

    COLLECTION_NAME = "knowledge_base"
    OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "echomind-knowledge-v4")
    VECTOR_DIMENSION = int(os.getenv("OPENSEARCH_VECTOR_DIMENSION", "384"))
    RRF_K = 60
    RRF_BM25_WEIGHT = 1.0
    RRF_VECTOR_WEIGHT = 1.0
    RRF_CANDIDATE_MULTIPLIER = 4

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
        opensearch_url: Optional[str] = None,
    ):
        # 优先连接 OpenSearch；仅在需要迁移旧知识或本地降级时连接 ChromaDB。
        self._write_lock = threading.RLock()
        self._opensearch = None
        endpoint = opensearch_url or os.getenv("OPENSEARCH_URL", "http://localhost:9200")
        required = os.getenv("ECHOMIND_ENV", "development").lower() == "production"
        try:
            from opensearchpy import OpenSearch
            self._opensearch = OpenSearch(hosts=[endpoint], timeout=5, use_ssl=endpoint.startswith("https://"),
                                          verify_certs=endpoint.startswith("https://"))
            if not self._opensearch.ping():
                raise ConnectionError("OpenSearch ping failed")
            self._ensure_opensearch_index()
            logger.info("知识库 OpenSearch 已连接: %s", endpoint)
        except Exception as ex:
            if required:
                raise RuntimeError("生产环境知识库 OpenSearch 不可用") from ex
            logger.warning("OpenSearch 不可用，知识库检索暂时回退到旧 ChromaDB 数据: %s", type(ex).__name__)
            self._opensearch = None

        self._client = None
        self._collection = None
        self._embedding_function = None
        if self._opensearch is not None:
            self._embedding_function = self._default_embedding_function()
            if os.getenv("OPENSEARCH_MIGRATE_FROM_CHROMA", "true").lower() in {"1", "true", "yes"}:
                try:
                    self._connect_legacy_chroma(chroma_host, chroma_port, chroma_path)
                    self._migrate_chroma_documents()
                except Exception as ex:
                    logger.warning("迁移旧 Chroma 知识失败，继续使用 OpenSearch: %s", type(ex).__name__)
        else:
            self._connect_legacy_chroma(chroma_host, chroma_port, chroma_path)
            self._embedding_function = self._collection._embedding_function

        # 如果 OpenSearch 知识索引为空，导入默认文档。
        seed_demo = os.getenv("ECHOMIND_SEED_DEMO_DOCS", "true").lower() in {"1", "true", "yes"}
        if os.getenv("ECHOMIND_ENV", "development").lower() != "production" and seed_demo and self.doc_count == 0:
            self._load_default_docs()

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def _connect_legacy_chroma(self, host: str, port: int, path: str) -> None:
        if chromadb is None:
            raise RuntimeError("ChromaDB package is required to migrate or use the legacy knowledge store")
        try:
            self._client = chromadb.HttpClient(host=host, port=port,
                settings=chromadb.Settings(anonymized_telemetry=False))
            self._client.heartbeat()
            self._use_server = True
        except Exception:
            self._client = chromadb.PersistentClient(path=path,
                settings=chromadb.Settings(anonymized_telemetry=False))
            self._use_server = False
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME, metadata={"description": "EchoMind legacy RAG migration source"})


    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "content": "..."}, ...]
        长文档会自动切片（每片 500 字）。
        """
        # 相同文档身份在同一批次只采用最后一个版本，避免重复 ID。
        if self._opensearch is None and self._collection is None:
            raise RuntimeError("知识库检索存储不可用")
        prepared = {}
        for doc in documents:
            title, content = doc.get("title", ""), doc.get("content", "")
            if not isinstance(title, str) or not isinstance(content, str):
                raise ValueError("文档 title 和 content 必须是字符串")
            if not title.strip() or not content.strip():
                raise ValueError("文档标题和内容不能为空")
            explicit_id = doc.get("document_id")
            if explicit_id is not None and (not isinstance(explicit_id, str) or not explicit_id.strip()):
                raise ValueError("document_id 必须是非空字符串")
            identity = json.dumps(["explicit", explicit_id] if explicit_id else ["title", title], ensure_ascii=True)
            if not isinstance(identity, str):
                raise ValueError("document_id 必须是字符串")
            prepared[identity] = (title, content, bool(doc.get("document_id")))

        count = 0
        with self._write_lock:
            for identity, (title, content, explicit) in prepared.items():
                document_id = hashlib.sha256(identity.encode()).hexdigest()
                chunks = self._chunk_text(content, chunk_size=500)
                version = hashlib.sha256(content.encode()).hexdigest()
                ids = [f"{document_id}:{i}" for i in range(len(chunks))]
                count += len(chunks)
                if self._opensearch is not None:
                    self._sync_opensearch_document(document_id, title, version, chunks)
                elif self._collection is not None:
                    existing = self._collection.get(where={"document_id": document_id}, include=["metadatas"])
                    old_ids = set(existing["ids"])
                    kind, value = json.loads(identity)
                    legacy_identity = value if explicit else f"title:{title}"
                    if not explicit or not value.startswith("title:"):
                        legacy_id = hashlib.sha256(legacy_identity.encode()).hexdigest()
                        previous = self._collection.get(where={"document_id": legacy_id}, include=["metadatas"])
                        old_ids.update(i for i, meta in zip(previous["ids"], previous["metadatas"])
                                       if (meta or {}).get("title") == title)
                    if not explicit:
                        legacy = self._collection.get(where={"title": title}, include=["metadatas"])
                        old_ids.update(i for i, meta in zip(legacy["ids"], legacy["metadatas"])
                                       if not (meta or {}).get("document_id"))
                    self._collection.upsert(ids=ids, documents=chunks, metadatas=[
                        {"title": title, "document_id": document_id, "version": version,
                         "chunk_index": i, "total_chunks": len(chunks)} for i in range(len(chunks))
                    ])
                    stale = old_ids - set(ids)
                    if stale:
                        self._collection.delete(ids=list(stale))
        logger.info("知识库写入 %s 个文档片段", count)
        return count

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        """异步导入文档；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.add_documents, documents)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """OpenSearch BM25 与 kNN 向量候选通过 RRF 融合后返回。"""
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k 必须是 1–20 的整数")
        query = query.strip() if isinstance(query, str) else ""
        if not query:
            return []
        candidate_k = min(max(top_k * self.RRF_CANDIDATE_MULTIPLIER, 20), 100)
        bm25_ranked = []
        if self._opensearch is not None:
            try:
                bm25_ranked = self._opensearch_search(query, candidate_k)
            except Exception as exc:
                logger.warning("OpenSearch BM25 查询失败，尝试向量降级: %s", type(exc).__name__)
        vector_ranked = []
        vector_error = None
        if self._opensearch is not None:
            try:
                vector_ranked = self._opensearch_vector_search(query, candidate_k)
            except Exception as exc:
                vector_error = exc
                logger.warning("OpenSearch kNN 召回失败，尝试 BM25 降级: %s", type(exc).__name__)
        elif self._collection is not None:
            try:
                count = self._collection.count()
                if count:
                    results = self._collection.query(query_texts=[query], n_results=min(candidate_k, count))
                    vector_ranked = [{"title": meta.get("title", ""), "content": doc,
                        "chunk": meta.get("chunk_index", 0), "document_id": meta.get("document_id", ""),
                        "version": meta.get("version", ""), "score": round(1.0-dist, 4), "_id": chunk_id}
                        for chunk_id, doc, meta, dist in zip(results["ids"][0], results["documents"][0],
                            results["metadatas"][0], results["distances"][0])]
            except Exception as exc:
                vector_error = exc

        if not bm25_ranked and not vector_ranked and self._opensearch is not None and not vector_error:
            raise RuntimeError("OpenSearch 与 ChromaDB 均未返回可用检索结果")

        if not bm25_ranked and not vector_ranked:
            if vector_error:
                raise vector_error
            return []

        fused: Dict[str, float] = {}
        items_by_id: Dict[str, Dict[str, Any]] = {}
        for weight, ranked in ((self.RRF_BM25_WEIGHT, bm25_ranked),
                               (self.RRF_VECTOR_WEIGHT, vector_ranked)):
            for rank, item in enumerate(ranked, start=1):
                chunk_id = item["_id"]
                fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (self.RRF_K + rank)
                items_by_id.setdefault(chunk_id, item)
        ordered = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))[:top_k]
        retrieval_method = ("opensearch_bm25+vector_rrf" if vector_ranked and bm25_ranked else
                            ("opensearch_knn" if self._opensearch and vector_ranked else
                             ("opensearch_bm25_fallback" if bm25_ranked else "vector")))
        return [{**{k: v for k, v in items_by_id[chunk_id].items() if k != "_id"},
                 "score": round(fused[chunk_id], 6),
                 "retrieval_method": retrieval_method}
                for chunk_id in ordered]

    def _ensure_opensearch_index(self) -> None:
        if self._opensearch.indices.exists(index=self.OPENSEARCH_INDEX):
            return
        body = {"settings": {"index": {"knn": True, "knn.algo_param.ef_search": 100},
            "analysis": {"tokenizer": {
            "cjk_ngram_tokenizer": {"type": "ngram", "min_gram": 2, "max_gram": 3,
                "token_chars": ["letter", "digit"]}}, "analyzer": {
            "cjk_ngram_analyzer": {"type": "custom", "tokenizer": "cjk_ngram_tokenizer",
                "filter": ["lowercase"]}, "cjk_ngram_search": {"type": "custom",
                "tokenizer": "standard", "filter": ["lowercase", "cjk_bigram"]}},
            "filter": {"cjk_bigram": {"type": "cjk_bigram", "ignored_scripts": []}}}},
            "mappings": {"properties": {
            "title": {"type": "text", "fields": {"cjk": {"type": "text", "analyzer": "cjk_ngram_analyzer", "search_analyzer": "cjk_ngram_search"}}},
            "content": {"type": "text", "fields": {"cjk": {"type": "text", "analyzer": "cjk_ngram_analyzer", "search_analyzer": "cjk_ngram_search"}}},
            "document_id": {"type": "keyword"}, "version": {"type": "keyword"},
            "chunk": {"type": "integer"},
            "embedding": {"type": "knn_vector", "dimension": self.VECTOR_DIMENSION, "method": {
                "name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"}},
        }}}
        self._opensearch.indices.create(index=self.OPENSEARCH_INDEX, body=body)

    def _ensure_embedding_function(self) -> None:
        if self._embedding_function is None:
            self._embedding_function = self._default_embedding_function()

    @staticmethod
    def _default_embedding_function():
        if chromadb is None:
            raise RuntimeError("ChromaDB package is required for the default embedding function")
        return chromadb.utils.embedding_functions.DefaultEmbeddingFunction()

    def _sync_opensearch_document(self, document_id: str, title: str, version: str, chunks: List[str]) -> None:
        query = {"query": {"term": {"document_id": document_id}}}
        self._opensearch.delete_by_query(index=self.OPENSEARCH_INDEX, body=query, refresh=True, conflicts="proceed")
        embeddings = self._embedding_function(chunks)
        for offset in range(0, len(chunks), 200):
            operations = []
            for index, content in enumerate(chunks[offset:offset + 200], start=offset):
                chunk_id = f"{document_id}:{index}"
                operations.extend([{"index": {"_index": self.OPENSEARCH_INDEX, "_id": chunk_id}},
                                   {"title": title, "content": content, "document_id": document_id,
                                    "version": version, "chunk": index,
                                    "embedding": list(embeddings[index])}])
            if operations:
                response = self._opensearch.bulk(body=operations, refresh=True)
                if response.get("errors"):
                    raise RuntimeError("OpenSearch 批量索引失败")

    def _opensearch_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        text_query = {"multi_match": {"query": query, "fields": ["title^2", "content"],
            "type": "best_fields", "operator": "or"}}
        cjk_query = {"multi_match": {"query": query, "fields": ["title.cjk^2", "content.cjk"],
            "type": "best_fields", "operator": "or"}}
        response = self._opensearch.search(index=self.OPENSEARCH_INDEX, size=top_k, body={"query": {
            "bool": {"should": [text_query, cjk_query], "minimum_should_match": 1}}})
        items = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit.get("_source", {})
            items.append({"title": source.get("title", ""), "content": source.get("content", ""),
                "chunk": source.get("chunk", 0), "document_id": source.get("document_id", ""),
                "version": source.get("version", ""), "score": hit.get("_score", 0), "_id": hit.get("_id")})
        return items

    def _opensearch_vector_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        vector = list(self._embedding_function([query])[0])
        response = self._opensearch.search(index=self.OPENSEARCH_INDEX, size=top_k, body={"query": {
            "knn": {"embedding": {"vector": vector, "k": top_k}}}})
        items = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit.get("_source", {})
            items.append({"title": source.get("title", ""), "content": source.get("content", ""),
                "chunk": source.get("chunk", 0), "document_id": source.get("document_id", ""),
                "version": source.get("version", ""), "score": hit.get("_score", 0), "_id": hit.get("_id")})
        return items

    def _migrate_chroma_documents(self) -> None:
        """启动时把旧知识集合补齐到 OpenSearch，便于无损切换召回存储。"""
        count = self._collection.count()
        if not count:
            return
        groups: Dict[str, Dict[str, Any]] = {}
        batch = self._collection.get(include=["documents", "metadatas"])
        for chunk_id, content, meta in zip(batch.get("ids", []), batch.get("documents", []),
                                            batch.get("metadatas", [])):
            meta = meta or {}
            document_id = meta.get("document_id") or chunk_id.rsplit(":", 1)[0]
            group = groups.setdefault(document_id, {"title": meta.get("title", ""),
                "version": meta.get("version", ""), "chunks": {}})
            group["chunks"][int(meta.get("chunk_index", 0))] = content
        for document_id, group in groups.items():
            chunks = [value for _, value in sorted(group["chunks"].items())]
            self._sync_opensearch_document(document_id, group["title"], group["version"], chunks)

    async def search_async(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """异步检索；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.search, query, top_k)

    @property
    def doc_count(self) -> int:
        if self._opensearch is not None:
            return int(self._opensearch.count(index=self.OPENSEARCH_INDEX).get("count", 0))
        return self._collection.count() if self._collection is not None else 0

    async def doc_count_async(self) -> int:
        """异步获取文档片段数量。"""
        return await asyncio.to_thread(lambda: self.doc_count)

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """
        作为 MCP 工具的 handler 注册。

        MCPToolManager.register(Tool(
            name="knowledge_search",
            handler=kb.search_handler,
            ...
        ))
        """
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        return await self.search_async(query, top_k=top_k)

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """将长文本按 chunk_size 切片，保留语义完整性（按句号/换行切分）。"""
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        chunks = []
        current = ""
        # 按句子切分
        sentences = text.replace("\n", "。").split("。")
        sentences = [sent[i:i + chunk_size] for sent in sentences
                     for i in range(0, len(sent), chunk_size)]
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 > chunk_size:
                if current:
                    chunks.append(current)
                current = sent
            else:
                current = f"{current}。{sent}" if current else sent

        if current:
            chunks.append(current)

        return chunks

    def _load_default_docs(self) -> None:
        """导入默认知识库文档（客服场景常见问题）。"""
        default_docs = [
            {
                "title": "退款政策",
                "content": (
                    "退款政策说明。"
                    "用户在购买后 7 天内可以申请无理由退款。"
                    "退款申请提交后，系统会在 1-3 个工作日内审核。"
                    "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"
                    "如果商品已发货，需要先完成退货流程才能退款。"
                    "退货运费由用户承担，除非是商品质量问题。"
                    "超过 7 天但未超过 30 天的订单，需要提供商品质量问题的证据才能退款。"
                ),
            },
            {
                "title": "订单查询",
                "content": (
                    "订单查询指南。"
                    "用户可以通过订单号查询订单状态。"
                    "订单状态包括：待支付、已支付、已发货、运输中、已签收、已完成。"
                    "如果订单显示已发货但超过 7 天未收到，可以联系客服申请查件。"
                    "物流信息通常在发货后 24 小时内更新。"
                    "如果订单显示异常，请提供订单号联系客服处理。"
                ),
            },
            {
                "title": "账户安全",
                "content": (
                    "账户安全说明。"
                    "建议用户定期修改密码，密码长度至少 8 位，包含字母和数字。"
                    "如果忘记密码，可以通过绑定的手机号或邮箱重置。"
                    "发现账户异常登录时，系统会自动锁定账户并发送通知。"
                    "用户可以在安全设置中开启两步验证，提高账户安全性。"
                    "不要将密码分享给他人，客服人员不会索要用户密码。"
                ),
            },
            {
                "title": "技术故障排查",
                "content": (
                    "常见技术问题排查。"
                    "应用崩溃：请尝试清除缓存后重启应用，如果问题持续请更新到最新版本。"
                    "登录失败 401 错误：表示认证失败，请检查用户名密码是否正确，或尝试重置密码。"
                    "页面加载慢：检查网络连接，尝试切换 WiFi 或移动数据。"
                    "支付失败：确认银行卡余额充足，检查是否开启了网上支付功能。"
                    "500 服务器错误：这是服务端问题，请稍后重试，如果持续出现请联系技术支持。"
                ),
            },
            {
                "title": "会员与积分",
                "content": (
                    "会员积分规则。"
                    "每消费 1 元累积 1 积分。"
                    "积分可以在下次购物时抵扣，100 积分 = 1 元。"
                    "会员等级分为：普通会员、银卡会员（累计消费 1000 元）、金卡会员（累计消费 5000 元）。"
                    "银卡会员享受 95 折优惠，金卡会员享受 9 折优惠。"
                    "积分有效期为 1 年，过期自动清零。"
                    "生日当月消费可获得双倍积分。"
                ),
            },
            {
                "title": "配送说明",
                "content": (
                    "配送服务说明。"
                    "标准配送：3-5 个工作日送达，免运费（订单满 99 元）。"
                    "加急配送：1-2 个工作日送达，运费 15 元。"
                    "同城配送：当日达或次日达，运费 10 元。"
                    "偏远地区可能需要额外 2-3 天。"
                    "配送时间为每天 9:00-18:00，节假日可能延迟。"
                    "如果需要修改收货地址，请在发货前联系客服。"
                ),
            },
        ]
        self.add_documents(default_docs)
        logger.info(f"已导入默认知识库: {len(default_docs)} 篇文档")
