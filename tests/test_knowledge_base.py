import sys
import types
import threading

try:
    import chromadb
except ModuleNotFoundError:
    sys.modules['chromadb'] = types.ModuleType('chromadb')

from tooling.knowledge_base import KnowledgeBase


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.calls = []

    def upsert(self, **kwargs):
        self.calls.append(kwargs)
        for i, doc, meta in zip(kwargs['ids'], kwargs['documents'], kwargs['metadatas']):
            self.rows[i] = (doc, meta)

    def get(self, where, include):
        rows = [(i, d, m) for i, (d, m) in self.rows.items() if all(m.get(k) == v for k, v in where.items())]
        return {'ids': [r[0] for r in rows], 'metadatas': [r[2] for r in rows]}

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)

    def count(self):
        return len(self.rows)

    def query(self, query_texts, n_results):
        rows = list(self.rows.items())[:n_results]
        return {'ids': [[i for i, _ in rows]], 'documents': [[r[0] for _, r in rows]],
                'metadatas': [[r[1] for _, r in rows]], 'distances': [[0.4 for _ in rows]]}


def make_kb():
    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._write_lock = threading.RLock()
    kb._collection = FakeCollection()
    kb._embedding_function = lambda texts: [[0.1] * 384 for _ in texts]
    kb._opensearch = FakeOpenSearch() if 'FakeOpenSearch' in globals() else None
    return kb


def test_repeated_document_import_is_idempotent():
    kb = make_kb()
    doc = {'title': '退款政策', 'content': '7 天内可以申请退款。'}
    assert kb.add_documents([doc, doc]) == 1
    assert kb.add_documents([doc]) == 1
    assert len(kb._opensearch.docs) == 1


def test_shorter_document_replaces_chunks_and_legacy_data():
    kb = make_kb()
    kb._collection.rows['legacy'] = ('旧内容', {'title': '政策'})
    kb.add_documents([{'title': '政策', 'content': ('旧规则' * 100 + '。') * 5}])
    assert len(kb._opensearch.docs) > 1
    assert 'legacy' not in kb._opensearch.docs
    kb.add_documents([{'title': '政策', 'content': '新的政策'}])
    assert len(kb._opensearch.docs) == 1
    assert next(iter(kb._opensearch.docs.values()))['content'] == '新的政策'


def test_explicit_ids_allow_documents_with_same_title():
    kb = make_kb()
    kb.add_documents([{'document_id': 'a', 'title': '政策', 'content': '甲'},
                      {'document_id': 'b', 'title': '政策', 'content': '乙'}])
    assert len(kb._opensearch.docs) == 2
    kb.add_documents([{'document_id': 'a', 'title': '改名', 'content': '新甲'}])
    assert len(kb._opensearch.docs) == 2
    assert {d['content'] for d in kb._opensearch.docs.values()} == {'新甲', '乙'}


def test_long_unpunctuated_text_respects_chunk_size():
    kb = make_kb()
    chunks = kb._chunk_text('长' * 1201, chunk_size=500)
    assert [len(c) for c in chunks] == [500, 500, 201]
    assert ''.join(chunks) == '长' * 1201


class FakeIndices:
    def __init__(self):
        self.created = []
    def exists(self, index):
        return bool(self.created)
    def create(self, **kwargs):
        self.created.append(kwargs)


class FakeOpenSearch:
    def __init__(self):
        self.indices = FakeIndices()
        self.docs = {}
        self.queries = []
    def ping(self):
        return True
    def delete_by_query(self, index, body, **kwargs):
        doc_id = body['query']['term']['document_id']
        self.docs = {k: v for k, v in self.docs.items() if v['document_id'] != doc_id}
    def bulk(self, body, **kwargs):
        for action, source in zip(body[::2], body[1::2]):
            self.docs[action['index']['_id']] = source
        return {'errors': False}
    def delete(self, index, id, **kwargs):
        self.docs.pop(id, None)
    def search(self, index, size, body):
        self.queries.append((index, size, body))
        query = body['query']['multi_match']['query'].lower()
        hits = []
        for chunk_id, source in self.docs.items():
            text = f"{source['title']} {source['content']}".lower()
            terms = [term for term in query.split() if term in text]
            if terms:
                hits.append({'_id': chunk_id, '_source': source, '_score': len(terms)})
        hits.sort(key=lambda hit: (-hit['_score'], hit['_id']))
        return {'hits': {'hits': hits[:size]}}


def test_opensearch_index_syncs_on_import_and_document_replacement():
    kb = make_kb()
    kb._opensearch = FakeOpenSearch()
    kb._ensure_opensearch_index()
    kb.add_documents([{'document_id': 'a', 'title': '错误码', 'content': 'HTTP 401 登录失败处理'}])
    assert len(kb._opensearch.docs) == 1
    kb.add_documents([{'document_id': 'a', 'title': '错误码', 'content': 'HTTP 500 服务异常'}])
    assert len(kb._opensearch.docs) == 1
    assert '500' in next(iter(kb._opensearch.docs.values()))['content']


def test_search_fuses_opensearch_bm25_and_vector_rankings():
    kb = make_kb()
    os_client = FakeOpenSearch()
    kb._opensearch = os_client
    kb._ensure_opensearch_index()
    kb.add_documents([
        {'document_id': 'exact', 'title': '错误码', 'content': 'HTTP 401 登录认证失败处理规范'},
        {'document_id': 'semantic', 'title': '登录帮助', 'content': '账号无法进入时检查凭证并重新登录'},
    ])
    def fake_search(index, size, body):
        if 'bool' in body['query']:
            chunk_id = next(iter(os_client.docs))
            return {'hits': {'hits': [{
                '_id': chunk_id, '_source': os_client.docs[chunk_id], '_score': 2.0
            }]}}
        chunks = list(os_client.docs.items())
        if len(chunks) < 2:
            return {'hits': {'hits': []}}
        chunk_id, source = chunks[-1]
        return {'hits': {'hits': [{'_id': chunk_id, '_source': source, '_score': 1.0}]}}
    os_client.search = fake_search
    results = kb.search('401 登录认证', top_k=2)
    assert len(results) == 2
    assert results[0]['document_id'] == next(
        doc['document_id'] for doc in kb._opensearch.docs.values() if '401' in doc['content'])
    assert results[0]['retrieval_method'] == 'opensearch_bm25+vector_rrf'
    assert {'title', 'content', 'score', 'chunk', 'document_id', 'version'} <= results[0].keys()


def test_bm25_fallback_when_knn_search_fails():
    kb = make_kb()
    kb._opensearch = FakeOpenSearch()
    kb._ensure_opensearch_index()
    kb.add_documents([{'title': '登录', 'content': 'HTTP 401 登录认证失败'}])
    original_search = kb._opensearch.search
    kb._opensearch.search = lambda **kwargs: (_ for _ in ()).throw(RuntimeError('offline'))
    kb._opensearch_search = lambda query, top_k: original_search(index=kb.OPENSEARCH_INDEX, size=top_k,
        body={'query': {'multi_match': {'query': query, 'fields': ['title^2', 'content']}}})['hits']['hits']
    results = kb.search('401', top_k=1)
    assert results[0]['retrieval_method'] == 'opensearch_bm25_fallback'


def test_development_without_opensearch_keeps_vector_search(monkeypatch):
    monkeypatch.setenv('ECHOMIND_ENV', 'development')
    fake_module = types.ModuleType('opensearchpy')
    fake_module.OpenSearch = lambda *a, **k: (_ for _ in ()).throw(ConnectionError())
    monkeypatch.setitem(sys.modules, 'opensearchpy', fake_module)
    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._write_lock = threading.RLock()
    kb._collection = FakeCollection()
    kb._embedding_function = lambda texts: [[0.1] * 384 for _ in texts]
    kb._opensearch = None
    kb.add_documents([{'title': '登录', 'content': 'HTTP 401 登录认证失败'}])
    assert kb._opensearch is None
    assert kb.search('401', top_k=1)[0]['retrieval_method'] == 'vector'
