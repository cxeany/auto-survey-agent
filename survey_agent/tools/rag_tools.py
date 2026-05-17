import logging
import os
import time
import uuid
from typing import Dict, List

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


class RAGManager:
    def __init__(self, collection_name: str = "survey_knowledge"):
        """初始化 Qdrant 客户端和向量化模型"""
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        timeout_s = float(os.getenv("QDRANT_TIMEOUT", "180"))
        self.client = QdrantClient(qdrant_url, timeout=timeout_s)
        self.collection_name = collection_name
        self._indexing_disabled = _env_bool("RAG_DISABLE_INDEXING", False)
        self._upsert_retries = max(1, int(os.getenv("RAG_UPSERT_RETRIES", "4")))
        self._upsert_batch_size = max(1, int(os.getenv("RAG_UPSERT_BATCH_SIZE", "40")))

        logger.info("正在加载 Embedding 模型...")
        self.embedding_model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")

        try:
            self.client.get_collections()
        except Exception as exc:
            raise RuntimeError(
                f"Qdrant 连接失败: {qdrant_url}。"
                "请确认服务已启动，或通过环境变量 QDRANT_URL 指定正确地址。"
            ) from exc

        self._init_collection()

    def _init_collection(self):
        """如果集合不存在，则创建它"""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=512, distance=Distance.COSINE),
            )
            logger.info("创建向量集合: %s", self.collection_name)

    def chunk_text(self, text: str, chunk_size: int | None = None) -> List[str]:
        """定长切块 + 可选重叠（跨块边界的事实更易被向量检索命中）。"""
        if chunk_size is None:
            try:
                from survey_agent.quality import env_int

                chunk_size = max(200, env_int("RAG_CHUNK_SIZE", 500, 620))
            except ImportError:
                chunk_size = max(200, int(os.getenv("RAG_CHUNK_SIZE", "500")))
        try:
            from survey_agent.quality import env_int

            overlap = max(0, env_int("RAG_CHUNK_OVERLAP", 80, 130))
        except ImportError:
            overlap = max(0, int(os.getenv("RAG_CHUNK_OVERLAP", "80")))
        overlap = min(overlap, max(0, chunk_size // 2))
        if not text:
            return []
        stride = max(1, chunk_size - overlap)
        chunks: List[str] = []
        i = 0
        while i < len(text):
            chunks.append(text[i : i + chunk_size])
            i += stride
        return chunks

    def add_document(
        self,
        text: str,
        source_url: str,
        *,
        task_id: str | None = None,
        title: str = "",
    ):
        """将长文本切块、向量化，并存入 Qdrant。task_id 用于同一次调研任务内检索隔离。"""
        if self._indexing_disabled:
            return

        chunks = self.chunk_text(text)
        if not chunks:
            return

        embeddings = list(self.embedding_model.embed(chunks))

        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            point_id = str(uuid.uuid4())
            payload: Dict[str, object] = {
                "text": chunk,
                "source": source_url,
                "chunk_index": i,
            }
            if task_id:
                payload["task_id"] = task_id
            if title:
                payload["title"] = str(title)[:500]

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
            )

        def _is_upsert_retryable(exc: BaseException) -> bool:
            if isinstance(exc, (ResponseHandlingException, TimeoutError, OSError)):
                return True
            if isinstance(exc, UnexpectedResponse):
                code = exc.status_code
                return code in (408, 425, 429, 500, 502, 503, 504)
            if httpx is not None and isinstance(
                exc,
                (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError),
            ):
                return True
            return False

        batch_size = self._upsert_batch_size
        total_written = 0
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            last_err: Exception | None = None
            for attempt in range(1, self._upsert_retries + 1):
                try:
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=batch,
                    )
                    total_written += len(batch)
                    break
                except Exception as exc:
                    if not _is_upsert_retryable(exc):
                        raise
                    last_err = exc  # type: ignore[assignment]
                    logger.warning(
                        "Qdrant upsert 失败 attempt %s/%s batch[%s:%s] (%s): %s",
                        attempt,
                        self._upsert_retries,
                        start,
                        start + len(batch),
                        source_url,
                        exc,
                    )
                    if attempt < self._upsert_retries:
                        time.sleep(1.5 * attempt)
            else:
                logger.warning(
                    "本分批 upsert 已放弃，继续后续批次（若有）。 source=%s batch_start=%s last_error=%s",
                    source_url,
                    start,
                    last_err,
                )

        if total_written == len(points):
            logger.info("成功将来自 %s 的 %s 个文本块存入数据库。", source_url, len(chunks))
        elif total_written > 0:
            logger.warning(
                "部分成功：来自 %s 的 %s/%s 个向量点已写入 Qdrant，其余因超时/网络已跳过。",
                source_url,
                total_written,
                len(points),
            )
        else:
            logger.warning(
                "已跳过该来源的向量索引（DeepResearch 仍可使用发票级元数据/后续轮次）。 source=%s",
                source_url,
            )

    def search(self, query: str, top_k: int = 3, task_id: str | None = None) -> List[Dict]:
        """根据用户提问检索最相关文本块；传入 task_id 时仅在本次任务入库的向量中检索。"""
        query_vector = list(self.embedding_model.embed([query]))[0].tolist()
        query_filter = None
        if task_id:
            query_filter = Filter(
                must=[FieldCondition(key="task_id", match=MatchValue(value=task_id))]
            )

        if hasattr(self.client, "search"):
            kwargs: Dict[str, object] = {
                "collection_name": self.collection_name,
                "query_vector": query_vector,
                "limit": top_k,
            }
            if query_filter is not None:
                kwargs["query_filter"] = query_filter
            search_result = self.client.search(**kwargs)
        else:
            qp_kwargs: Dict[str, object] = {
                "collection_name": self.collection_name,
                "query": query_vector,
                "limit": top_k,
            }
            if query_filter is not None:
                qp_kwargs["query_filter"] = query_filter
            query_result = self.client.query_points(**qp_kwargs)
            search_result = query_result.points

        results: List[Dict] = []
        for hit in search_result:
            payload = hit.payload or {}
            results.append(
                {
                    "score": getattr(hit, "score", None) or 0.0,
                    "text": str(payload.get("text", "")),
                    "source": str(payload.get("source", "")),
                    "title": str(payload.get("title", "")),
                }
            )
        return results
