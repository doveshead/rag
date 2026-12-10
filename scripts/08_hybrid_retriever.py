
from pathlib import Path
import json
import re

import jieba
from rank_bm25 import BM25Okapi
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient


ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = ROOT / "data" / "chunks" / "chunks.jsonl"

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "localrag_documents"

EMBEDDING_MODEL = "BAAI/bge-m3"


class HybridRetriever:

    def __init__(self):

        print("正在初始化混合检索器...")

        # 1. 加载文本块
        self.chunks = self.load_chunks()

        # 建立 chunk_id 到文本块的映射
        self.chunk_map = {
            item["chunk_id"]: item
            for item in self.chunks
        }

        # 2. 建立 BM25 索引
        print("正在构建 BM25 索引...")

        tokenized_corpus = [
            self.tokenize(
                item.get("filename", "") + " " +
                item["text"]
            )
            for item in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        # 3. 加载 BGE-M3
        print("正在加载 BGE-M3...")

        self.embedding_model = BGEM3FlagModel(
            EMBEDDING_MODEL,
            use_fp16=False
        )

        # 4. 连接 Qdrant
        self.qdrant = QdrantClient(
            url=QDRANT_URL
        )

        print("混合检索器初始化完成")

    def load_chunks(self):

        chunks = []

        with CHUNKS_FILE.open(
            "r", encoding="utf-8"
        ) as f:

            for line in f:

                if not line.strip():
                    continue

                item = json.loads(line)

                if item.get("text", "").strip():
                    chunks.append(item)

        if not chunks:
            raise RuntimeError("chunks.jsonl 没有有效数据")

        return chunks

    @staticmethod
    def tokenize(text):
        """中文分词，保留有意义的词项"""

        words = jieba.lcut(text.lower())

        return [
            word.strip()
            for word in words
            if word.strip()
            and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", word)
        ]

    def search_bm25(self, question, top_k=20):

        query_tokens = self.tokenize(question)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # 只保留存在正向关键词相关性的结果
        indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in indices:

            if float(scores[index]) <= 0:
                break

            item = self.chunks[index]

            results.append({
                **item,
                "bm25_score": float(scores[index])
            })

            if len(results) >= top_k:
                break

        return results

    def search_dense(self, question, top_k=20):

        output = self.embedding_model.encode(
            [question],
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )

        vector = output["dense_vecs"][0].tolist()

        response = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=top_k,
            with_payload=True
        )

        results = []

        for point in response.points:

            payload = point.payload or {}

            if not payload.get("text"):
                continue

            results.append({
                **payload,
                "dense_score": float(point.score)
            })

        return results

    def search(self, question, top_k=10):

        # 第一条检索路径：BM25
        bm25_results = self.search_bm25(
            question, top_k=20
        )

        # 第二条检索路径：Dense
        dense_results = self.search_dense(
            question, top_k=20
        )

        # RRF 融合
        scores = {}
        documents = {}

        def add_results(results, source):

            for rank, item in enumerate(
                results, start=1
            ):

                chunk_id = item["chunk_id"]

                scores[chunk_id] = (
                    scores.get(chunk_id, 0.0)
                    + 1.0 / (60 + rank)
                )

                if chunk_id not in documents:
                    documents[chunk_id] = dict(item)

                # 保留各路检索分数
                if source == "dense":
                    documents[chunk_id]["dense_score"] = (
                        item["dense_score"]
                    )
                else:
                    documents[chunk_id]["bm25_score"] = (
                        item["bm25_score"]
                    )

        add_results(bm25_results, "bm25")
        add_results(dense_results, "dense")

        ranked_ids = sorted(
            scores,
            key=lambda cid: scores[cid],
            reverse=True
        )

        results = []

        for chunk_id in ranked_ids[:top_k]:

            doc = documents[chunk_id]

            doc["rrf_score"] = scores[chunk_id]
            doc["score"] = scores[chunk_id]

            results.append(doc)

        return results


if __name__ == "__main__":

    retriever = HybridRetriever()

    while True:

        question = input(
            "\n请输入检索问题（exit退出）："
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = retriever.search(
            question, top_k=10
        )

        for i, doc in enumerate(results, 1):

            print(f"\n===== 结果 {i} =====")
            print("文件：", doc.get("filename"))
            print("RRF：", round(doc["rrf_score"], 5))
            print("内容：", doc["text"][:300])
