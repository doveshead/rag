
from pathlib import Path
import json
import uuid

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

# ------------------------------
# 基础配置
# ------------------------------

ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = ROOT / "data" / "chunks" / "chunks.jsonl"

QDRANT_URL = "http://localhost:6333"

COLLECTION_NAME = "localrag_documents"

MODEL_NAME = "BAAI/bge-m3"

VECTOR_SIZE = 1024

BATCH_SIZE = 8


def load_chunks():
    """读取本地文本块"""

    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunk = json.loads(line)

                # 跳过空内容
                if chunk.get("text", "").strip():
                    chunks.append(chunk)

    return chunks


def create_collection(client):
    """如果 Collection 不存在，则创建"""

    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print("Collection 创建成功")
    else:
        info = client.get_collection(COLLECTION_NAME)
        config = info.config.params.vectors

        if (
            config.size != VECTOR_SIZE
            or config.distance != models.Distance.COSINE
        ):
            raise RuntimeError(
                "已有 Collection 的向量配置不匹配，"
                "请检查模型和索引配置。"
            )

        print("Collection 已存在，继续写入")


def main():

    # 1. 读取文本块
    chunks = load_chunks()

    print(f"读取到 {len(chunks)} 个 Chunk")

    if not chunks:
        print("没有可处理的文本块")
        return

    # 2. 加载本地 Embedding 模型
    print("正在加载 BGE-M3 模型...")

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=False
    )

    # 3. 连接 Qdrant
    client = QdrantClient(url=QDRANT_URL)

    # 4. 创建 Collection
    create_collection(client)

    # 5. 分批处理
    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]

        # 生成向量
        output = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )

        vectors = output["dense_vecs"]

        points = []

        for chunk, vector in zip(batch, vectors):

            # 将原有 Chunk ID 转成 Qdrant 支持的 UUID
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    chunk["chunk_id"]
                )
            )

            point = models.PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "source_path": chunk["source_path"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"]
                }
            )

            points.append(point)

        # 写入数据库
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        completed = min(start + BATCH_SIZE, len(chunks))

        print(f"已处理 {completed}/{len(chunks)} 个 Chunk")

    # 6. 查询最终记录数量
    result = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    print("---------------------------")
    print("向量索引构建完成")
    print(f"当前 Collection 记录数：{result.count}")


if __name__ == "__main__":
    main()
