
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "localrag_documents"

print("正在加载 BGE-M3 模型...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

client = QdrantClient(url=QDRANT_URL)


def search_knowledge(question, top_k=5):

    # 1. 将用户问题转换为向量
    output = model.encode(
        [question],
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )

    question_vector = output["dense_vecs"][0].tolist()

    # 2. 执行 Qdrant 相似性检索
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_vector,
        limit=top_k,
        with_payload=True
    )

    # 3. 输出检索结果
    for index, point in enumerate(response.points, 1):

        payload = point.payload or {}

        print(f"\n===== 检索结果 {index} =====")
        print(f"相似度：{point.score:.4f}")
        print(f"来源文件：{payload.get('filename', '')}")
        print(f"Chunk编号：{payload.get('chunk_index', '')}")
        print("文本内容：")
        print(payload.get("text", ""))


if __name__ == "__main__":

    while True:

        question = input("\n请输入查询问题（exit退出）：").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        search_knowledge(question)
