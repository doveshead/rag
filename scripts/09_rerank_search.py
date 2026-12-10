
from FlagEmbedding import FlagReranker

from importlib import import_module

# 导入混合检索器
hybrid_module = import_module("08_hybrid_retriever")
HybridRetriever = hybrid_module.HybridRetriever


class RAGRetriever:

    def __init__(self):

        # 初始化混合检索器
        self.hybrid = HybridRetriever()

        # 初始化 Reranker
        print("正在加载 Reranker 模型...")

        self.reranker = FlagReranker(
            "BAAI/bge-reranker-v2-m3",
            use_fp16=False
        )

        print("RAG 检索系统初始化完成")

    def search(self, question, top_k=5):

        # 第一步：混合检索，召回20个候选
        candidates = self.hybrid.search(
            question,
            top_k=20
        )

        if not candidates:
            return []

        # 第二步：构造问题-文档对
        pairs = [
            [question, item["text"]]
            for item in candidates
        ]

        # 第三步：计算 Reranker 分数
        scores = self.reranker.compute_score(
            pairs,
            normalize=True
        )

        # 兼容仅有一个候选结果的情况
        if isinstance(scores, (int, float)):
            scores = [scores]
        elif not hasattr(scores, "__iter__"):
            scores = [float(scores)]

        # 第四步：将分数附加到候选文档
        for item, score in zip(candidates, scores):
            item["rerank_score"] = float(score)
            item["score"] = float(score)

        # 第五步：按重排序得分降序排列
        candidates.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return candidates[:top_k]


if __name__ == "__main__":

    retriever = RAGRetriever()

    while True:

        question = input(
            "\n请输入问题（exit退出）："
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = retriever.search(question)

        for i, doc in enumerate(results, 1):

            print(f"\n===== 结果 {i} =====")

            print("来源：", doc.get("filename"))

            print(
                "重排序分数：",
                round(doc["rerank_score"], 4)
            )

            print(
                "原RRF分数：",
                round(doc["rrf_score"], 5)
            )

            print("内容：")
            print(doc["text"][:500])
