
from FlagEmbedding import BGEM3FlagModel
import numpy as np

print("正在加载 BGE-M3 模型...")

# use_fp16=False，适合先在 CPU 环境测试
model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

texts = [
    "学院开展网络安全等级保护测评工作",
    "信息系统安全合规建设持续推进",
    "云南今天的天气很好"
]

# 生成稠密向量
output = model.encode(
    texts,
    batch_size=2,
    return_dense=True,
    return_sparse=False,
    return_colbert_vecs=False
)

vectors = output["dense_vecs"]

print("向量数组形状：", vectors.shape)

# 计算余弦相似度
def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

print(
    "文本1与文本2相似度：",
    cosine_similarity(vectors[0], vectors[1])
)

print(
    "文本1与文本3相似度：",
    cosine_similarity(vectors[0], vectors[2])
)
