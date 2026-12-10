
from pathlib import Path
import os

from dotenv import load_dotenv
from openai import OpenAI

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 加载 .env
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
MODEL = os.getenv("LLM_MODEL")

if not API_KEY or not BASE_URL or not MODEL:
    raise RuntimeError(
        "请检查 .env 文件中的 LLM 配置"
    )

# 初始化 API 客户端
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=60.0,
    max_retries=1
)

# 调用付费大模型
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "你是一个中文问答助手。"
        },
        {
            "role": "user",
            "content": "请用100字介绍RAG技术。"
        }
    ]
)

# 输出答案
answer = response.choices[0].message.content

print("\n模型回答：")
print(answer)

if response.usage:
    print("\nToken 用量：")
    print("输入：", response.usage.prompt_tokens)
    print("输出：", response.usage.completion_tokens)
    print("合计：", response.usage.total_tokens)
