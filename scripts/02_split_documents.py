
from pathlib import Path
import json
import hashlib

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

ROOT = Path(__file__).resolve().parent.parent

PARSED_DIR = ROOT / "data" / "parsed"
CHUNKS_DIR = ROOT / "data" / "chunks"

CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

# 初始化文本切分器
splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=64
)


def split_document(folder: Path):

    markdown_file = folder / "content.md"
    metadata_file = folder / "metadata.json"

    if not markdown_file.exists() or not metadata_file.exists():
        return []

    # 读取 Markdown
    text = markdown_file.read_text(encoding="utf-8")

    # 读取文档元数据
    metadata = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )

    # 创建 LlamaIndex 文档对象
    document = Document(
        text=text,
        metadata=metadata
    )

    # 切分成多个节点
    nodes = splitter.get_nodes_from_documents([document])

    chunks = []

    for index, node in enumerate(nodes):

        chunk_text = node.get_content(metadata_mode="none")

        chunk_id = hashlib.sha256(
            f"{metadata['document_id']}:{index}".encode("utf-8")
        ).hexdigest()[:24]

        chunk = {
            "chunk_id": chunk_id,
            "document_id": metadata["document_id"],
            "filename": metadata["filename"],
            "source_path": metadata["source_path"],
            "chunk_index": index,
            "text": chunk_text
        }

        chunks.append(chunk)

    return chunks


def main():

    all_chunks = []

    for folder in sorted(PARSED_DIR.iterdir()):

        if not folder.is_dir():
            continue

        chunks = split_document(folder)

        print(f"{folder.name}: 生成 {len(chunks)} 个 Chunk")

        all_chunks.extend(chunks)

    output_file = CHUNKS_DIR / "chunks.jsonl"

    with output_file.open("w", encoding="utf-8") as f:

        for chunk in all_chunks:
            f.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print(f"\n全部完成，共生成 {len(all_chunks)} 个 Chunk")
    print(f"输出文件：{output_file}")


if __name__ == "__main__":
    main()
