
from pathlib import Path
import json
import hashlib

from docling.document_converter import DocumentConverter

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 原始文件目录
INPUT_DIR = ROOT / "data" / "documents"

# 解析结果目录
OUTPUT_DIR = ROOT / "data" / "parsed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 支持的文件类型
SUPPORTED_EXTENSIONS = {".docx", ".pdf", ".md"}

# 创建文档转换器
converter = DocumentConverter()


def parse_document(file_path: Path):
    """解析单个文档"""

    print(f"正在解析：{file_path.name}")

    # 使用 Docling 解析文件
    result = converter.convert(str(file_path))

    # 导出 Markdown
    markdown_text = result.document.export_to_markdown()

    # 导出结构化 JSON
    document_data = result.document.export_to_dict()

    # 为文件生成唯一的目录标识
    relative_path = file_path.relative_to(INPUT_DIR)
    document_id = hashlib.sha256(
        relative_path.as_posix().encode("utf-8")
    ).hexdigest()[:16]

    output_path = OUTPUT_DIR / document_id
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存 Markdown
    (output_path / "content.md").write_text(
        markdown_text,
        encoding="utf-8"
    )

    # 保存结构化 JSON
    (output_path / "structure.json").write_text(
        json.dumps(
            document_data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # 保存文件来源信息
    metadata = {
        "document_id": document_id,
        "filename": file_path.name,
        "source_path": relative_path.as_posix(),
        "file_type": file_path.suffix.lower()
    }

    (output_path / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"解析完成：{file_path.name}")


def main():

    files = sorted(
        p for p in INPUT_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith("~$")
    )

    print(f"发现 {len(files)} 份文档")

    for file_path in files:
        try:
            parse_document(file_path)
        except Exception as e:
            print(f"解析失败：{file_path.name}，错误：{e}")


if __name__ == "__main__":
    main()
