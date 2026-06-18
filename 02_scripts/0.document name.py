from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(r"D:\mineral exploration")

OUTPUT_DIR = PROJECT_ROOT / "04_reports" / "directory_scan"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_DEPTH = None
SHOW_FILE_SIZE = True

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    ".vscode",
    ".idea",
    "venv",
    "env",
    ".conda",
}

IGNORE_SUFFIXES = {
    ".pyc",
    ".tmp",
    ".aux",
}

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

TXT_OUTPUT = OUTPUT_DIR / f"mineral_exploration_directory_tree_{timestamp}.txt"
MD_OUTPUT = OUTPUT_DIR / f"mineral_exploration_directory_tree_{timestamp}.md"


def format_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.1f} MB"
    return f"{size_bytes / 1024 ** 3:.2f} GB"


def should_ignore(path: Path):
    if path.is_dir() and path.name in IGNORE_DIRS:
        return True
    if path.is_file() and path.suffix.lower() in IGNORE_SUFFIXES:
        return True
    return False


def build_tree(path: Path, prefix="", depth=0):
    if MAX_DEPTH is not None and depth > MAX_DEPTH:
        return []

    lines = []

    try:
        items = sorted(
            [p for p in path.iterdir() if not should_ignore(p)],
            key=lambda x: (x.is_file(), x.name.lower())
        )
    except PermissionError:
        return [prefix + "└── [Permission Denied]"]

    for index, item in enumerate(items):
        connector = "└── " if index == len(items) - 1 else "├── "
        next_prefix = "    " if index == len(items) - 1 else "│   "

        if item.is_dir():
            lines.append(prefix + connector + item.name + "/")
            lines.extend(build_tree(item, prefix + next_prefix, depth + 1))
        else:
            if SHOW_FILE_SIZE:
                try:
                    size_text = format_size(item.stat().st_size)
                except OSError:
                    size_text = "Unknown size"
                lines.append(prefix + connector + f"{item.name}  [{size_text}]")
            else:
                lines.append(prefix + connector + item.name)

    return lines


def main():
    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(f"项目目录不存在: {PROJECT_ROOT}")

    lines = []
    lines.append("=" * 80)
    lines.append("MINERAL EXPLORATION DIRECTORY STRUCTURE")
    lines.append("=" * 80)
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(PROJECT_ROOT.name + "/")
    lines.extend(build_tree(PROJECT_ROOT))

    txt_content = "\n".join(lines)

    md_content = "# Mineral Exploration Directory Structure\n\n"
    md_content += f"**Project root:** `{PROJECT_ROOT}`\n\n"
    md_content += f"**Generated at:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n\n"
    md_content += "```text\n"
    md_content += txt_content
    md_content += "\n```\n"

    TXT_OUTPUT.write_text(txt_content, encoding="utf-8")
    MD_OUTPUT.write_text(md_content, encoding="utf-8")

    print("=" * 80)
    print("目录结构扫描完成")
    print("=" * 80)
    print(f"项目目录: {PROJECT_ROOT}")
    print(f"TXT文件: {TXT_OUTPUT}")
    print(f"MD文件 : {MD_OUTPUT}")


if __name__ == "__main__":
    main()