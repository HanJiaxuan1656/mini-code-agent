from difflib import unified_diff
from pathlib import Path

from mini_agent.changes.snapshot import FileSnapshot
from mini_agent.tools.exceptions import ToolExecutionError


def generate_diff(
    snapshot: FileSnapshot,
    new_content: bytes,
    *,
    workspace: Path,
) -> str:
    """根据文件快照和新内容生成统一差异。"""

    try:
        old_text = snapshot.content.decode("utf-8")
        new_text = new_content.decode("utf-8")

    except UnicodeDecodeError as exc:
        raise ToolExecutionError(
            "暂时只支持修改 UTF-8 文本文件。"
        ) from exc

    relative_path = snapshot.path.relative_to(workspace).as_posix()

    # 新建文件没有旧版本，使用 /dev/null 表示。
    old_filename = (
        f"a/{relative_path}"
        if snapshot.existed
        else "/dev/null"
    )

    new_filename = f"b/{relative_path}"

    if not snapshot.existed and not new_content:
        return f"新建空文件：{relative_path}\n"

    diff_lines = unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=old_filename,
        tofile=new_filename,
        n=3,
    )

    result = []

    for line in diff_lines:
        result.append(line)

        # 文件末尾没有换行符时，避免两条差异挤在同一行。
        if not line.endswith("\n"):
            result.append("\n\\ No newline at end of file\n")

    return "".join(result)