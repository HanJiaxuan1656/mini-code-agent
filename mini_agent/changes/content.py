from mini_agent.changes.snapshot import FileSnapshot
from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
)


def build_write_content(
    snapshot: FileSnapshot,
    *,
    content: str,
) -> bytes:
    """生成完整文件内容，支持创建文件和覆盖已有文件。"""

    try:
        # 已有文件必须是 UTF-8 文本，避免直接覆盖无法预览的内容。
        if snapshot.existed:
            snapshot.content.decode("utf-8")

        return content.encode("utf-8")

    except UnicodeDecodeError as exc:
        raise ToolExecutionError(
            "目标文件不是有效的 UTF-8 文本，无法覆盖。"
        ) from exc

    except UnicodeEncodeError as exc:
        raise ToolInputError(
            "写入内容无法编码为 UTF-8。"
        ) from exc


def build_edit_content(
    snapshot: FileSnapshot,
    *,
    old_string: str,
    new_string: str,
) -> bytes:
    """在已有文件中执行一次唯一匹配的文本替换。"""

    if not snapshot.existed:
        raise ToolExecutionError(
            "目标文件不存在，请使用 write_file 创建文件。"
        )

    if not old_string:
        raise ToolInputError(
            "old_string 不能为空。"
        )

    if old_string == new_string:
        raise ToolInputError(
            "old_string 和 new_string 不能相同。"
        )

    try:
        original = snapshot.content.decode("utf-8")

    except UnicodeDecodeError as exc:
        raise ToolExecutionError(
            "目标文件不是有效的 UTF-8 文本，无法编辑。"
        ) from exc

    # 对统一使用 CRLF 的文件，将模型提交的文本转换为相同的换行格式。
    # 混合换行文件保留严格匹配，避免意外改变原始格式。
    if "\r\n" in original and "\n" not in original.replace("\r\n", ""):
        old_string = old_string.replace("\r\n", "\n").replace("\n", "\r\n")
        new_string = new_string.replace("\r\n", "\n").replace("\n", "\r\n")

    if old_string == new_string:
        raise ToolInputError(
            "转换换行格式后，替换内容没有变化。"
        )

    first = original.find(old_string)

    if first == -1:
        raise ToolExecutionError(
            "未找到 old_string，请重新读取文件并确认原始内容。"
        )

    # 从第一个匹配位置的下一个字符继续搜索，包含重叠匹配。
    second = original.find(old_string, first + 1)

    if second != -1:
        raise ToolExecutionError(
            "old_string 存在多处匹配，请提供更多上下文。"
        )

    end = first + len(old_string)

    # 只替换已经确定的唯一匹配区间。
    updated = original[:first] + new_string + original[end:]

    try:
        return updated.encode("utf-8")

    except UnicodeEncodeError as exc:
        raise ToolInputError(
            "替换内容无法编码为 UTF-8。"
        ) from exc