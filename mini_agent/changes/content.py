from collections.abc import Sequence

from mini_agent.changes.snapshot import MAX_SNAPSHOT_BYTES, FileSnapshot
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
    return build_multi_edit_content(snapshot, [(old_string, new_string)])


def build_multi_edit_content(
    snapshot: FileSnapshot,
    edits: Sequence[tuple[str, str]],
) -> bytes:
    """在同一份内存草稿上顺序替换。出错时不产生可提交的结果。"""

    if not snapshot.existed:
        raise ToolExecutionError(
            "目标文件不存在，请使用 write_file 创建文件。"
        )

    if not edits:
        raise ToolInputError("至少需要一项编辑。")
    try:
        text = snapshot.content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolExecutionError("目标文件不是有效的 UTF-8 文本，无法编辑。") from exc

    # 按原始快照判断一次，避免中间步骤删掉所有换行后丢失 CRLF 约定。
    use_crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
    for index, (old, new) in enumerate(edits, start=1):
        try:
            text = _replace_unique(text, old, new, use_crlf=use_crlf)
            content = text.encode("utf-8")
            if len(content) > MAX_SNAPSHOT_BYTES:
                raise ToolExecutionError("修改后的文件不能超过 1 MiB。")
        except UnicodeEncodeError as exc:
            raise ToolInputError(f"第 {index} 项替换内容无法编码为 UTF-8。") from exc
        except (ToolInputError, ToolExecutionError) as exc:
            if len(edits) == 1:
                raise
            raise type(exc)(f"第 {index} 项编辑失败，整批未应用：{exc}") from exc
    return content


def _replace_unique(original: str, old_string: str, new_string: str, *, use_crlf: bool) -> str:
    if not old_string:
        raise ToolInputError(
            "old_string 不能为空。"
        )

    if old_string == new_string:
        raise ToolInputError(
            "old_string 和 new_string 不能相同。"
        )

    if use_crlf:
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
    return original[:first] + new_string + original[end:]
