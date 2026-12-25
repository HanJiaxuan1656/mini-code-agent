from pathlib import Path

import pytest

from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
    ToolPermissionError,
)
from mini_agent.tools.read_file import read_file


def test_read_file_success(tmp_path: Path) -> None:
    """验证能够正确读取工作区内的 UTF-8 文本文件。"""

    # Arrange：准备测试数据
    file_path = tmp_path / "hello.txt"
    expected = "你好，Mini Coding Agent！"
    file_path.write_text(expected, encoding="utf-8")

    # Act：执行被测试的功能
    result = read_file("hello.txt", workspace=tmp_path)

    # Assert：判断实际结果是否符合预期
    assert result == expected

def test_read_file_missing(tmp_path: Path) -> None:
    """验证读取不存在的文件时会转换为工具异常。"""

    # 验证读取不存在的文件missing.txt，会报ToolExecutionError，提示消息有"目标文件不存在"
    with pytest.raises(ToolExecutionError, match="目标文件不存在"):
        read_file("missing.txt", workspace=tmp_path)


def test_read_file_outside_workspace(tmp_path: Path) -> None:
    """验证不能通过 .. 读取工作区外的文件。"""

    outside_file = tmp_path.parent / "outside.txt"
    outside_file.write_text("禁止读取", encoding="utf-8")

    with pytest.raises(ToolPermissionError, match="工作区以外"):
        read_file("../outside.txt", workspace=tmp_path)


def test_read_file_rejects_invalid_path(tmp_path: Path) -> None:
    """验证空路径、空字节和绝对路径都会被拒绝。"""

    absolute_file = tmp_path / "absolute.txt"
    absolute_file.write_text("文本", encoding="utf-8")

    with pytest.raises(ToolInputError, match="路径不能为空"):
        read_file("  ", workspace=tmp_path)

    with pytest.raises(ToolInputError, match="不能包含空字节"):
        read_file("hello\x00.txt", workspace=tmp_path)

    with pytest.raises(ToolInputError, match="只允许使用相对路径"):
        read_file(str(absolute_file), workspace=tmp_path)


def test_read_file_rejects_directory(tmp_path: Path) -> None:
    """验证目录不能作为普通文件读取。"""

    (tmp_path / "a-directory").mkdir()

    with pytest.raises(ToolInputError, match="不是普通文件"):
        read_file("a-directory", workspace=tmp_path)


def test_read_file_rejects_oversized_file(tmp_path: Path) -> None:
    """验证超过大小限制的文件会被拒绝。"""

    from mini_agent.tools.read_file import MAX_FILE_BYTES

    (tmp_path / "large.bin").write_bytes(b"x" * (MAX_FILE_BYTES + 1))

    with pytest.raises(ToolExecutionError, match="文件过大"):
        read_file("large.bin", workspace=tmp_path)


def test_read_file_rejects_invalid_utf8(tmp_path: Path) -> None:
    """验证非 UTF-8 文件会转换为工具执行异常。"""

    (tmp_path / "invalid.txt").write_bytes(b"\xff\xfe\xfd")

    with pytest.raises(ToolExecutionError, match="有效的 UTF-8"):
        read_file("invalid.txt", workspace=tmp_path)


def test_read_file_rejects_invalid_workspace(tmp_path: Path) -> None:
    """验证工作区必须存在且必须是目录。"""

    workspace_file = tmp_path / "workspace.txt"
    workspace_file.write_text("不是目录", encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="工作区不存在"):
        read_file("hello.txt", workspace=tmp_path / "missing-workspace")

    with pytest.raises(ToolExecutionError, match="工作区不是目录"):
        read_file("hello.txt", workspace=workspace_file)

