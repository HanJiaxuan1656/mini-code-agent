from fnmatch import fnmatchcase
from pathlib import Path

from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
    PermissionResult,
)
from mini_agent.permissions.workspace import resolve_workspace_path
from mini_agent.tools.exceptions import ToolPermissionError


# 明确禁止访问的敏感文件名规则。
# 使用元组保存固定规则，避免在程序运行过程中意外修改。
DENY_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "secrets.json",
)


# 明确禁止访问的目录。
# 路径中的任何一级目录命中规则，都禁止访问其内部文件。
DENY_DIRECTORIES = (
    ".git",
    ".ssh",
    ".aws",
    ".gnupg",
)


# 当前学习阶段允许直接读取的常见项目文件。
# 这里只是初始策略，不代表这些文件一定不包含敏感信息。
ALLOW_PATTERNS = (
    "*.py",
    "*.md",
    "requirements.txt",
    "pyproject.toml",
)


def _matches_patterns(
    filename: str,
    patterns: tuple[str, ...],
) -> bool:
    """判断文件名是否命中任意一条匹配规则。"""

    # 将文件名统一转换为小写，
    # 避免通过 .ENV、SecretS.JSON 等大小写变化绕过规则。
    filename = filename.lower()

    # 依次检查所有规则，只要有一条匹配就返回 True。
    return any(
        fnmatchcase(filename, pattern)
        for pattern in patterns
    )


def evaluate_permission(
    request: PermissionRequest,
    *,
    workspace: Path,
) -> PermissionResult:
    """根据工具请求和工作区做出权限决策。"""

    # Todo 只操作当前任务的内存状态，不接受文件路径。
    if request.action == Action.TODO:
        if request.path is not None:
            return PermissionResult(
                decision=Decision.DENY,
                reason="任务管理操作不能指定文件路径。",
            )

        return PermissionResult(
            decision=Decision.ALLOW,
            reason="允许管理当前任务清单。",
        )

    if request.action == Action.EXECUTE:
        if request.path != ".":
            return PermissionResult(Decision.DENY, "测试只能在工作区根目录执行。")
    elif request.action not in (Action.LIST, Action.READ, Action.WRITE):
        return PermissionResult(
            decision=Decision.DENY,
            reason="当前不允许执行此类操作。",
        )

    # 目录浏览和文件读取都需要明确的操作路径。
    # 如果工具没有提供路径，无法判断操作范围，默认拒绝。
    if request.path is None:
        return PermissionResult(
            decision=Decision.DENY,
            reason="文件系统操作缺少目标路径。",
        )

    try:
        # 先进行工作区边界检查，再检查敏感文件。
        # target 是解析符号链接后的实际目标路径。
        # 使用元组解包，同时接收工作区根目录和实际目标路径。
        root, target = resolve_workspace_path(
            request.path,
            workspace=workspace,
        )

    except ToolPermissionError as exc:
        # 将工作区越界等权限异常转换为统一的拒绝结果。
        return PermissionResult(
            decision=Decision.DENY,
            reason=str(exc),
        )

    if request.action == Action.EXECUTE:
        return PermissionResult(Decision.ASK, "每次本地测试都需要单独审批。", root)

    # 将实际目标转换为相对于工作区的路径。
    # 例如 D:/project/src/main.py 转换为 src/main.py。
    # 只检查工作区内部的目录名称。
    relative_target = target.relative_to(root)

    # 同时保留模型请求的路径与实际路径。
    # 即使敏感文件名本身是一个符号链接，
    # 也不能因为解析后的文件名普通就自动放行。
    original_path = Path(request.path)

    for candidate in (original_path, relative_target):

        # parts 将路径拆分成多个组成部分。
        # 例如 .git/config 会得到 (".git", "config")。
        if any(
            part.lower() in DENY_DIRECTORIES
            for part in candidate.parts
        ):
            return PermissionResult(
                decision=Decision.DENY,
                reason="禁止访问受保护的目录。",
            )

        # 命中明确禁止的文件名规则时直接拒绝。
        if _matches_patterns(candidate.name, DENY_PATTERNS):
            return PermissionResult(
                decision=Decision.DENY,
                reason="禁止访问敏感文件。",
            )

    # 执行到这里，说明目标已经通过以下检查：
    # 1. 位于工作区内部。
    # 2. 原始路径和实际路径均未命中受保护目录。
    # 3. 原始文件名和实际文件名均未命中敏感文件规则。
    #
    # LIST 只允许查看目录结构和文件名称，
    # 不需要继续匹配文件内容读取白名单。
    if request.action == Action.LIST:
        return PermissionResult(
            decision=Decision.ALLOW,
            reason="允许查看目标名称和目录结构。",
            target=target,
        )

    # 写入必须确认具体修改内容，不能通过读取白名单自动放行。
    if request.action == Action.WRITE:
        return PermissionResult(
            decision=Decision.ASK,
            reason="写入文件前需要确认修改差异。",
            target=target,
        )

    # 只有原始文件名和实际文件名都命中允许规则，
    # 才直接放行，避免通过别名获得更宽松的权限。
    if (
        _matches_patterns(original_path.name, ALLOW_PATTERNS)
        and _matches_patterns(relative_target.name, ALLOW_PATTERNS)
    ):
        return PermissionResult(
            decision=Decision.ALLOW,
            reason="允许读取常见项目文件。",
            target=target,
        )

    # 没有命中明确的拒绝或允许规则。
    # 此时需要询问用户，不能由模型自行决定是否继续。
    reason = (
        "需要读取已有文件，在本地生成快照和差异预览。写入需另行确认。"
        if request.for_write_preview
        else "该文件未命中自动允许规则。读取工具返回的正文将发送给模型服务。"
    )
    return PermissionResult(Decision.ASK, reason, target)
