import json

from mini_agent.tools.definitions import TOOL_DEFINITIONS


def test_tool_definitions_are_json_serializable() -> None:
    """工具定义必须能直接序列化后发送给模型。"""

    serialized = json.dumps(TOOL_DEFINITIONS, ensure_ascii=False)

    assert '"name": "read_file"' in serialized


def test_read_file_definition_exposes_only_model_input() -> None:
    """只有 path 必填，运行时上下文不进入模型参数。"""

    # 按名称定位，新增其他工具时仍可独立检查 read_file。
    (function,) = [
        tool["function"] for tool in TOOL_DEFINITIONS
        if tool["type"] == "function" and tool["function"]["name"] == "read_file"
    ]

    parameters = function["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["type"] == "object"
    assert parameters["required"] == ["path"]
    assert parameters["additionalProperties"] is False
    properties = parameters["properties"]
    assert set(properties) == {"path", "offset", "limit"}
    assert properties["offset"]["default"] is None
    assert properties["limit"]["default"] is None
    assert properties["path"]["type"] == "string"
    assert properties["path"]["minLength"] == 1
    assert properties["path"]["description"] == "相对于工作区根目录的文件路径。"
