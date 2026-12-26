from openai.types.chat import ChatCompletionToolUnionParam
from pydantic import ValidationError

from mini_agent.tools.arguments import parse_tool_arguments
from mini_agent.tools.base import Tool
from mini_agent.tools.exceptions import ToolInputError


class ToolRegistry:
    """统一管理当前 Agent 可以使用的工具。"""

    # *tool_types 把传入的多个工具类收集成元组。type[Tool] 标注其中每个类。
    def __init__(self, *tool_types: type[Tool]) -> None:

        # 注册时只知道有哪些工具，例如 {"read_file": ReadFileTool}。
        # 具体要读哪个文件，等 prepare() 收到本次调用的参数后才知道。
        self._tools: dict[str, type[Tool]] = {}

        for tool_type in tool_types:
            self._register(tool_type)

    def _register(self, tool_type: type[Tool]) -> None:
        """注册一个工具类。"""

        name = tool_type.tool_name

        # 重名说明工具配置有冲突。启动时直接报错，避免后注册的类覆盖前一个类。
        if name in self._tools:
            raise ValueError(f"工具名称重复：{name}")

        self._tools[name] = tool_type

    def get(self, name: str) -> type[Tool]:
        """根据名称查找工具类。"""

        tool_type = self._tools.get(name)

        # 模型可能请求未注册的工具。执行器会把这个错误作为工具结果回传给模型。
        if tool_type is None:
            raise ToolInputError(f"未知工具：{name}")

        return tool_type

    def prepare(
        self,
        name: str,
        arguments: str,
    ) -> Tool:
        """查找工具、解析参数并创建经过校验的工具实例。"""

        # get("read_file") 返回 ReadFileTool 类，同名调用复用这个类。
        tool_type = self.get(name)

        # arguments 是模型返回的 JSON 字符串。解析器先检查语法和顶层对象类型，
        # 再把得到的字典交给具体工具校验字段。
        data = parse_tool_arguments(arguments)

        try:
            # model_validate() 校验字典并创建本次调用专用的实例。
            # 连续读取 README.md 和 main.py 时，两个实例各自保存自己的 path。
            return tool_type.model_validate(data)

        except ValidationError as exc:

            # 一次校验可能发现多个错误。[0] 只取第一个，给模型一条具体的修正提示。
            # 省略原始输入、文档链接和错误上下文，避免把整段参数复制进会话。
            error = exc.errors(
                include_input=False,
                include_url=False,
                include_context=False,
            )[0]

            error_type = error["type"]

            # loc 是出错位置的元组。例如 ("files", 0, "path") 会显示为 files.0.path。
            field = ".".join(
                str(item) for item in error["loc"]
            )

            if error_type == "missing":
                message = f"缺少必填参数：{field}"

            elif error_type == "extra_forbidden":
                message = "包含未声明的额外参数。"

            elif error_type == "string_type":
                message = f"参数 {field} 必须是字符串。"

            elif error_type == "string_too_short":
                message = f"参数 {field} 长度不足。"

            else:
                message = f"参数 {field} 校验失败。"

            # 执行器统一捕获 ToolError。from exc 保留原异常链，方便本地排查。
            raise ToolInputError(
                f"{name} 工具参数错误：{message}"
            ) from exc

    def definitions(self) -> list[ChatCompletionToolUnionParam]:
        """生成可以直接发送给模型的工具定义列表。"""

        definitions: list[ChatCompletionToolUnionParam] = []

        for tool_type in self._tools.values():

            # 这里用同一个工具类生成发给模型的参数说明。
            # 例如 path 的 min_length=1 会生成 minLength，同时约束 prepare() 的校验。
            parameters = tool_type.model_json_schema()

            definitions.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_type.tool_name,
                        "description": tool_type.description,
                        "parameters": parameters,
                    },
                }
            )

        return definitions
