# mini-code-agent

一个面向本地代码仓库的 Python 命令行编程助手，目前已完成第一阶段：在终端与模型进行多轮流式对话，并完成 S07 只读文件工具的基础实现。

## 当前能力

- 按 `Ctrl+C` 可以停止本轮生成。只有完整、非空的回答才会和用户问题一起写入对话历史。
- 支持请求超时和整轮超时。遇到可恢复的错误时，只有尚未输出正文且仍有重试次数和时间预算，才会自动重试。
- 显示本轮的耗时和 Token 用量，以及会话累计的请求次数、重试次数、耗时和已知 Token 总量。缺失的用量标记为未知。
- 提供内部 `read_file()` 只读工具：限制工作区边界、读取大小和 UTF-8 编码，并将文件系统错误转换为统一的工具异常。

## 本地运行

使用 Python 3.14 和 [uv](https://docs.astral.sh/uv/)。在项目根目录用 PowerShell 执行：

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中填写 `MINI_AGENT_API_KEY`，确认 [config.yaml](config.yaml) 中的 `llm.model` 和 `llm.base_url` 对应你的 OpenAI 兼容服务。不要将密钥写入 `config.yaml`。

```powershell
uv run --locked python main.py
```

看到 `你：` 后输入问题即可对话。输入 `/exit` 退出。发送问题会调用模型服务，可能产生费用。

运行离线测试：

```powershell
uv run --locked --offline python -m pytest -v
```

## 下一步

S08 将用 JSON Schema 描述工具，让模型知道有哪些工具以及每个工具需要哪些参数。当前版本还没有把 `read_file()` 接入模型工具调用循环，也不能修改仓库文件或执行测试。首个 Agent 里程碑是定位失败测试、经用户确认后修改代码、重新测试并展示差异。详见[架构与验收计划](docs/architecture/overview.md)。
