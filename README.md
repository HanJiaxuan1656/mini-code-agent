# mini-code-agent

一个面向本地代码仓库的 Python 命令行编程助手。终端支持多轮流式对话，模型客户端已支持工具调用，当前 CLI 尚未启用工具。

## 当前能力

- 按 `Ctrl+C` 可以停止本轮生成。只有完整、非空的回答才会和用户问题一起写入对话历史。
- 支持请求超时和整轮超时。遇到可恢复的错误时，只有尚未输出正文且仍有重试次数和时间预算，才会自动重试。
- 显示本轮的耗时和 Token 用量，以及会话累计的请求次数、重试次数、耗时和已知 Token 总量。缺失的用量标记为未知。
- 调用方可向 `chat()` 和 `chat_stream()` 传入工具定义。客户端解析完整调用或按索引拼接流式片段。执行器校验参数、读取工作区内的文件并生成带调用 ID 的结果消息。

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

S10 将实现 Agent Loop 和终止条件，把工具执行与结果回传接入终端对话。首个 Agent 里程碑是定位失败测试、经用户确认后修改代码、重新测试并展示差异。详见[架构与验收计划](docs/architecture/overview.md)。
