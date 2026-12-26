# mini-code-agent

一个面向本地代码仓库的 Python 命令行编程助手。终端支持多轮流式对话，启动时指定工作区即可让模型调用 `read_file` 读取文件。

## 当前能力

- 每轮最多进行 10 次模型决策。模型请求工具时，程序执行读取并把结果交给模型继续回答。最后一步仍要求调用工具时，程序在执行前停止。
- 工具在启动时集中注册。Pydantic 根据工具类生成参数 Schema，并在执行前校验模型提交的参数。当前注册了 `read_file`。
- 一次模型决策可以请求读取多个文件。程序检查整批调用的 ID 和名称，再按顺序执行。某个文件读取失败时，其余调用仍可继续，模型在下一步收到每次调用的结果。
- 收到完整、非空的最终回答后，程序将本轮问题、工具调用、工具结果和回答一起写入会话历史。按 `Ctrl+C` 中断时保留此前成功的轮次。
- 每次模型调用有独立的总超时，包含请求、重试和退避等待。只有发生可恢复错误、尚未输出正文且仍有重试与时间预算时才自动重试。
- 等待模型时显示动画，读取文件时显示路径和结果。每轮结束汇总步数、工具调用次数、Token 和整轮耗时。启动时加 `--verbose` 查看每步详情，输入 `/usage` 在本地查询会话累计用量。缺失的用量标记为未知。

## 本地运行

使用 Python 3.14 和 [uv](https://docs.astral.sh/uv/)。在项目根目录用 PowerShell 执行：

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中填写 `MINI_AGENT_API_KEY`，确认 [config.yaml](config.yaml) 中的 `llm.model` 和 `llm.base_url` 对应你的 OpenAI 兼容服务。不要将密钥写入 `config.yaml`。

直接启动进入普通对话模式。需要读取文件时，用 `--workspace` 指定目标目录。工具会将读到的文件内容发送给模型服务，当前工作区内的 `.env` 等文件也可能被读取，请使用只含可分享文件的练习目录。

```powershell
# 普通对话
uv run --locked python main.py

# 将路径替换为已有的练习目录
uv run --locked python main.py --workspace D:\practice
```

看到 `你：` 后输入问题。若练习目录中有 `note.txt`，可输入“请读取 note.txt 并概括内容”。输入 `/exit` 退出。一个问题可能触发多次模型请求并产生费用。

运行离线测试：

```powershell
uv run --locked --offline python -m pytest -v
```

## 下一步

S12 已通过多工具调用、错误回传和步数限制的离线验收。S13 将完善工作区边界与权限决策。首个 Agent 里程碑是定位失败测试、经用户确认后修改代码、重新测试并展示差异。详见[架构与验收计划](docs/architecture/overview.md)。
