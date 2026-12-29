MAX_OUTPUT_BYTES = 8 * 1024


class OutputBuffer:
    """限制保存的输出大小，超限时保留开头和结尾。"""

    def __init__(self) -> None:
        self._head = bytearray()
        self._tail = bytearray()
        self._total = 0

    @property
    def truncated(self) -> bool:
        """判断是否有部分输出被省略。"""

        return self._total > MAX_OUTPUT_BYTES

    def append(self, data: bytes) -> None:
        """接收子进程新产生的一段输出。"""

        self._total += len(data)

        half = MAX_OUTPUT_BYTES // 2

        # 优先填充开头，填满之后不再修改。
        remaining = half - len(self._head)

        if remaining > 0:
            self._head.extend(data[:remaining])
            data = data[remaining:]

        if not data:
            return

        # 末尾只保留最近的 half 字节。
        if len(data) >= half:
            self._tail = bytearray(data[-half:])
        else:
            self._tail.extend(data)

            if len(self._tail) > half:
                del self._tail[:-half]

    def text(self) -> str:
        """将保存的字节转换为文本，并标记被省略的部分。"""

        if not self.truncated:
            content = self._head + self._tail
            return content.decode("utf-8", errors="replace")

        head = self._head.decode("utf-8", errors="replace")
        tail = self._tail.decode("utf-8", errors="replace")

        omitted = self._total - len(self._head) - len(self._tail)

        return (
            f"{head}\n"
            f"... 已省略 {omitted} 字节输出 ...\n"
            f"{tail}"
        )