from app.config import get_settings


class Chunker:
    """按目标长度与重叠切分文本；优先在窗口内最后一个换行处断开，减少句子被截断。"""

    def __init__(self) -> None:
        settings = get_settings()
        self._chunk_size = settings.chunk_size
        self._chunk_overlap = settings.chunk_overlap

    def split(self, text: str) -> list[str]:
        t = text.strip()
        if not t:
            return []
        chunks: list[str] = []
        i = 0
        n = len(t)
        while i < n:
            end = min(i + self._chunk_size, n)
            if end < n:
                window = t[i:end]
                nl = window.rfind("\n")
                if nl != -1 and nl > self._chunk_size // 4:
                    end = i + nl + 1
            chunk = t[i:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= n:
                break
            i = max(end - self._chunk_overlap, i + 1)
        return chunks
