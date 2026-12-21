"""Loads the knowledge base the support agent answers from."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    body: str


class KnowledgeBase:
    def __init__(self, documents: list[Document]):
        # Sorted so the rendered text is byte-identical on every run: the prompt cache is a prefix match.
        self.documents = sorted(documents, key=lambda d: d.id)
        self.ids = frozenset(d.id for d in self.documents)
        if len(self.ids) != len(self.documents):
            raise ValueError("duplicate document ids in the knowledge base")

    @classmethod
    def load(cls, directory: str | Path) -> "KnowledgeBase":
        docs = []
        for path in sorted(Path(directory).glob("*.md")):
            lines = path.read_text(encoding="utf-8").splitlines()
            header = {}
            while lines and ":" in lines[0] and not lines[0].startswith("#"):
                key, value = lines.pop(0).split(":", 1)
                header[key.strip()] = value.strip()
            if "id" not in header or "title" not in header:
                raise ValueError(f"{path} needs 'id:' and 'title:' lines at the top")
            docs.append(Document(header["id"], header["title"], "\n".join(lines).strip()))
        if not docs:
            raise ValueError(f"no .md documents in {directory}")
        return cls(docs)

    def render(self) -> str:
        parts = [f'<document id="{d.id}" title="{d.title}">\n{d.body}\n</document>' for d in self.documents]
        return "<knowledge_base>\n" + "\n\n".join(parts) + "\n</knowledge_base>"
