"""atlas-notes: an MCP server for saving and reading notes (answers, summaries, sources).

    atlas mcp serve notes

Storage: SQLAlchemy, SQLite at data/notes.db by default, or any database via NOTES_DB_URL
(e.g. postgresql+psycopg://atlas:atlas@localhost:5433/atlas).
Tools: save_note (writes: a side effect), list_notes, get_note, search_notes.
Resource: note://{id}.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from pydantic import Field

DEFAULT_DB = "sqlite:///" + (Path(__file__).resolve().parents[2] / "data" / "notes.db").as_posix()
MAX_BODY = 20_000


def _table(metadata: Any) -> Any:
    """notes(id, title, body, tags json, source_chunk_ids json, created_at, author)."""
    import sqlalchemy as sa

    return sa.Table(
        "notes",
        metadata,
        sa.Column("id", sa.String(36), primary_key=True),  # a uuid4 as text
        sa.Column("title", sa.String(300), nullable=False),
        sa.Column("body", sa.Text, nullable=False),
        sa.Column("tags", sa.JSON, nullable=False),
        sa.Column("source_chunk_ids", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("author", sa.String(100), nullable=False),
    )


class NotesStore:
    """The notes table and its queries."""

    def __init__(self, db_url: str | None = None) -> None:
        import sqlalchemy as sa

        url = db_url or os.environ.get("NOTES_DB_URL", DEFAULT_DB)
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = sa.create_engine(url)
        meta = sa.MetaData()
        self.notes = _table(meta)
        meta.create_all(self.engine)  # creates the table on first use

    @staticmethod
    def _row(r: Any) -> dict[str, Any]:
        d = dict(r._mapping)
        d["created_at"] = d["created_at"].isoformat()
        return d

    def save(self, title: str, body: str, tags: list[str], sources: list[str], author: str) -> str:
        note_id = str(uuid.uuid4())
        with self.engine.begin() as conn:  # begin(): commit on success, roll back on error
            conn.execute(self.notes.insert().values(
                id=note_id, title=title, body=body, tags=tags, source_chunk_ids=sources,
                created_at=datetime.now(UTC), author=author,
            ))  # fmt: skip
        return note_id

    def get(self, note_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(self.notes.select().where(self.notes.c.id == note_id)).first()
        return self._row(row) if row else None

    def list(self, tag: str | None, limit: int) -> list[dict[str, Any]]:
        q = self.notes.select().order_by(self.notes.c.created_at.desc())
        with self.engine.connect() as conn:
            rows = [self._row(r) for r in conn.execute(q)]
        # Tag filtering in Python keeps the query portable across SQLite and Postgres JSON.
        return [r for r in rows if tag is None or tag in r["tags"]][:limit]

    def search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        like = f"%{query}%"
        q = (
            self.notes.select()
            .where(self.notes.c.title.ilike(like) | self.notes.c.body.ilike(like))
            .order_by(self.notes.c.created_at.desc())
            .limit(limit)
        )
        with self.engine.connect() as conn:
            return [self._row(r) for r in conn.execute(q)]


def build_server(db_url: str | None = None, author: str = "atlas") -> MCPServer:
    """The atlas-notes MCP server over a NotesStore."""
    store = NotesStore(db_url)
    server = MCPServer("atlas-notes", instructions="Save and read research notes.")

    @server.tool()
    def save_note(
        title: Annotated[str, Field(min_length=1, max_length=300)],
        body: Annotated[str, Field(min_length=1, max_length=MAX_BODY)],
        tags: list[str] | None = None,
        source_chunk_ids: list[str] | None = None,
    ) -> dict[str, str]:
        """Save a note (side effect: writes to the notes database). Returns its id."""
        return {"id": store.save(title, body, tags or [], source_chunk_ids or [], author)}

    @server.tool()
    def list_notes(
        tag: str | None = None, limit: Annotated[int, Field(ge=1, le=200)] = 20
    ) -> list[dict[str, Any]]:
        """List notes, newest first, optionally only those with a tag."""
        return store.list(tag, limit)

    @server.tool()
    def get_note(id: str) -> dict[str, Any]:  # noqa: A002 (the tool's argument name)
        """Get one note by id."""
        note = store.get(id)
        if note is None:
            raise ToolError(f"note {id!r} not found")
        return note

    @server.tool()
    def search_notes(query: Annotated[str, Field(min_length=1)]) -> list[dict[str, Any]]:
        """Find notes whose title or body contains the text (case-insensitive)."""
        return store.search(query)

    @server.resource("note://{note_id}", mime_type="application/json")
    def note(note_id: str) -> dict[str, Any]:
        """A note as JSON."""
        found = store.get(note_id)
        if found is None:
            raise ResourceError(f"note {note_id!r} not found")
        return found

    return server
