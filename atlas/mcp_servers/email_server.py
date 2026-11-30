"""atlas-email: search an inbox and draft/send email, sending only to allow-listed domains.

    atlas mcp serve email            # needs EMAIL_USER and EMAIL_APP_PASSWORD

Tools:
    search_inbox(query, limit=10) -> [{uid, from, subject, date, snippet}]   (IMAP)
    read_email(uid)               -> the plain-text body
    draft_email(to, subject, body)-> {draft_id}; saved in data/drafts/ (nothing leaves Atlas)
    send_draft(draft_id)          -> sends over SMTP (side effect), only if every recipient's
                                     domain is in allowed_recipient_domains
Drafting and sending are separate steps, so a human can review (and approve) exactly what
goes out. Every send is appended to data/audit/email.jsonl (recipients count, no body).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import email
import json
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Annotated, Any

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "mcp" / "email.yaml"
DRAFTS = ROOT / "data" / "drafts"
AUDIT = ROOT / "data" / "audit" / "email.jsonl"


def _credentials() -> tuple[str, str]:
    user, password = os.environ.get("EMAIL_USER"), os.environ.get("EMAIL_APP_PASSWORD")
    if not user or not password:
        raise ToolError("EMAIL_USER / EMAIL_APP_PASSWORD are not set (add them to .env)")
    return user, password


def default_imap(cfg: dict[str, Any]) -> Any:
    """A logged-in IMAP connection (TLS)."""
    import imaplib

    imap = imaplib.IMAP4_SSL(cfg["imap_host"])
    imap.login(*_credentials())
    return imap


def default_smtp(cfg: dict[str, Any]) -> Any:
    """A logged-in SMTP connection (TLS)."""
    import smtplib

    smtp = smtplib.SMTP_SSL(cfg["smtp_host"])
    smtp.login(*_credentials())
    return smtp


def _text_part(msg: email.message.Message) -> str:
    """The first text/plain part of a message (or its payload when it isn't multipart)."""
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.get_content_type() == "text/plain":
            payload = part.get_payload(decode=True) or b""
            return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
    return ""


def _fetch(imap: Any, uid: str) -> email.message.Message:
    status, data = imap.uid("FETCH", uid, "(RFC822)")
    if status != "OK" or not data or not isinstance(data[0], tuple):
        raise ToolError(f"email {uid} not found")
    return email.message_from_bytes(data[0][1])


def build_server(
    config: dict[str, Any] | None = None,
    imap_factory: Callable[[dict], Any] | None = None,
    smtp_factory: Callable[[dict], Any] | None = None,
    drafts_dir: Path = DRAFTS,
    audit_path: Path = AUDIT,
) -> MCPServer:
    """The atlas-email server; the IMAP/SMTP factories are injectable for tests."""
    cfg = config or yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    imap_factory, smtp_factory = imap_factory or default_imap, smtp_factory or default_smtp
    allowed = {d.lower() for d in cfg.get("allowed_recipient_domains", [])}
    server = MCPServer("atlas-email", instructions="Search the inbox; draft, then send email.")

    @server.tool()
    def search_inbox(
        query: Annotated[str, Field(min_length=1)], limit: Annotated[int, Field(ge=1, le=50)] = 10
    ) -> list[dict[str, Any]]:
        """Newest matching emails: uid, from, subject, date and a short snippet."""
        imap = imap_factory(cfg)
        imap.select("INBOX", readonly=True)
        status, data = imap.uid("SEARCH", None, "TEXT", f'"{query}"')
        uids = data[0].split()[-limit:][::-1] if status == "OK" and data[0] else []
        out = []
        for raw_uid in uids:
            uid = raw_uid.decode()
            msg = _fetch(imap, uid)
            out.append({"uid": uid, "from": msg["From"], "subject": msg["Subject"],
                        "date": msg["Date"], "snippet": _text_part(msg)[:200]})  # fmt: skip
        return out

    @server.tool()
    def read_email(uid: str) -> str:
        """The plain-text body of one email."""
        imap = imap_factory(cfg)
        imap.select("INBOX", readonly=True)
        return _text_part(_fetch(imap, uid))

    @server.tool()
    def draft_email(
        to: list[str], subject: Annotated[str, Field(max_length=300)], body: str
    ) -> dict[str, str]:
        """Save a draft locally (nothing is sent). Returns its draft_id for send_draft."""
        draft_id = uuid.uuid4().hex[:12]
        drafts_dir.mkdir(parents=True, exist_ok=True)
        draft = {"to": to, "subject": subject, "body": body}
        (drafts_dir / f"{draft_id}.json").write_text(json.dumps(draft), encoding="utf-8")
        return {"draft_id": draft_id}

    @server.tool()
    def send_draft(draft_id: str) -> dict[str, Any]:
        """Send a saved draft (side effect). Every recipient's domain must be allowed."""
        path = drafts_dir / f"{draft_id}.json"
        if not path.exists():
            raise ToolError(f"draft {draft_id!r} not found")
        draft = json.loads(path.read_text(encoding="utf-8"))
        bad = [to for to in draft["to"] if to.rsplit("@", 1)[-1].lower() not in allowed]
        if bad:
            raise ToolError(f"recipient domain not allowed: {', '.join(bad)}")
        entry = {"time": datetime.now(UTC).isoformat(), "draft_id": draft_id,
                 "recipients": len(draft["to"]), "chars": len(draft["body"])}  # fmt: skip
        if cfg.get("dry_run"):
            _append(audit_path, {**entry, "dry_run": True})
            return {"dry_run": True, "would_send": draft}
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = (
            os.environ.get("EMAIL_USER", "atlas"), ", ".join(draft["to"]), draft["subject"]
        )  # fmt: skip
        msg.set_content(draft["body"])
        smtp = smtp_factory(cfg)
        smtp.sendmail(msg["From"], draft["to"], msg.as_string())
        _append(audit_path, entry)
        return {"sent": True, "recipients": draft["to"]}

    return server


def _append(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
