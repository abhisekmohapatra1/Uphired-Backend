"""Normalize source dates without inventing unknown publication times."""
from datetime import datetime, timezone, timedelta
import re

def posted_date(value, now=None):
    now = now or datetime.now(timezone.utc)
    value = str(value or "").strip()
    if not value:
        return ""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        parsed = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except ValueError:
        match = re.fullmatch(r"(\d+)\+?\s+(minute|hour|day|week|month)s?\s+ago", value.lower())
        if value.lower() in {"today", "just posted", "just now"}:
            parsed = now
        elif value.lower() == "yesterday":
            parsed = now - timedelta(days=1)
        elif match:
            parsed = now - timedelta(seconds=int(match[1]) * {"minute":60,"hour":3600,"day":86400,"week":604800,"month":2592000}[match[2]])
        else:
            return ""
    return parsed.astimezone(timezone.utc).isoformat() if parsed <= now + timedelta(days=1) else ""

def recency_key(job):
    return (bool(job.posted_at), job.posted_at)


def expired(value, now=None):
    """Date-only deadlines stay open through the end of the stated UTC day."""
    if not value:
        return False
    now = now or datetime.now(timezone.utc)
    try:
        deadline = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if len(value.strip()) == 10:
            return deadline.date() < now.date()
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return deadline <= now
    except (AttributeError, ValueError):
        return False
