"""Safe, zero-dependency local research tools for Agent Research Swarm researchers.

Provides four $0 local primary-source tools alongside optional web search:
  - `fetch_url`: SSRF-protected full-page reader (HTML -> clean readable text, raw code/JSON/text)
  - `arxiv_search`: Free public arXiv Atom API search (titles, authors, dates, abstracts, URLs)
  - `github_search`: Free public GitHub REST repository & issue search
  - `hn_search`: Free public Hacker News Algolia API search (practitioner postmortems & discussions)
  - `web_search` (optional, `--search local`, `--search local-hybrid`, `--search exa` / `exa-lite`, or
    `--search tavily`): General web search via CPU-only `$0` `local-search` (federated + ONNX reranking +
    compounding SQLite FTS5/BGE index), `local-hybrid` (`$0` local first with Exa/Tavily fallback on
    degraded/sparse results), Exa REST API, or Tavily REST API.

All network outputs are tagged as untrusted web data to resist prompt injection, and
`fetch_url` strictly blocks localhost, private RFC1918, link-local, CGNAT, and non-HTTP(S)
targets both initially and across every HTTP redirect hop.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import html
import io
import ipaddress
import json
import os
import random
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:
    msvcrt = None  # type: ignore[assignment]

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]

from .config import REPO_ROOT, resolve_config_value

USER_AGENT = "AgentResearchSwarm/1.0 (+https://github.com/BlipOnNobodysRadar/agent-research-swarm)"
DEFAULT_TIMEOUT_S = 15.0
ARXIV_TIMEOUT_S = 20.0
MAX_FETCH_BYTES = 1_500_000  # 1.5 MB raw download cap for HTML/text
MAX_PDF_FETCH_BYTES = 5_000_000  # 5 MB cap if optional PDF text extractor is available
MAX_PDF_PAGES = 60  # Page cap for PDF extraction
DEFAULT_MAX_CHARS = 16_000
MAX_ALLOWED_CHARS = 28_000
DEFAULT_FETCH_MAX_CHARS = 28_000
MIN_FETCH_MAX_CHARS = 4_000
MAX_FETCH_MAX_CHARS = 60_000
_FETCH_SOURCE_META = threading.local()
DEFAULT_TAVILY_API_URL = "https://api.tavily.com/search"
DEFAULT_EXA_API_URL = "https://api.exa.ai/search"
DEFAULT_ARXIV_API_URL = "https://export.arxiv.org/api/query"
DEFAULT_GITHUB_API_URL = "https://api.github.com/search"
DEFAULT_HN_API_BASE = "https://hn.algolia.com/api/v1"
HERE = REPO_ROOT
DEFAULT_SHARED_ENV: Path | None = None

# Global rate-limit pacing state (arXiv enforces 1 req / 3s globally per IP; GitHub search is 10/min unauth, 30/min auth)
ARXIV_MIN_INTERVAL_S = 3.1
ARXIV_PACE_FILE: Path | None = Path(tempfile.gettempdir()) / "agent_research_swarm_arxiv.pace"
_ARXIV_LOCK = threading.Lock()
_ARXIV_LAST_SLOT_TS = [0.0]

GITHUB_UNAUTH_MIN_INTERVAL_S = 2.0
GITHUB_AUTH_MIN_INTERVAL_S = 0.5
GITHUB_PACE_FILE: Path | None = Path(tempfile.gettempdir()) / "agent_research_swarm_github.pace"
_GITHUB_LOCK = threading.Lock()
_GITHUB_LAST_SLOT_TS = [0.0]

_ARXIV_PDF_RE = re.compile(
    r"^https?://(?:export\.)?arxiv\.org/pdf/([^?#]+?)(?:\.pdf)?(?:[?#].*)?$",
    re.IGNORECASE,
)


class SSRFBlockedError(ValueError):
    """Raised when a URL resolves to a disallowed scheme or non-public IP address."""


# ---------------------------------------------------------------------------
# SSRF protection (initial URL + every redirect hop)
# ---------------------------------------------------------------------------
def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    # Explicitly block CGNAT 100.64.0.0/10 (RFC 6598) which some Python versions mark non-private
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in ipaddress.IPv4Network("100.64.0.0/10"):
            return True
    return False


def validate_public_url(url: str, *, resolve_dns: bool = True) -> str:
    """Validate URL is public http(s) and does not resolve to local/private networks."""
    raw = (url or "").strip()
    if not raw:
        raise SSRFBlockedError("Empty URL.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise SSRFBlockedError(f"Blocked non-HTTP(S) scheme: {parsed.scheme!r}")
    hostname = (parsed.hostname or "").strip().lower()
    host_clean = hostname.rstrip(".")
    if not host_clean:
        raise SSRFBlockedError("Missing hostname.")
    if host_clean in {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"} or host_clean.endswith(".local") or host_clean.endswith(".internal"):
        raise SSRFBlockedError(f"Blocked local/internal hostname: {hostname!r}")

    # Direct IP literal check
    try:
        ip = ipaddress.ip_address(hostname.strip("[]"))
    except ValueError:
        ip = None
    if ip is not None:
        if _is_disallowed_ip(ip):
            raise SSRFBlockedError(f"Blocked non-public IP literal: {ip}")
        return raw

    if resolve_dns:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise SSRFBlockedError(f"DNS resolution failed for {hostname!r}: {exc}") from exc
        if not infos:
            raise SSRFBlockedError(f"DNS returned no addresses for {hostname!r}")
        for info in infos:
            sockaddr = info[4]
            addr_str = sockaddr[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError as exc:
                raise SSRFBlockedError(f"Unparseable resolved IP {addr_str!r}") from exc
            if _is_disallowed_ip(resolved_ip):
                raise SSRFBlockedError(f"Blocked hostname {hostname!r} resolving to non-public IP {resolved_ip}")

    return raw


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every redirect target against SSRF rules before following."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_public_url(resolved, resolve_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _safe_http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    max_bytes: int = MAX_FETCH_BYTES,
    validate_ssrf: bool = True,
) -> tuple[str, str, bytes]:
    """Perform SSRF-checked GET returning (final_url, content_type, body_bytes)."""
    _FETCH_SOURCE_META.http_truncated = False
    if validate_ssrf:
        validate_public_url(url, resolve_dns=True)
    req_headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/json,application/xml,text/plain;q=0.9,*/*;q=0.5"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    opener = urllib.request.build_opener(_SafeRedirectHandler() if validate_ssrf else urllib.request.HTTPRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        if validate_ssrf:
            validate_public_url(final_url, resolve_dns=True)
        content_type = resp.headers.get("Content-Type", "")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                _FETCH_SOURCE_META.http_truncated = True
                chunks.append(chunk[: max_bytes - (total - len(chunk))])
                break
            chunks.append(chunk)
        return final_url, content_type, b"".join(chunks)


# ---------------------------------------------------------------------------
# HTML -> clean readable text + publication date extractor (stdlib HTMLParser)
# ---------------------------------------------------------------------------
_META_PUB_KEYS: frozenset[str] = frozenset(
    {
        "article:published_time",
        "og:article:published_time",
        "datepublished",
        "publish_date",
        "publish-date",
        "pubdate",
        "citation_publication_date",
        "citation_date",
        "dc.date",
        "dc.date.issued",
        "dcterms.issued",
        "dcterms.created",
        "sailthru.date",
        "parsely-pub-date",
        "date",
    }
)
_META_MOD_KEYS: frozenset[str] = frozenset(
    {
        "article:modified_time",
        "og:updated_time",
        "datemodified",
        "last-modified",
        "dcterms.modified",
    }
)
_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _normalize_date_str(raw: str | None) -> str | None:
    """Normalize common HTML/JSON-LD/RFC date strings to YYYY-MM-DD (or YYYY-MM)."""
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s or len(s) > 80:
        return None
    # ISO 8601 / slash-separated YYYY-MM-DD or YYYY/MM/DD (supports trailing 'T10:20:00Z')
    m = re.search(r"(?<!\d)(199\d|20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    # Month-name formats: "June 15, 2026" or "15 Jun 2026"
    m_mdy = re.search(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(199\d|20\d{2})\b", s)
    if m_mdy and m_mdy.group(1).lower() in _MONTH_MAP:
        mo = _MONTH_MAP[m_mdy.group(1).lower()]
        d, y = int(m_mdy.group(2)), int(m_mdy.group(3))
        if 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m_dmy = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(199\d|20\d{2})\b", s)
    if m_dmy and m_dmy.group(2).lower() in _MONTH_MAP:
        mo = _MONTH_MAP[m_dmy.group(2).lower()]
        d, y = int(m_dmy.group(1)), int(m_dmy.group(3))
        if 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    # RFC 2822 dates (e.g. "Mon, 15 Jun 2026 12:00:00 GMT")
    try:
        dt_val = email.utils.parsedate_to_datetime(s)
        if dt_val is not None and 1990 <= dt_val.year <= 2099:
            return f"{dt_val.year:04d}-{dt_val.month:02d}-{dt_val.day:02d}"
    except Exception:
        pass
    # Year-month only: YYYY-MM or YYYY/MM
    m_ym = re.match(r"^(199\d|20\d{2})[-/](\d{1,2})$", s)
    if m_ym:
        y, mo = int(m_ym.group(1)), int(m_ym.group(2))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}"
    return None


def _extract_jsonld_dates(raw_json: str) -> tuple[str | None, str | None]:
    """Return (published_date, modified_date) from a JSON-LD script block."""
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None, None
    pub: str | None = None
    mod: str | None = None
    stack: list[Any] = [obj]
    seen = 0
    while stack and seen < 200:
        cur = stack.pop()
        seen += 1
        if isinstance(cur, list):
            stack.extend(reversed(cur))
        elif isinstance(cur, dict):
            if pub is None:
                for k in ("datePublished", "dateCreated", "uploadDate"):
                    if k in cur and isinstance(cur[k], str):
                        norm = _normalize_date_str(cur[k])
                        if norm:
                            pub = norm
                            break
            if mod is None and isinstance(cur.get("dateModified"), str):
                mod = _normalize_date_str(cur["dateModified"])
            if "@graph" in cur:
                stack.append(cur["@graph"])
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        if pub is not None and mod is not None:
            break
    return pub, mod


class _ReadableHTMLParser(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "iframe", "template"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "main", "header", "footer", "li", "tr", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._in_jsonld = False
        self._cur_jsonld: list[str] = []
        self._jsonld_blocks: list[str] = []
        self._meta_pub_dates: list[str] = []
        self._meta_mod_dates: list[str] = []
        self._time_pub_dates: list[str] = []
        self._time_any_dates: list[str] = []
        self.title_parts: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs if k}

        if t == "meta":
            key = (
                attr_map.get("property")
                or attr_map.get("name")
                or attr_map.get("itemprop")
                or attr_map.get("http-equiv")
                or ""
            ).strip().lower()
            content = attr_map.get("content", "").strip()
            if key and content:
                norm = _normalize_date_str(content)
                if norm:
                    if key in _META_PUB_KEYS:
                        self._meta_pub_dates.append(norm)
                    elif key in _META_MOD_KEYS:
                        self._meta_mod_dates.append(norm)
            return

        if t == "time":
            dt_attr = attr_map.get("datetime", "").strip()
            if dt_attr:
                norm = _normalize_date_str(dt_attr)
                if norm:
                    itemprop = attr_map.get("itemprop", "").strip().lower()
                    if itemprop in {"datepublished", "datecreated"} or "pubdate" in attr_map:
                        self._time_pub_dates.append(norm)
                    else:
                        self._time_any_dates.append(norm)

        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            if t == "script" and "ld+json" in attr_map.get("type", "").lower():
                self._in_jsonld = True
                self._cur_jsonld = []
            return
        if t == "title":
            self._in_title = True
        if self._skip_depth > 0:
            return
        if t in {"h1", "h2", "h3", "h4"}:
            self._parts.append("\n\n" + "#" * int(t[1]) + " ")
        elif t == "li":
            self._parts.append("\n- ")
        elif t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_jsonld:
            self._in_jsonld = False
            block = "".join(self._cur_jsonld).strip()
            if block:
                self._jsonld_blocks.append(block)
            self._cur_jsonld = []
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        if self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_jsonld:
            self._cur_jsonld.append(data)
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth > 0:
            return
        self._parts.append(data)

    def get_published_date(self) -> str | None:
        jsonld_pub: str | None = None
        jsonld_mod: str | None = None
        for blk in self._jsonld_blocks:
            p, m = _extract_jsonld_dates(blk)
            if p and jsonld_pub is None:
                jsonld_pub = p
            if m and jsonld_mod is None:
                jsonld_mod = m
            if jsonld_pub:
                break
        for candidate in (
            self._meta_pub_dates[0] if self._meta_pub_dates else None,
            jsonld_pub,
            self._time_pub_dates[0] if self._time_pub_dates else None,
            self._time_any_dates[0] if self._time_any_dates else None,
            self._meta_mod_dates[0] if self._meta_mod_dates else None,
            jsonld_mod,
        ):
            if candidate:
                return candidate
        return None

    def get_text(self) -> tuple[str, str]:
        title = re.sub(r"\s+", " ", "".join(self.title_parts)).strip()
        raw = "".join(self._parts)
        raw = html.unescape(raw)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for ln in lines:
            if not ln:
                blank_run += 1
                if blank_run <= 1 and cleaned:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(ln)
        return title, "\n".join(cleaned).strip()


def html_to_text_with_meta(raw_html: str) -> tuple[str, str, str | None]:
    """Extract (title, readable_text, published_date) from HTML."""
    parser = _ReadableHTMLParser()
    parser.feed(raw_html)
    parser.close()
    title, text = parser.get_text()
    return title, text, parser.get_published_date()


def html_to_text(raw_html: str) -> tuple[str, str]:
    title, text, _ = html_to_text_with_meta(raw_html)
    return title, text


def _wrap_untrusted(source: str, payload: str) -> str:
    safe_source = str(source or "").replace('"', "'").replace("<", "").replace(">", "")
    safe_payload = re.sub(
        r"</UNTRUSTED_WEB_DATA\s*>",
        "</UNTRUSTED_WEB_DATA_ESCAPED>",
        str(payload or ""),
        flags=re.IGNORECASE,
    )
    return (
        f'<UNTRUSTED_WEB_DATA source="{safe_source}">\n'
        f"{safe_payload}\n"
        "</UNTRUSTED_WEB_DATA>"
    )


# ---------------------------------------------------------------------------
# Cross-thread + cross-process rate-limit pacing & PDF helpers
# ---------------------------------------------------------------------------
def _update_cross_process_pace(pace_file: Path, *, min_interval_s: float, floor_ts: float = 0.0) -> float:
    """Atomically reserve the next allowed Unix timestamp in a small shared pace file."""
    pace_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(pace_file), os.O_CREAT | os.O_RDWR)
    locked = False
    try:
        # Ensure at least 1 byte exists for Windows msvcrt byte-range locking
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0.0\n")
            os.lseek(fd, 0, os.SEEK_SET)

        deadline = time.monotonic() + 30.0
        while True:
            try:
                if msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                elif fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)

        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 128).decode("ascii", errors="ignore").strip()
        try:
            prev_ts = float(raw) if raw else 0.0
        except ValueError:
            prev_ts = 0.0
        now = time.time()
        next_ts = max(now, prev_ts + min_interval_s, floor_ts)
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, f"{next_ts:.6f}\n".encode("ascii"))
        return next_ts
    finally:
        if locked:
            try:
                if msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _reserve_rate_limit_slot(
    lock: threading.Lock,
    pace_file: Path | None,
    min_interval_s: float,
    state_box: list[float],
) -> float:
    """Reserve the next paced call slot across threads and processes; returns seconds slept."""
    if min_interval_s <= 0:
        return 0.0
    with lock:
        now = time.time()
        local_next = max(now, state_box[0] + min_interval_s)
        slot_ts = local_next
        if pace_file is not None:
            try:
                slot_ts = _update_cross_process_pace(pace_file, min_interval_s=min_interval_s, floor_ts=local_next)
            except OSError:
                slot_ts = local_next
        state_box[0] = max(state_box[0], slot_ts)
    sleep_s = max(0.0, slot_ts - time.time())
    if sleep_s > 0:
        time.sleep(sleep_s)
    return sleep_s


def _push_rate_limit_cooldown(
    lock: threading.Lock,
    pace_file: Path | None,
    cooldown_s: float,
    state_box: list[float],
) -> None:
    """Advance the shared pace timestamp after a 429/403 so sibling callers also back off."""
    if cooldown_s <= 0:
        return
    target = time.time() + cooldown_s
    with lock:
        state_box[0] = max(state_box[0], target)
        if pace_file is not None:
            try:
                _update_cross_process_pace(pace_file, min_interval_s=0.0, floor_ts=target)
            except OSError:
                pass


def _rewrite_arxiv_pdf_url(url: str) -> tuple[str, str] | None:
    """If `url` is an arXiv PDF link, return (html_url, abs_url); otherwise None."""
    m = _ARXIV_PDF_RE.match((url or "").strip())
    if not m:
        return None
    paper_id = m.group(1).strip().strip("/")
    if not paper_id:
        return None
    return f"https://arxiv.org/html/{paper_id}", f"https://arxiv.org/abs/{paper_id}"


def _extract_pdf_text(pdf_bytes: bytes) -> tuple[str, str] | None:
    """Best-effort PDF text extraction using optional libraries or `pdftotext` CLI (zero hard deps)."""
    _FETCH_SOURCE_META.pdf_truncated = False
    if not pdf_bytes:
        return None

    # 1. Optional pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(pdf_bytes))
            total_pages = len(reader.pages)
            pages = [p.extract_text() or "" for p in reader.pages[:MAX_PDF_PAGES]]
            text = "\n\n".join(t.strip() for t in pages if t.strip()).strip()
            if text:
                _FETCH_SOURCE_META.pdf_truncated = total_pages > MAX_PDF_PAGES
                return f"pdf:{mod_name}", text
        except Exception:
            pass

    # 2. Optional PyMuPDF (fitz)
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            total_pages = len(doc)
            pages = [doc[i].get_text("text") or "" for i in range(min(total_pages, MAX_PDF_PAGES))]
            text = "\n\n".join(t.strip() for t in pages if t.strip()).strip()
            if text:
                _FETCH_SOURCE_META.pdf_truncated = total_pages > MAX_PDF_PAGES
                return "pdf:fitz", text
        finally:
            doc.close()
    except Exception:
        pass

    # 3. Optional system `pdftotext` (poppler)
    exe = shutil.which("pdftotext")
    if exe:
        try:
            proc = subprocess.run(
                [exe, "-", "-"],
                input=pdf_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                text = proc.stdout.decode("utf-8", errors="replace").strip()
                if text:
                    return "pdf:pdftotext", text
        except Exception:
            pass

    return None


def _format_fetched_text(
    *,
    final_url: str,
    title: str,
    extracted: str,
    limit: int,
    offset: int = 0,
    requested_url: str | None = None,
    published_date: str | None = None,
    note: str = "",
    source_truncated: bool = False,
    source_truncation_reason: str = "",
) -> dict[str, Any]:
    extracted_chars = len(extracted)
    start = max(0, min(int(offset or 0), extracted_chars))
    delivered_text = extracted[start : start + limit]
    delivered_chars = len(delivered_text)
    end_offset = start + delivered_chars
    remaining_chars = max(0, extracted_chars - end_offset)
    has_more = end_offset < extracted_chars
    src_trunc = bool(source_truncated)
    src_reason = str(source_truncation_reason or "").strip() if src_trunc else ""
    truncated = (start > 0) or has_more or src_trunc
    next_offset = end_offset if has_more else None
    doc_sha256 = hashlib.sha256(extracted.encode("utf-8", errors="replace")).hexdigest()

    if start >= extracted_chars and extracted_chars > 0:
        body = (
            f"[... offset {start} >= total {extracted_chars} chars; 0 chars remaining ...]"
        )
    else:
        body = delivered_text
        if has_more:
            body += (
                f"\n\n[... truncated at {end_offset} of {extracted_chars} chars "
                f"(slice [{start}:{end_offset}], {remaining_chars} remaining). "
                f"To continue reading, call fetch_url(url={final_url!r}, offset={next_offset}, max_chars={limit}) ...]"
            )
        elif start > 0:
            body += (
                f"\n\n[... final slice [{start}:{end_offset}] of {extracted_chars} chars (0 remaining) ...]"
            )
        if src_trunc:
            body += (
                f"\n\n[... WARNING: upstream source was truncated before extraction ({src_reason or 'upstream_limit'}); "
                "this document was NOT retrieved in full ...]"
            )

    def _is_scheme_only_upgrade(req_u: str | None, fin_u: str) -> bool:
        if not req_u:
            return False
        rl = req_u.strip().lower()
        fl = fin_u.strip().lower()
        return rl.startswith("http://") and fl.startswith("https://") and rl[7:] == fl[8:]

    distinct_req = requested_url if (requested_url and requested_url != final_url and not _is_scheme_only_upgrade(requested_url, final_url)) else None
    header = f"URL: {final_url}\n"
    if distinct_req:
        header += f"Requested URL: {distinct_req}\n"
    if title:
        header += f"Title: {title}\n"
    if published_date:
        header += f"Published: {published_date}\n"
    if start > 0 or has_more:
        header += f"Range: {start}-{end_offset} of {extracted_chars} chars\n"
    if src_trunc:
        header += f"Source Truncated: yes ({src_reason or 'upstream_limit'})\n"
    if note:
        header += f"Note: {note}\n"

    out: dict[str, Any] = {
        "ok": True,
        "url": final_url,
        "canonical_final_url": final_url,
        "title": title,
        "chars": extracted_chars,
        "total_chars": extracted_chars,
        "extracted_chars": extracted_chars,
        "offset": start,
        "end_offset": end_offset,
        "next_offset": next_offset,
        "delivered_chars": delivered_chars,
        "remaining_chars": remaining_chars,
        "has_more": has_more,
        "truncated": truncated,
        "source_truncated": src_trunc,
        "doc_sha256": doc_sha256,
        "content": _wrap_untrusted(final_url, header + "\n" + body),
    }
    if src_reason:
        out["source_truncation_reason"] = src_reason
    if published_date:
        out["published_date"] = published_date
    if distinct_req:
        out["requested_url"] = distinct_req
        out["rewritten_from"] = distinct_req
    return out


# ---------------------------------------------------------------------------
# Tool implementations ($0 local primary-source tools)
# ---------------------------------------------------------------------------
def _fetch_arxiv_rewritten(
    original_url: str,
    html_url: str,
    abs_url: str,
    *,
    limit: int,
    offset: int = 0,
) -> dict[str, Any] | None:
    """Attempt arXiv /html/ first, then /abs/, returning structured ok dict or None."""
    for candidate, kind in ((html_url, "arXiv HTML"), (abs_url, "arXiv abstract")):
        _FETCH_SOURCE_META.http_truncated = False
        try:
            final_url, content_type, data = _safe_http_get(candidate)
        except Exception:
            continue
        http_trunc = bool(getattr(_FETCH_SOURCE_META, "http_truncated", False))
        if len(data) > MAX_FETCH_BYTES:
            data = data[:MAX_FETCH_BYTES]
            http_trunc = True
        ct_low = content_type.lower()
        if "application/pdf" in ct_low or final_url.lower().endswith(".pdf"):
            continue
        text_raw = data.decode("utf-8", errors="replace")
        if "html" in ct_low or "<html" in text_raw[:500].lower():
            title, extracted, pub_date = html_to_text_with_meta(text_raw)
        else:
            title, extracted, pub_date = "", text_raw.strip(), None
        if len(extracted) >= 80:
            return _format_fetched_text(
                final_url=final_url,
                title=title,
                extracted=extracted,
                limit=limit,
                offset=offset,
                requested_url=original_url,
                published_date=pub_date,
                note=f"Auto-rewrote arXiv PDF link to {kind} for clean full-text extraction.",
                source_truncated=http_trunc,
                source_truncation_reason=("http_download_limit" if http_trunc else ""),
            )
    return None


def tool_fetch_url(
    url: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    offset: int = 0,
    max_allowed_chars: int = MAX_ALLOWED_CHARS,
) -> dict[str, Any]:
    """Fetch a public URL and extract clean readable text (SSRF-checked, supports chunked offset reads)."""
    cap = max(1000, min(int(max_allowed_chars or MAX_ALLOWED_CHARS), MAX_FETCH_MAX_CHARS))
    limit = max(1000, min(int(max_chars or DEFAULT_MAX_CHARS), cap))
    safe_offset = max(0, int(offset or 0))

    # Validate scheme/host SSRF up front before any rewrite (_safe_http_get enforces full DNS SSRF on fetch)
    try:
        validate_public_url(url, resolve_dns=False)
    except SSRFBlockedError as exc:
        return {"ok": False, "url": url, "error": f"SSRF_BLOCKED: {exc}"}

    # Auto-rewrite arXiv PDF URLs -> /html/ (fallback /abs/) before downloading binary PDFs
    rewritten = _rewrite_arxiv_pdf_url(url)
    if rewritten is not None:
        html_url, abs_url = rewritten
        ok_doc = _fetch_arxiv_rewritten(url, html_url, abs_url, limit=limit, offset=safe_offset)
        if ok_doc is not None:
            return ok_doc

    is_likely_pdf = (url or "").strip().lower().split("?", 1)[0].endswith(".pdf")
    fetch_max_bytes = MAX_PDF_FETCH_BYTES if is_likely_pdf else MAX_FETCH_BYTES
    _FETCH_SOURCE_META.http_truncated = False
    try:
        final_url, content_type, data = _safe_http_get(
            url,
            max_bytes=fetch_max_bytes,
        )
    except SSRFBlockedError as exc:
        return {"ok": False, "url": url, "error": f"SSRF_BLOCKED: {exc}"}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "url": url, "error": f"HTTP {exc.code}: {exc.reason}"}
    except Exception as exc:
        return {"ok": False, "url": url, "error": f"{type(exc).__name__}: {exc}"}

    http_trunc = bool(getattr(_FETCH_SOURCE_META, "http_truncated", False))
    if len(data) > fetch_max_bytes:
        data = data[:fetch_max_bytes]
        http_trunc = True

    ct_low = content_type.lower()
    if "application/pdf" in ct_low or final_url.lower().split("?", 1)[0].endswith(".pdf") or data[:5] == b"%PDF-":
        # Handle redirects that landed on an arXiv PDF
        rewritten_final = _rewrite_arxiv_pdf_url(final_url)
        if rewritten_final is not None:
            ok_doc = _fetch_arxiv_rewritten(url, rewritten_final[0], rewritten_final[1], limit=limit, offset=safe_offset)
            if ok_doc is not None:
                return ok_doc

        _FETCH_SOURCE_META.pdf_truncated = False
        pdf_extracted = _extract_pdf_text(data)
        if pdf_extracted is not None:
            pdf_trunc = bool(getattr(_FETCH_SOURCE_META, "pdf_truncated", False))
            if len(pdf_extracted) == 3:
                extractor, extracted, explicit_pdf_trunc = pdf_extracted  # type: ignore[misc]
                pdf_trunc = pdf_trunc or bool(explicit_pdf_trunc)
            else:
                extractor, extracted = pdf_extracted  # type: ignore[misc]
            reasons: list[str] = []
            if http_trunc:
                reasons.append("http_download_limit")
            if pdf_trunc:
                reasons.append("pdf_page_limit")
            return _format_fetched_text(
                final_url=final_url,
                title="",
                extracted=extracted,
                limit=limit,
                offset=safe_offset,
                requested_url=url if url != final_url else None,
                note=f"Extracted PDF text via {extractor}.",
                source_truncated=bool(reasons),
                source_truncation_reason="+".join(reasons),
            )
        return {
            "ok": False,
            "url": final_url,
            "content_type": content_type,
            "error": (
                "Binary PDF could not be parsed (no optional pypdf/PyMuPDF/pdftotext installed). "
                "For arXiv papers, /html/ and /abs/ are auto-fetched; for non-arXiv PDFs, cite the landing HTML page."
            ),
        }
    if any(ct_low.startswith(p) for p in ("image/", "audio/", "video/", "application/octet-stream", "application/zip")):
        return {"ok": False, "url": final_url, "content_type": content_type, "error": f"Skipped binary content-type: {content_type}"}

    text_raw = data.decode("utf-8", errors="replace")
    title = ""
    pub_date: str | None = None
    if "html" in ct_low or "<html" in text_raw[:500].lower() or "<!doctype html" in text_raw[:500].lower():
        title, extracted, pub_date = html_to_text_with_meta(text_raw)
    else:
        extracted = text_raw.strip()

    return _format_fetched_text(
        final_url=final_url,
        title=title,
        extracted=extracted,
        limit=limit,
        offset=safe_offset,
        requested_url=url if url != final_url else None,
        published_date=pub_date,
        source_truncated=http_trunc,
        source_truncation_reason=("http_download_limit" if http_trunc else ""),
    )


def _parse_retry_after_s(headers: Any, *, cap: float = 20.0) -> float:
    if not headers:
        return 0.0
    try:
        raw_ra = headers.get("Retry-After")
        if raw_ra:
            return min(cap, max(0.0, float(raw_ra)))
    except (TypeError, ValueError):
        pass
    try:
        raw_reset = headers.get("X-RateLimit-Reset")
        if raw_reset:
            delta = float(raw_reset) - time.time()
            if 0 < delta <= cap:
                return delta
    except (TypeError, ValueError):
        pass
    return 0.0


def tool_arxiv_search(
    query: str,
    max_results: int = 8,
    *,
    sort_by: str = "relevance",
    api_url: str = DEFAULT_ARXIV_API_URL,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Search arXiv public Atom API (free, $0) with cross-process 3.1s pacing, sort_by, and 429/5xx backoff."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty query."}
    n = max(1, min(int(max_results or 8), 15))
    sb_raw = (sort_by or "relevance").strip().lower()
    if sb_raw in {"submitteddate", "submitted_date", "date", "recent"}:
        sb = "submittedDate"
    elif sb_raw in {"lastupdateddate", "last_updated_date", "updated"}:
        sb = "lastUpdatedDate"
    else:
        sb = "relevance"
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{q}",
            "start": 0,
            "max_results": n,
            "sortBy": sb,
            "sortOrder": "descending",
        }
    )
    url = f"{api_url}?{params}"
    data: bytes | None = None
    last_err = "arXiv request failed."
    for attempt in range(max_retries + 1):
        _reserve_rate_limit_slot(_ARXIV_LOCK, ARXIV_PACE_FILE, ARXIV_MIN_INTERVAL_S, _ARXIV_LAST_SLOT_TS)
        try:
            _, _, data = _safe_http_get(url, timeout=ARXIV_TIMEOUT_S, validate_ssrf=False)
            break
        except urllib.error.HTTPError as exc:
            last_err = f"HTTPError: HTTP Error {exc.code}: {exc.reason}"
            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                ra = _parse_retry_after_s(exc.headers, cap=25.0)
                backoff = ra if ra > 0 else min(25.0, (4.0 * (2 ** attempt)) + random.uniform(0.3, 1.2))
                _push_rate_limit_cooldown(_ARXIV_LOCK, ARXIV_PACE_FILE, backoff, _ARXIV_LAST_SLOT_TS)
                time.sleep(backoff)
                continue
            return {"ok": False, "query": q, "error": last_err}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                backoff = min(15.0, (2.0 * (2 ** attempt)) + random.uniform(0.2, 0.8))
                time.sleep(backoff)
                continue
            return {"ok": False, "query": q, "error": last_err}
        except Exception as exc:
            return {"ok": False, "query": q, "error": f"{type(exc).__name__}: {exc}"}

    if data is None:
        return {"ok": False, "query": q, "error": last_err}

    try:
        root = ET.fromstring(data)
    except Exception as exc:
        return {"ok": False, "query": q, "error": f"{type(exc).__name__}: {exc}"}

    ns = {"a": "http://www.w3.org/2005/Atom"}
    items: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ns):
        entry_id = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", default="", namespaces=ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", default="", namespaces=ns) or "")).strip()
        published = (entry.findtext("a:published", default="", namespaces=ns) or "")[:10]
        authors = [
            (a.findtext("a:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("a:author", ns)
        ][:5]
        html_url = entry_id.replace("/abs/", "/html/") if "/abs/" in entry_id else ""
        items.append(
            {
                "title": title,
                "published": published,
                "authors": authors,
                "abs_url": entry_id,
                "html_url": html_url,
                "abstract": summary[:900],
            }
        )

    source_dates = {it["abs_url"]: it["published"] for it in items if it.get("abs_url") and it.get("published")}
    return {
        "ok": True,
        "source": "arxiv",
        "query": q,
        "sort_by": sb,
        "count": len(items),
        "content": _wrap_untrusted(f"arxiv:{q}", json.dumps(items, ensure_ascii=False, indent=2)),
        "urls": [it["abs_url"] for it in items if it.get("abs_url")],
        "source_dates": source_dates,
    }


def resolve_github_key() -> str | None:
    """Resolve GITHUB_TOKEN / GH_TOKEN from env or local .env files without ever printing it."""
    inc_cwd = HERE == REPO_ROOT
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        key = resolve_config_value(
            name,
            package_root=HERE,
            extra_env_file=DEFAULT_SHARED_ENV,
            include_cwd=inc_cwd,
        )
        if key:
            return key
    return None


def tool_github_search(
    query: str,
    kind: str = "repositories",
    max_results: int = 8,
    *,
    sort: str = "best",
    api_url: str = DEFAULT_GITHUB_API_URL,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Search public GitHub repositories or issues via GitHub REST API (free, $0) with token, sort, & pacing."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty query."}
    k = (kind or "repositories").strip().lower()
    if k not in {"repositories", "issues"}:
        k = "repositories"
    n = max(1, min(int(max_results or 8), 15))
    s_raw = (sort or "best").strip().lower()
    q_params: dict[str, Any] = {"q": q, "per_page": n}
    eff_sort = "best"
    if s_raw == "updated":
        q_params["sort"] = "updated"
        q_params["order"] = "desc"
        eff_sort = "updated"
    params = urllib.parse.urlencode(q_params)
    url = f"{api_url.rstrip('/')}/{k}?{params}"
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    gh_token = resolve_github_key()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    pace_s = GITHUB_AUTH_MIN_INTERVAL_S if gh_token else GITHUB_UNAUTH_MIN_INTERVAL_S
    parsed: dict[str, Any] | None = None
    last_err = "GitHub search failed."
    for attempt in range(max_retries + 1):
        _reserve_rate_limit_slot(_GITHUB_LOCK, GITHUB_PACE_FILE, pace_s, _GITHUB_LAST_SLOT_TS)
        try:
            _, _, data = _safe_http_get(url, headers=headers, validate_ssrf=False)
            parsed = json.loads(data.decode("utf-8", errors="replace"))
            break
        except urllib.error.HTTPError as exc:
            last_err = f"GitHub HTTP {exc.code}: {exc.reason}"
            if exc.code in {403, 429, 500, 502, 503, 504} and attempt < max_retries:
                ra = _parse_retry_after_s(exc.headers, cap=15.0)
                backoff = ra if ra > 0 else min(12.0, (2.5 * (2 ** attempt)) + random.uniform(0.2, 0.8))
                _push_rate_limit_cooldown(_GITHUB_LOCK, GITHUB_PACE_FILE, backoff, _GITHUB_LAST_SLOT_TS)
                time.sleep(backoff)
                continue
            return {"ok": False, "query": q, "kind": k, "error": last_err}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(8.0, (1.5 * (2 ** attempt)) + random.uniform(0.1, 0.5)))
                continue
            return {"ok": False, "query": q, "kind": k, "error": last_err}
        except Exception as exc:
            return {"ok": False, "query": q, "kind": k, "error": f"{type(exc).__name__}: {exc}"}

    if parsed is None:
        return {"ok": False, "query": q, "kind": k, "error": last_err}

    items: list[dict[str, Any]] = []
    for row in (parsed.get("items") or [])[:n]:
        if k == "repositories":
            items.append(
                {
                    "full_name": row.get("full_name"),
                    "url": row.get("html_url"),
                    "stars": row.get("stargazers_count"),
                    "language": row.get("language"),
                    "updated_at": (row.get("updated_at") or "")[:10],
                    "description": (row.get("description") or "")[:400],
                }
            )
        else:
            items.append(
                {
                    "title": row.get("title"),
                    "url": row.get("html_url"),
                    "state": row.get("state"),
                    "comments": row.get("comments"),
                    "created_at": (row.get("created_at") or "")[:10],
                    "updated_at": (row.get("updated_at") or "")[:10],
                    "body_excerpt": re.sub(r"\s+", " ", (row.get("body") or ""))[:600],
                }
            )

    source_dates = {
        it["url"]: (it.get("updated_at") or it.get("created_at") or "")
        for it in items
        if it.get("url") and (it.get("updated_at") or it.get("created_at"))
    }
    return {
        "ok": True,
        "source": f"github:{k}",
        "query": q,
        "sort": eff_sort,
        "count": len(items),
        "content": _wrap_untrusted(f"github:{k}:{q}", json.dumps(items, ensure_ascii=False, indent=2)),
        "urls": [it["url"] for it in items if it.get("url")],
        "source_dates": source_dates,
    }


def tool_hn_search(
    query: str,
    tag: str = "story",
    max_results: int = 8,
    *,
    sort_by_date: bool = False,
    api_base: str = DEFAULT_HN_API_BASE,
) -> dict[str, Any]:
    """Search Hacker News via public Algolia API (free, $0), optionally sorted by date."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty query."}
    t = (tag or "story").strip().lower()
    if t not in {"story", "comment"}:
        t = "story"
    n = max(1, min(int(max_results or 8), 15))
    by_date = bool(sort_by_date)
    endpoint = "search_by_date" if by_date else "search"
    params = urllib.parse.urlencode({"query": q, "tags": t, "hitsPerPage": n})
    url = f"{api_base.rstrip('/')}/{endpoint}?{params}"
    try:
        _, _, data = _safe_http_get(url, validate_ssrf=False)
        parsed = json.loads(data.decode("utf-8", errors="replace"))
    except Exception as exc:
        return {"ok": False, "query": q, "error": f"{type(exc).__name__}: {exc}"}

    items: list[dict[str, Any]] = []
    for hit in (parsed.get("hits") or [])[:n]:
        oid = hit.get("objectID") or ""
        hn_url = f"https://news.ycombinator.com/item?id={oid}" if oid else ""
        if t == "story":
            items.append(
                {
                    "title": hit.get("title"),
                    "url": hit.get("url") or hn_url,
                    "hn_url": hn_url,
                    "points": hit.get("points"),
                    "num_comments": hit.get("num_comments"),
                    "created_at": (hit.get("created_at") or "")[:10],
                }
            )
        else:
            raw_comment = html.unescape(re.sub(r"<[^>]+>", " ", hit.get("comment_text") or ""))
            items.append(
                {
                    "story_title": hit.get("story_title"),
                    "hn_url": hn_url,
                    "created_at": (hit.get("created_at") or "")[:10],
                    "comment_excerpt": re.sub(r"\s+", " ", raw_comment).strip()[:700],
                }
            )

    source_dates: dict[str, str] = {}
    for it in items:
        d = it.get("created_at") or ""
        if not d:
            continue
        if it.get("hn_url"):
            source_dates[it["hn_url"]] = d
        if it.get("url"):
            source_dates[it["url"]] = d
    return {
        "ok": True,
        "source": f"hn:{t}",
        "query": q,
        "sort_by_date": by_date,
        "count": len(items),
        "content": _wrap_untrusted(f"hn:{t}:{q}", json.dumps(items, ensure_ascii=False, indent=2)),
        "urls": [it.get("url") or it.get("hn_url") for it in items if it.get("url") or it.get("hn_url")],
        "source_dates": source_dates,
    }


def _read_env_file_key(env_path: Path, key_name: str) -> str | None:
    if not env_path.is_file():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        return None
    return None


def resolve_tavily_key() -> str | None:
    """Resolve TAVILY_API_KEY from env or local .env files without ever printing it."""
    return resolve_config_value(
        "TAVILY_API_KEY",
        package_root=HERE,
        extra_env_file=DEFAULT_SHARED_ENV,
        include_cwd=(HERE == REPO_ROOT),
    )


def resolve_exa_key() -> str | None:
    """Resolve EXA_API_KEY from env or local .env files without ever printing it."""
    return resolve_config_value(
        "EXA_API_KEY",
        package_root=HERE,
        extra_env_file=DEFAULT_SHARED_ENV,
        include_cwd=(HERE == REPO_ROOT),
    )


def _post_json_with_retry(
    *,
    api_url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    provider_label: str,
    timeout: float = DEFAULT_TIMEOUT_S,
    max_retries: int = 3,
) -> tuple[dict[str, Any] | None, str | None]:
    """POST JSON with bounded backoff retry on HTTP 429/5xx & transient network errors."""
    body = json.dumps(payload).encode("utf-8")
    last_err = f"{provider_label} request failed."
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(api_url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace")), None
        except urllib.error.HTTPError as exc:
            err_snippet = ""
            try:
                err_snippet = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"{provider_label} HTTP {exc.code}: {exc.reason}" + (f" ({err_snippet})" if err_snippet else "")
            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                retry_after = 0.0
                try:
                    raw_ra = exc.headers.get("Retry-After") if exc.headers else None
                    if raw_ra:
                        retry_after = min(15.0, max(0.0, float(raw_ra)))
                except (TypeError, ValueError):
                    retry_after = 0.0
                backoff = retry_after if retry_after > 0 else min(12.0, (1.5 * (2 ** attempt)) + random.uniform(0.2, 0.8))
                time.sleep(backoff)
                continue
            return None, last_err
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(10.0, (1.0 * (2 ** attempt)) + random.uniform(0.1, 0.5)))
                continue
            return None, last_err
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
    return None, last_err


def tool_exa_search(
    query: str,
    *,
    search_type: str = "auto",
    max_results: int = 8,
    start_published_date: str | None = None,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    api_key: str | None = None,
    api_url: str = DEFAULT_EXA_API_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Semantic/hybrid web search via Exa REST API (Starter: $10/mo free; auto=$7/1k, lite=$4/1k)."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty query."}
    key = (api_key or resolve_exa_key() or "").strip()
    if not key:
        return {
            "ok": False,
            "query": q,
            "error": "EXA_API_KEY not found in environment or .env. Set EXA_API_KEY or use --search tavily / --search free.",
        }

    st = (search_type or "auto").strip().lower()
    if st not in {"auto", "lite"}:
        st = "auto"
    n = max(1, min(int(max_results or 8), 10))  # <=10 stays within base per-request price

    payload: dict[str, Any] = {
        "query": q,
        "type": st,
        "numResults": n,
        "contents": {
            "highlights": {"maxCharacters": 1200},
        },
    }
    if start_published_date:
        spd = str(start_published_date).strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}", spd):
            payload["startPublishedDate"] = spd if "T" in spd else f"{spd[:10]}T00:00:00.000Z"
    if include_domains:
        inc = [str(d).strip() for d in include_domains if str(d).strip()][:10]
        if inc:
            payload["includeDomains"] = inc
    if exclude_domains:
        exc = [str(d).strip() for d in exclude_domains if str(d).strip()][:10]
        if exc:
            payload["excludeDomains"] = exc

    exa_headers = {
        "x-api-key": key,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    parsed, err = _post_json_with_retry(
        api_url=api_url,
        payload=payload,
        headers=exa_headers,
        provider_label="Exa",
        timeout=timeout,
    )
    if err is not None or parsed is None:
        return {"ok": False, "query": q, "error": err or "Empty Exa response."}

    items: list[dict[str, Any]] = []
    for row in (parsed.get("results") or [])[:n]:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "").strip()
        raw_hl = row.get("highlights")
        if isinstance(raw_hl, list):
            snippet = " ... ".join(re.sub(r"\s+", " ", str(h)).strip() for h in raw_hl if str(h).strip())
        elif isinstance(raw_hl, str):
            snippet = re.sub(r"\s+", " ", raw_hl).strip()
        else:
            snippet = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
        entry: dict[str, Any] = {
            "title": str(row.get("title") or "").strip(),
            "url": url,
            "highlights": snippet[:1200],
        }
        if row.get("publishedDate"):
            entry["published_date"] = str(row["publishedDate"])[:20]
        if row.get("author"):
            entry["author"] = str(row["author"]).strip()[:80]
        items.append(entry)

    cost_usd: float | None = None
    cost_obj = parsed.get("costDollars")
    if isinstance(cost_obj, dict) and cost_obj.get("total") is not None:
        try:
            cost_usd = max(0.0, float(cost_obj["total"]))
        except (TypeError, ValueError):
            cost_usd = None
    if cost_usd is None:
        cost_usd = 0.004 if st == "lite" else 0.007

    source_dates = {
        it["url"]: str(it["published_date"])[:10]
        for it in items
        if it.get("url") and it.get("published_date")
    }
    return {
        "ok": True,
        "source": f"exa:{st}",
        "query": q,
        "count": len(items),
        "cost_usd": round(cost_usd, 6),
        "content": _wrap_untrusted(f"exa:{st}:{q}", json.dumps(items, ensure_ascii=False, indent=2)),
        "urls": [it["url"] for it in items if it.get("url")],
        "source_dates": source_dates,
    }


_VALID_TAVILY_TIME_RANGES: dict[str, str] = {
    "day": "day", "d": "day",
    "week": "week", "w": "week",
    "month": "month", "m": "month",
    "year": "year", "y": "year",
}


def tool_tavily_search(
    query: str,
    *,
    topic: str = "general",
    max_results: int = 8,
    time_range: str | None = None,
    api_key: str | None = None,
    api_url: str = DEFAULT_TAVILY_API_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """General web search via Tavily REST API (basic depth = 1 credit/req, 1,000/mo free)."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty query."}
    key = (api_key or resolve_tavily_key() or "").strip()
    if not key:
        return {
            "ok": False,
            "query": q,
            "error": "TAVILY_API_KEY not found in environment or .env. Set TAVILY_API_KEY or use --search free.",
        }

    t = (topic or "general").strip().lower()
    if t not in {"general", "news"}:
        t = "general"
    n = max(1, min(int(max_results or 8), 10))

    payload: dict[str, Any] = {
        "query": q,
        "search_depth": "basic",  # Strictly 1 credit/call so 1,000/mo free tier = 1,000 searches
        "topic": t,
        "max_results": n,
        "include_answer": False,
        "include_raw_content": False,
    }
    if time_range:
        tr_norm = _VALID_TAVILY_TIME_RANGES.get(str(time_range).strip().lower())
        if tr_norm:
            payload["time_range"] = tr_norm
    parsed, err = _post_json_with_retry(
        api_url=api_url,
        payload=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        provider_label="Tavily",
        timeout=timeout,
    )
    if err is not None or parsed is None:
        return {"ok": False, "query": q, "error": err or "Empty Tavily response."}

    items: list[dict[str, Any]] = []
    for row in (parsed.get("results") or [])[:n]:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "").strip()
        entry: dict[str, Any] = {
            "title": str(row.get("title") or "").strip(),
            "url": url,
            "snippet": re.sub(r"\s+", " ", str(row.get("content") or "")).strip()[:800],
        }
        if row.get("published_date"):
            entry["published_date"] = str(row["published_date"])[:20]
        items.append(entry)

    source_dates = {
        it["url"]: str(it["published_date"])[:10]
        for it in items
        if it.get("url") and it.get("published_date")
    }
    return {
        "ok": True,
        "source": f"tavily:{t}",
        "query": q,
        "count": len(items),
        "content": _wrap_untrusted(f"tavily:{t}:{q}", json.dumps(items, ensure_ascii=False, indent=2)),
        "urls": [it["url"] for it in items if it.get("url")],
        "source_dates": source_dates,
    }


# ---------------------------------------------------------------------------
# OpenAI / OpenRouter function tool schemas & dispatcher
# ---------------------------------------------------------------------------
EXA_WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Semantic & hybrid live web search (via Exa) returning query-relevant page highlights. "
            "Excels at descriptive natural-language queries for primary sources, engineering postmortems, "
            "peer-reviewed papers, niche blogs, benchmarks, and adjacent-field writeups. Describe the kind "
            "of source you want directly in the query (no search smuggling), and follow up high-signal URLs "
            "with `fetch_url` to read primary sources in full."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Unbiased descriptive or semantic web search query.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of web results to return (1-10, default 8).",
                },
                "start_published_date": {
                    "type": "string",
                    "description": "Optional YYYY-MM-DD lower bound on publication date for recency filtering.",
                },
            },
            "required": ["query"],
        },
    },
}

TAVILY_WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the live public web (via Tavily) for primary sources, engineering blogs, docs, benchmarks, "
            "discussions, and adjacent-field writeups. Use unbiased queries (no search smuggling) and follow up "
            "on high-signal URLs with `fetch_url` to read primary sources in full."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Unbiased web search query."},
                "topic": {
                    "type": "string",
                    "enum": ["general", "news"],
                    "description": "Search general web (default 'general') or recent 'news'.",
                },
                "time_range": {
                    "type": "string",
                    "enum": ["day", "week", "month", "year"],
                    "description": "Optional recency filter restricting results to the last day, week, month, or year.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of web results to return (1-10, default 8).",
                },
            },
            "required": ["query"],
        },
    },
}

LOCAL_SEARCH_WEB_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the live public web using the local CPU-only federated + neural search engine ($0/query: "
            "HN, Mwmbl, Wiby, OpenAlex, arXiv, HF Papers/Models, GitHub, Wikipedia, StackExchange, Discourse, "
            "curated indie blogs + Marginalia anchors, and compounding local FTS5+vector index with cross-encoder "
            "passage highlights and published_date metadata). Use unbiased queries (no search smuggling) and "
            "follow up on promising primary URLs with `fetch_url`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Unbiased web search query."},
                "mode": {
                    "type": "string",
                    "enum": ["auto", "fast", "deep"],
                    "description": "Search depth: 'auto' (default, extracted highlights), 'fast' (snippets), or 'deep'.",
                },
                "start_published_date": {
                    "type": "string",
                    "description": "Optional YYYY-MM-DD recency lower bound (forwarded to Exa/Tavily on escalation).",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of web results to return (1-12, default 8).",
                },
            },
            "required": ["query"],
        },
    },
}

_LOCAL_SEARCH_INIT_LOCK = threading.Lock()
_LOCAL_SEARCH_PKG_DIR = HERE.parent / "local-search"
_LOCAL_SEARCH_VENV_SITE: Path | None = None
_QUOTA_OR_UNAVAILABLE_RE = re.compile(
    r"(?:HTTP\s+(?:401|402|403|429|432)\b|quota|credit|exceeded|insufficient|payment\s+required|"
    r"rate\s*limit|not\s+found\s+in\s+environment)",
    re.IGNORECASE,
)


def _is_quota_or_unavailable_error(err: str | None) -> bool:
    return bool(_QUOTA_OR_UNAVAILABLE_RE.search(str(err or "")))


def _start_date_to_tavily_time_range(start_published_date: str | None, *, today: dt.date | None = None) -> str | None:
    spd = str(start_published_date or "").strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}", spd):
        return None
    try:
        start_d = dt.date.fromisoformat(spd[:10])
    except ValueError:
        return None
    anchor = today if today is not None else dt.date.today()
    days = (anchor - start_d).days
    if days <= 2:
        return "day"
    if days <= 10:
        return "week"
    if days <= 45:
        return "month"
    if days <= 400:
        return "year"
    return None


def _attach_local_source_dates(res: dict[str, Any]) -> dict[str, Any]:
    """Hoist normalized {url: YYYY-MM-DD} dates from local-search results for Citation Years audit."""
    if not isinstance(res, dict) or isinstance(res.get("source_dates"), dict) and res["source_dates"]:
        return res
    source_dates: dict[str, str] = {}
    for it in res.get("results") or []:
        if not isinstance(it, dict):
            continue
        u = str(it.get("url") or "").strip()
        d = _normalize_date_str(it.get("published_date"))
        if u and d:
            source_dates[u] = d
    if not source_dates:
        return res
    out = dict(res)
    out["source_dates"] = source_dates
    return out


def _local_hard_failure_rate(tel: dict[str, Any]) -> float:
    """Compute true error/timeout/throttle failure rate, treating benign 'empty' adapters as healthy."""
    engine_statuses = tel.get("engine_statuses")
    if isinstance(engine_statuses, dict) and engine_statuses:
        ext_statuses = [
            str(st).lower()
            for eng, st in engine_statuses.items()
            if eng not in {"local_index", "indie_index"} and str(st).lower() != "skipped_quorum"
        ]
        if not ext_statuses:
            return 0.0
        hard_fail = sum(1 for st in ext_statuses if st not in {"ok", "empty"})
        return hard_fail / len(ext_statuses)
    return float(tel.get("absence_rate") or 0.0)


def _resolve_local_search_paths() -> tuple[Path | None, Path | None]:
    inc_cwd = HERE == REPO_ROOT
    raw_dir = resolve_config_value("LOCAL_SEARCH_DIR", package_root=HERE, extra_env_file=DEFAULT_SHARED_ENV, include_cwd=inc_cwd)
    raw_site = resolve_config_value("LOCAL_SEARCH_VENV_SITE", package_root=HERE, extra_env_file=DEFAULT_SHARED_ENV, include_cwd=inc_cwd)
    pkg_dir = Path(raw_dir).expanduser() if raw_dir else _LOCAL_SEARCH_PKG_DIR
    venv_site = Path(raw_site).expanduser() if raw_site else _LOCAL_SEARCH_VENV_SITE
    return (pkg_dir if (pkg_dir and pkg_dir.is_dir()) else None), (venv_site if (venv_site and venv_site.is_dir()) else None)


def is_local_search_available() -> bool:
    """Return True if optional `local_search` backend is importable or configured locally."""
    import importlib.util
    if importlib.util.find_spec("local_search") is not None:
        return True
    pkg_dir, _ = _resolve_local_search_paths()
    if pkg_dir is not None and ((pkg_dir / "local_search.py").is_file() or (pkg_dir / "local_search" / "__init__.py").is_file()):
        return True
    return False


def _load_local_search_fn():
    """Import optional `search_web_local` lazily without mutating GPU env."""
    with _LOCAL_SEARCH_INIT_LOCK:
        import sys
        pkg_dir, venv_site = _resolve_local_search_paths()
        for p in (pkg_dir, venv_site):
            if p is not None and p.is_dir():
                ps = str(p)
                if ps not in sys.path:
                    sys.path.append(ps)
        from local_search import search_web_local  # type: ignore[import-not-found]
        return search_web_local


def tool_local_search(
    query: str,
    *,
    max_results: int = 8,
    mode: str = "auto",
    start_published_date: str | None = None,
    fallback_backend: str | None = None,
    exa_api_key: str | None = None,
    exa_api_url: str = DEFAULT_EXA_API_URL,
    tavily_api_key: str | None = None,
    tavily_api_url: str = DEFAULT_TAVILY_API_URL,
) -> dict[str, Any]:
    """Run CPU-only $0 local-search, optionally escalating to Exa/Tavily on sparse/low-confidence/hard-fail queries."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty query."}
    n = max(1, min(int(max_results or 8), 12))
    m = (mode or "auto").strip().lower()
    if m not in {"auto", "fast", "deep"}:
        m = "auto"

    try:
        search_fn = _load_local_search_fn()
        res = search_fn(q, max_results=n, mode=m)
    except Exception as exc:
        res = {"ok": False, "query": q, "count": 0, "error": f"local-search error: {type(exc).__name__}: {exc}"}

    res = _attach_local_source_dates(res)
    tel = res.get("telemetry") or {}
    low_conf = bool(res.get("low_confidence") or tel.get("low_confidence"))
    hard_fail_rate = _local_hard_failure_rate(tel)
    needs_fallback = (
        not res.get("ok")
        or int(res.get("count") or 0) < 3
        or low_conf
        or hard_fail_rate >= 0.50
    )

    if needs_fallback and fallback_backend:
        fb = fallback_backend.lower().strip()
        eff_exa_key = exa_api_key if exa_api_key is not None else resolve_exa_key()
        eff_tavily_key = tavily_api_key if tavily_api_key is not None else resolve_tavily_key()
        if fb == "exa" and eff_exa_key:
            fb_res = tool_exa_search(
                query=q,
                search_type="auto",
                max_results=n,
                start_published_date=start_published_date,
                api_key=eff_exa_key,
                api_url=exa_api_url,
            )
            if fb_res.get("ok"):
                fb_res["fallback_from"] = "local"
                fb_res["fallback_backend"] = "exa"
                return fb_res
        elif fb == "tavily" and eff_tavily_key:
            fb_res = tool_tavily_search(
                query=q,
                topic="general",
                max_results=n,
                time_range=_start_date_to_tavily_time_range(start_published_date),
                api_key=eff_tavily_key,
                api_url=tavily_api_url,
            )
            if fb_res.get("ok"):
                fb_res["fallback_from"] = "local"
                fb_res["fallback_backend"] = "tavily"
                return fb_res
    return res

LOCAL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": (
                "Fetch and read the full readable text of a public HTTP/HTTPS webpage, blog postmortem, "
                "arXiv /abs/ or /html/ paper, GitHub README/raw file, or RFC. Free ($0). Use this to read "
                "primary sources in full instead of stopping at search snippets; when has_more=true, pass the "
                "returned next_offset as `offset` to read later sections/tables/appendices."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full public http:// or https:// URL to read."},
                    "max_chars": {
                        "type": "integer",
                        "description": "Max characters to return per call (default 16000, configurable up to 60000 via --fetch-max-chars).",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Optional starting character offset (default 0). Pass next_offset from a truncated response to read subsequent chunks.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": (
                "Search arXiv academic papers & preprints (free, $0). Returns titles, dates, authors, "
                "abstracts, and /abs/ + /html/ URLs you can inspect with fetch_url."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Unbiased search query for arXiv papers."},
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevance", "submittedDate"],
                        "description": "Sort order: 'relevance' (default) or 'submittedDate' (newest preprints first).",
                    },
                    "max_results": {"type": "integer", "description": "Number of papers (1-15, default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_search",
            "description": (
                "Search public GitHub repositories or issue threads (free, $0). Use kind='issues' to find "
                "real-world bugs, edge-case workarounds, and abandoned approaches."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "GitHub search query."},
                    "kind": {
                        "type": "string",
                        "enum": ["repositories", "issues"],
                        "description": "Search repositories or issues (default 'repositories').",
                    },
                    "sort": {
                        "type": "string",
                        "enum": ["best", "updated"],
                        "description": "Sort order: 'best' (relevance, default) or 'updated' (most recently updated first).",
                    },
                    "max_results": {"type": "integer", "description": "Number of results (1-15, default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hn_search",
            "description": (
                "Search Hacker News stories or practitioner comments via Algolia (free, $0). High signal for "
                "engineering postmortems, forgotten blog posts, and why teams abandoned specific tools/methods."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Unbiased search query for Hacker News."},
                    "tag": {
                        "type": "string",
                        "enum": ["story", "comment"],
                        "description": "Search 'story' submissions or 'comment' threads (default 'story').",
                    },
                    "sort_by_date": {
                        "type": "boolean",
                        "description": "If true, sort newest HN stories/comments first (default false = relevance).",
                    },
                    "max_results": {"type": "integer", "description": "Number of hits (1-15, default 8)."},
                },
                "required": ["query"],
            },
        },
    },
]


def _parse_bool_arg(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return bool(val)


def _safe_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def execute_local_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    web_search_backend: str = "tavily",
    tavily_api_key: str | None = None,
    tavily_api_url: str = DEFAULT_TAVILY_API_URL,
    exa_api_key: str | None = None,
    exa_api_url: str = DEFAULT_EXA_API_URL,
    exa_search_type: str = "auto",
    allow_local_failover: bool = True,
    allow_exa_fallback: bool = True,
    fetch_max_chars: int = DEFAULT_FETCH_MAX_CHARS,
) -> dict[str, Any]:
    """Dispatch a local client-side researcher tool call safely."""
    if not isinstance(arguments, dict):
        return {"ok": False, "error": f"Invalid arguments for {name!r}: expected JSON object."}
    if name == "web_search":
        q_str = str(arguments.get("query") or "")
        n_res = _safe_int(arguments.get("max_results"), 8)
        spd = arguments.get("start_published_date")
        if web_search_backend in {"local", "local-hybrid"}:
            fb: str | None = None
            if web_search_backend == "local-hybrid":
                eff_exa = exa_api_key if exa_api_key is not None else resolve_exa_key()
                eff_tav = tavily_api_key if tavily_api_key is not None else resolve_tavily_key()
                if allow_exa_fallback and eff_exa:
                    fb = "exa"
                elif allow_exa_fallback and eff_tav:
                    fb = "tavily"
            return tool_local_search(
                query=q_str,
                max_results=n_res,
                mode=str(arguments.get("mode") or "auto"),
                start_published_date=spd,
                fallback_backend=fb,
                exa_api_key=(exa_api_key if allow_exa_fallback else ""),
                exa_api_url=exa_api_url,
                tavily_api_key=tavily_api_key,
                tavily_api_url=tavily_api_url,
            )
        if web_search_backend in {"exa", "exa-lite"}:
            st = "lite" if web_search_backend == "exa-lite" else exa_search_type
            paid_res = tool_exa_search(
                query=q_str,
                search_type=st,
                max_results=n_res,
                start_published_date=spd,
                api_key=exa_api_key,
                api_url=exa_api_url,
            )
        else:
            paid_res = tool_tavily_search(
                query=q_str,
                topic=str(arguments.get("topic") or "general"),
                max_results=n_res,
                time_range=arguments.get("time_range"),
                api_key=tavily_api_key,
                api_url=tavily_api_url,
            )
        if (
            not paid_res.get("ok")
            and allow_local_failover
            and _is_quota_or_unavailable_error(paid_res.get("error"))
        ):
            local_res = tool_local_search(
                query=q_str,
                max_results=n_res,
                mode="auto",
                start_published_date=spd,
            )
            if local_res.get("ok"):
                local_res = dict(local_res)
                local_res["fallback_from"] = web_search_backend
                local_res["fallback_backend"] = "local"
                local_res["fallback_reason"] = str(paid_res.get("error") or "")[:160]
                return local_res
        return paid_res
    if name == "fetch_url":
        cap = max(MIN_FETCH_MAX_CHARS, min(_safe_int(fetch_max_chars, DEFAULT_FETCH_MAX_CHARS), MAX_FETCH_MAX_CHARS))
        req_max = _safe_int(arguments.get("max_chars"), min(DEFAULT_MAX_CHARS, cap))
        return tool_fetch_url(
            url=str(arguments.get("url") or ""),
            max_chars=req_max,
            offset=_safe_int(arguments.get("offset"), 0),
            max_allowed_chars=cap,
        )
    if name == "arxiv_search":
        return tool_arxiv_search(
            query=str(arguments.get("query") or ""),
            max_results=_safe_int(arguments.get("max_results"), 8),
            sort_by=str(arguments.get("sort_by") or "relevance"),
        )
    if name == "github_search":
        return tool_github_search(
            query=str(arguments.get("query") or ""),
            kind=str(arguments.get("kind") or "repositories"),
            max_results=_safe_int(arguments.get("max_results"), 8),
            sort=str(arguments.get("sort") or "best"),
        )
    if name == "hn_search":
        return tool_hn_search(
            query=str(arguments.get("query") or ""),
            tag=str(arguments.get("tag") or "story"),
            max_results=_safe_int(arguments.get("max_results"), 8),
            sort_by_date=_parse_bool_arg(arguments.get("sort_by_date", False)),
        )
    return {"ok": False, "error": f"Unknown tool: {name!r}"}
