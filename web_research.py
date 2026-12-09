"""Safe, polite company-website reader. Public pages only; blocks private/internal addresses."""
import ipaddress, re, socket
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

UA = "CareerProjectAdvisorBot/1.0 (student project; reads public pages only)"
TIMEOUT = 8
MAX_BYTES = 600_000
PAGE_CHARS = 3500
TOTAL_CHARS = 9000
LINK_KEYWORDS = ["about", "who-we-are", "company", "what-we-do", "product", "solution",
                 "service", "platform", "technology", "career"]


def normalize_url(u):
    u = (u or "").strip()
    if not u:
        return ""
    if not re.match(r"^https?://", u, re.I):
        u = "https://" + u
    return u


def is_public_host(host):
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified):
            return False
    return True


def check_url(url):
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return "That does not look like a valid website address"
    if p.port not in (None, 80, 443):
        return "Only standard web ports are allowed"
    if not is_public_host(p.hostname):
        return "That address is not a public website"
    return None


def safe_get(url, max_redirects=3):
    for _ in range(max_redirects + 1):
        err = check_url(url)
        if err:
            raise ValueError(err)
        r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT,
                         allow_redirects=False, stream=True)
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("Location")
            r.close()
            if not loc:
                raise ValueError("The website sent a bad redirect")
            url = urljoin(url, loc)
            continue
        if r.status_code >= 400:
            r.close()
            raise ValueError(f"The website returned error {r.status_code}")
        if "html" not in r.headers.get("Content-Type", "").lower():
            r.close()
            raise ValueError("That address is not a normal web page")
        data = b""
        for chunk in r.iter_content(65536):
            data += chunk
            if len(data) > MAX_BYTES:
                break
        r.close()
        return url, data.decode(r.encoding or "utf-8", errors="replace")
    raise ValueError("Too many redirects")


def allowed_by_robots(base_url, target_url):
    try:
        p = urlparse(base_url)
        _, txt = safe_get(f"{p.scheme}://{p.netloc}/robots.txt")
        rp = RobotFileParser()
        rp.parse(txt.splitlines())
        return rp.can_fetch(UA, target_url)
    except Exception:
        return True


def extract_text(html, limit=PAGE_CHARS):
    soup = BeautifulSoup(html, "html.parser")
    parts = []
    if soup.title and soup.title.string:
        parts.append("Title: " + soup.title.string.strip())
    for meta in soup.find_all("meta"):
        if (meta.get("name") or meta.get("property") or "").lower() in ("description", "og:description"):
            if meta.get("content"):
                parts.append("Description: " + meta["content"].strip())
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form", "iframe"]):
        tag.decompose()
    seen = set()
    for el in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        t = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if el.name in ("p", "li") and len(t) < 30:
            continue
        if len(t) < 4 or t in seen:
            continue
        seen.add(t)
        parts.append(t)
    return "\n".join(parts)[:limit]


def pick_links(html, base_url, max_links=3):
    soup = BeautifulSoup(html, "html.parser")
    host = (urlparse(base_url).hostname or "").replace("www.", "")
    found = {}
    for a in soup.find_all("a", href=True):
        url = urldefrag(urljoin(base_url, a["href"]))[0]
        p = urlparse(url)
        if p.scheme not in ("http", "https") or (p.hostname or "").replace("www.", "") != host:
            continue
        hay = (p.path + " " + a.get_text(" ", strip=True)).lower()
        for rank, kw in enumerate(LINK_KEYWORDS):
            if kw in hay:
                if url not in found or rank < found[url]:
                    found[url] = rank
                break
    ordered = sorted(found, key=lambda u: found[u])
    return [u for u in ordered if u.rstrip("/") != base_url.rstrip("/")][:max_links]


def research_company(url):
    """Returns {"text", "pages", "error"}. Never raises."""
    out = {"text": "", "pages": [], "error": None}
    url = normalize_url(url)
    if not url:
        return out
    try:
        final_url, html = safe_get(url)
        if not allowed_by_robots(final_url, final_url):
            out["error"] = "The website asks automated tools not to read it"
            return out
        chunks = [f"PAGE: {final_url}\n{extract_text(html)}"]
        out["pages"].append(final_url)
        for link in pick_links(html, final_url):
            if sum(len(c) for c in chunks) > TOTAL_CHARS:
                break
            try:
                if not allowed_by_robots(final_url, link):
                    continue
                real, page_html = safe_get(link)
                chunks.append(f"PAGE: {real}\n{extract_text(page_html)}")
                out["pages"].append(real)
            except Exception:
                continue
        out["text"] = "\n\n".join(chunks)[:TOTAL_CHARS]
        if len(re.sub(r"PAGE:.*|Title:.*", "", out["text"]).strip()) < 300:
            out["error"] = "The website shows very little readable text (it may load content with JavaScript)"
    except Exception as e:
        out["error"] = str(e)[:200]
    return out
