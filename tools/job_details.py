"""Bounded public job description retrieval from supported board pages."""
import asyncio
import json
from urllib.parse import urlsplit
import httpx
from bs4 import BeautifulSoup
from agents.requirements import plain_text

HOSTS = {'www.linkedin.com', 'linkedin.com', 'in.linkedin.com', 'www.indeed.com',
         'in.indeed.com', 'www.naukri.com', 'remoteok.com', 'wellfound.com',
         'www.ycombinator.com', 'www.workatastartup.com'}


def posting_details(html):
    soup = BeautifulSoup(html, 'html.parser')
    fields = {}
    def postings(value):
        if isinstance(value, list):
            for child in value:
                yield from postings(child)
        elif isinstance(value, dict):
            if 'JobPosting' in (value.get('@type') or []):
                yield value
            yield from postings(value.get('@graph', []))
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            for posting in postings(json.loads(script.string or script.get_text())):
                for key, name in (("datePosted", "posted_at"), ("validThrough", "valid_through")):
                    if isinstance(posting.get(key), str):
                        fields[name] = posting[key]
                if isinstance(posting.get("description"), str) and posting["description"]:
                    fields["description"] = plain_text(posting["description"])
                    return fields
        except (ValueError, TypeError):
            continue
    for selector in ['.show-more-less-html__markup', '#jobDescriptionText', '.styles_JDC__dang-inner-html__h0K4t', '[itemprop="description"]']:
        node = soup.select_one(selector)
        if node:
            fields["description"] = plain_text(str(node))
            break
    return fields


def description_from_html(html):
    return posting_details(html).get("description", "")


def date_from_html(html):
    return posting_details(html).get("posted_at", "")


def merge_listings(jobs):
    from agents.matching import canonical_url
    merged = {}
    for job in jobs:
        key = canonical_url(job.get("url", ""))
        if not key:
            continue
        current = merged.setdefault(key, {})
        if current.get("details_status") == "complete" and job.get("details_status") != "complete":
            job = {**job, **current}
        current.update({k: v for k, v in job.items() if v})
    return list(merged.values())


def pending_details(jobs, limit=36):
    """Share the retrieval budget across boards, skipping complete records."""
    from collections import deque
    queues = {}
    for job in jobs:
        if job.get("details_status") != "complete":
            queues.setdefault(job.get("source"), deque()).append(job)
    pending = []
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                pending.append(queue.popleft())
                if len(pending) == limit:
                    return pending
    return pending


async def enrich_jobs(jobs):
    unique = merge_listings(jobs)
    semaphore = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
        async def fetch(job):
            async with semaphore, asyncio.timeout(10):
                job.setdefault('details_status', 'unavailable')
                try:
                    url = job.get('url', '')
                    for _ in range(4):
                        parsed = urlsplit(url)
                        if parsed.scheme != 'https' or parsed.hostname not in HOSTS or parsed.port not in (None, 443) or parsed.username:
                            return
                        async with client.stream('GET', url) as response:
                            if response.is_redirect:
                                from urllib.parse import urljoin
                                url = urljoin(url, response.headers.get('location', ''))
                                continue
                            response.raise_for_status()
                            chunks = bytearray()
                            async for chunk in response.aiter_bytes():
                                chunks.extend(chunk)
                                if len(chunks) > 2000000:
                                    return
                            html = chunks.decode('utf8', errors='replace')
                            fields = posting_details(html)
                            description = fields.pop("description", "")
                            job.update(fields)
                            if description:
                                job.update(description=description[:60000], details_status='complete' if len(description) <= 60000 else 'partial')
                            return
                except (httpx.HTTPError, ValueError):
                    return
        async def bounded_fetch(job):
            try:
                await fetch(job)
            except TimeoutError:
                job.setdefault('details_status', 'unavailable')
        await asyncio.gather(*(bounded_fetch(job) for job in pending_details(unique)))
    for job in unique:
        job.setdefault('details_status', 'partial')
    return unique
