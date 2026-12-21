"""Bounded public job description retrieval from supported board pages."""
import asyncio
import json
from urllib.parse import urlsplit
import httpx
from bs4 import BeautifulSoup

HOSTS = {'www.linkedin.com', 'linkedin.com', 'in.linkedin.com', 'www.indeed.com',
         'in.indeed.com', 'www.naukri.com', 'remoteok.com', 'wellfound.com',
         'www.ycombinator.com', 'www.workatastartup.com'}


def description_from_html(html):
    soup = BeautifulSoup(html, 'html.parser')
    def postings(value):
        if isinstance(value, list):
            for child in value:
                yield from postings(child)
        elif isinstance(value, dict):
            if 'JobPosting' in value.get('@type', []):
                yield value
            yield from postings(value.get('@graph', []))
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            for posting in postings(json.loads(script.string or script.get_text())):
                if posting.get('description'):
                    return BeautifulSoup(posting['description'], 'html.parser').get_text('\n', strip=True)
        except (ValueError, TypeError):
            continue
    for selector in ['.show-more-less-html__markup', '#jobDescriptionText', '.styles_JDC__dang-inner-html__h0K4t', '[itemprop="description"]']:
        node = soup.select_one(selector)
        if node:
            return node.get_text('\n', strip=True)
    return ''


def date_from_html(html):
    soup = BeautifulSoup(html, "html.parser")
    def walk(value):
        if isinstance(value, list):
            for child in value:
                yield from walk(child)
        elif isinstance(value, dict):
            if "JobPosting" in (value.get("@type") or []):
                yield value.get("datePosted")
            yield from walk(value.get("@graph", []))
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            for value in walk(json.loads(script.string or script.get_text())):
                if isinstance(value, str):
                    return value
        except (ValueError, TypeError):
            continue
    return ""


async def enrich_jobs(jobs):
    unique = list({job.get('url'): job for job in jobs}.values())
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
                            description = description_from_html(html)
                            date = date_from_html(html)
                            if date:
                                job['posted_at'] = date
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
        await asyncio.gather(*(bounded_fetch(job) for job in unique[:36] if job.get('details_status') != 'complete'))
    for job in unique:
        job.setdefault('details_status', 'partial')
    return unique
