"""Opt-in, read-only source smoke check. Not part of the offline test suite."""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.browser_tools import BrowserTools


async def run():
    async with BrowserTools() as browser:
        for name in ["remoteok", "linkedin"]:
            try:
                jobs = await asyncio.wait_for(getattr(browser, "search_" + name)("Python developer"), timeout=55)
                print(f"{name}: {len(jobs)} listings returned", flush=True)
            except Exception as error:
                print(f"{name}: {type(error).__name__}", flush=True)


if __name__ == "__main__":
    asyncio.run(run())
