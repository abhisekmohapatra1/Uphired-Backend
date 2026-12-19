"""Run against the local fixture backend on 8000 and built frontend on 3100."""
from pathlib import Path
import re
import uuid
import pymupdf
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://127.0.0.1:3100/auth")
    page.get_by_role("button", name="Create account", exact=True).first.click()
    page.locator('input[type="email"]').fill(f"smoke-{uuid.uuid4().hex[:8]}@example.com")
    page.locator('input[type="password"]').fill("smoke-password-123")
    page.get_by_role("button", name=re.compile("^Create account")).last.click()
    expect(page.get_by_role("heading", name="Find a role that fits you.")).to_be_visible(timeout=20000)
    page.get_by_label("Role title", exact=True).fill("Python developer")
    page.get_by_label("Your skills, separated by commas").fill("Python, React")
    page.get_by_role("button", name="Find opportunities", exact=True).click()
    expect(page.get_by_role("heading", name="Search complete", exact=True)).to_be_visible(timeout=30000)
    expect(page.get_by_role("heading", name="Python Developer", exact=True)).to_be_visible()
    page.get_by_role("button", name="Save job", exact=True).first.click()
    expect(page.get_by_role("button", name="Saved to workspace")).to_be_visible()
    page.get_by_role("link", name="Workspace", exact=True).click()
    expect(page.get_by_role("heading", name="Application workspace")).to_be_visible()
    expect(page.get_by_label("Stage", exact=True)).to_be_visible(timeout=15000)
    page.get_by_label("Stage", exact=True).select_option("interview")
    page.get_by_label("Private notes").fill("Prepare API design examples")
    page.get_by_label("Follow-up date").fill("2026-12-21")
    page.get_by_role("button", name="Save changes").click()
    expect(page.get_by_role("button", name="Save changes")).to_be_disabled()
    page.reload()
    expect(page.get_by_label("Private notes")).to_have_value("Prepare API design examples")
    page.get_by_role("button", name="Activity", exact=True).click()
    expect(page.get_by_text("Stage changed from saved to interview", exact=False)).to_be_visible()
    with page.expect_download() as download:
        page.get_by_role("button", name="Export CSV").click()
    assert download.value.suggested_filename == "uphired-applications.csv"
    artifact_dir = Path(__file__).resolve().parents[2] / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    page.screenshot(path=str(artifact_dir / "workspace-desktop.png"), full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.screenshot(path=str(artifact_dir / "workspace-mobile.png"), full_page=True)
    page.get_by_role("link", name="Profile", exact=True).click()
    page.get_by_role("button", name="Create a profile manually").click()
    page.get_by_label("Full name", exact=True).fill("Portfolio Tester")
    page.get_by_label("Skills (comma separated)").fill("Rust, Python")
    page.get_by_role("button", name="Save changes", exact=True).click()
    expect(page.get_by_text("Profile saved", exact=False)).to_be_visible()
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Portfolio Tester - Python and Rust")
        resume_pdf = document.tobytes()
    resume_input = page.get_by_label("Resume PDF")
    resume_input.set_input_files({"name": "resume.PDF", "mimeType": "application/pdf", "buffer": resume_pdf})
    expect(page.get_by_text("Resume uploaded", exact=True)).to_be_visible()
    with page.expect_download() as resume_download:
        page.get_by_role("button", name="Download PDF").click()
    assert resume_download.value.path().read_bytes() == resume_pdf
    resume_input.set_input_files({"name": "bad.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\ncorrupt"})
    expect(page.get_by_role("status")).to_contain_text("This PDF could not be opened")
    expect(page.get_by_role("button", name="Download PDF")).to_be_visible()
    page.get_by_role("link", name="Search", exact=True).click()
    page.get_by_role("button", name="Use skills and experience from my profile").click()
    expect(page.get_by_label("Your skills, separated by commas")).to_have_value("Rust, Python")
    page.get_by_label("Role title", exact=True).fill("Rust developer")
    page.get_by_role("button", name="linkedin", exact=True).click()
    page.get_by_role("button", name="indeed", exact=True).click()
    page.get_by_role("button", name="Find opportunities", exact=True).click()
    expect(page.get_by_role("heading", name="Your review is needed")).to_be_visible(timeout=30000)
    page.get_by_role("button", name='Approve “Rust engineer”').click()
    expect(page.get_by_role("heading", name="Rust Engineer", exact=True)).to_be_visible(timeout=30000)
    page.evaluate("window.scrollTo(0, 0)")
    page.screenshot(path=str(artifact_dir / "search-mobile.png"), full_page=True)
    assert not errors, errors
    browser.close()
    print("PASS: registration, search, workspace, CSV, mobile layout, profile reuse, PDF upload/download, corrupt PDF rejection, and human approval")
