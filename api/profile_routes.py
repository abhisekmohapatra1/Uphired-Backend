import os
import uuid
import asyncio
from pathlib import Path
from fastapi.responses import FileResponse
import aiofiles
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel, Field, ValidationError
from typing import Optional
from db.database import get_db
from db.models import User, UserProfile, utcnow
from api.auth_routes import get_current_user
from agents.resume_parser_agent import extract_resume_text, parse_resume
from config import settings
from loguru import logger

router = APIRouter(prefix="/profile", tags=["profile"])

BACKEND_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = BACKEND_DIR / "uploads" / "resumes"
os.makedirs(UPLOAD_DIR, exist_ok=True)

TEXT_FIELDS = {
    "full_name": 255, "email": 255, "phone": 50, "address": 500, "city": 100,
    "state": 100, "country": 100, "pincode": 20, "linkedin_url": 500,
    "github_url": 500, "portfolio_url": 500, "summary": 5000,
}


class WorkEntry(BaseModel):
    company: str = ""
    role: str = ""
    duration: str = ""
    description: str = ""


class EducationEntry(BaseModel):
    degree: str = ""
    institution: str = ""
    year: str | int = ""


def validated_fields(parsed: dict) -> dict:
    fields = {
        key: value.strip()[:limit]
        for key, limit in TEXT_FIELDS.items()
        if isinstance(value := parsed.get(key), str) and value.strip()
    }
    years = parsed.get("experience_years")
    if type(years) in (int, float) and 0 <= years <= 50:
        fields["experience_years"] = years
    for key in ("skills", "certifications"):
        values = parsed.get(key)
        if isinstance(values, list):
            cleaned = list(dict.fromkeys(v.strip()[:100] for v in values if isinstance(v, str) and v.strip()))[:50]
            if cleaned:
                fields[key] = cleaned
    for key, schema in (("work_history", WorkEntry), ("education", EducationEntry)):
        values = parsed.get(key)
        entries = []
        if isinstance(values, list):
            for value in values[:30]:
                try:
                    entry = schema.model_validate(value).model_dump()
                except ValidationError:
                    continue
                if any(entry.values()):
                    entries.append(entry)
        if entries:
            fields[key] = entries
    return fields


def resume_file(value: str | None) -> Path | None:
    if not value:
        return None
    path = (BACKEND_DIR / value).resolve()
    return path if path.is_relative_to(Path(UPLOAD_DIR).resolve()) and path.is_file() else None


def profile_payload(profile: UserProfile) -> dict:
    fields = {column.name: getattr(profile, column.name) for column in UserProfile.__table__.columns}
    return {**fields, "has_resume": resume_file(profile.resume_path) is not None}


def remove_resume(path: Path):
    try:
        if path.resolve().is_relative_to(Path(UPLOAD_DIR).resolve()):
            path.unlink(missing_ok=True)
    except OSError as error:
        logger.warning("Could not remove a resume file: {}", type(error).__name__)


@router.post("/upload-resume")
async def upload_resume(
    file: UploadFile = File(...),
    parse_with_ai: bool = Form(False),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Upload PDF resume → parse with LLM → save profile to DB.
    Returns the extracted profile so user can review/edit it.
    """
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")

    try:
        content = await file.read(5 * 1024 * 1024 + 1)
    finally:
        await file.close()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Resume must be 5 MB or smaller")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File must be a valid PDF")
    try:
        resume_text = await asyncio.to_thread(extract_resume_text, content, parse_with_ai)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(422, "This PDF could not be opened. Upload an unlocked, readable PDF.") from error

    parsed = {}
    message = "Resume saved. You can edit your profile below."
    if parse_with_ai:
        if not resume_text:
            message = "Resume saved. This PDF has no selectable text. Add your profile details manually."
        elif not (settings.OPENROUTER_API_KEY.strip() or settings.OPENROUTER_API_KEYS.strip()):
            message = "Resume saved. AI parsing is unavailable because no provider key is configured."
        else:
            try:
                async with asyncio.timeout(20):
                    parsed = validated_fields(await parse_resume(resume_text))
                if parsed:
                    message = "Resume saved and parsed. Review your extracted profile details."
                else:
                    message = "Resume saved. AI parsing returned no usable details. You can edit your profile below."
            except Exception as error:
                logger.warning("Resume AI parsing unavailable: {}", type(error).__name__)
                message = "Resume saved. AI parsing is temporarily unavailable. You can edit your profile below."

    pdf_path = Path(UPLOAD_DIR) / f"{current_user.id}_{uuid.uuid4().hex}.pdf"
    result = await db.execute(
        select(UserProfile).where(UserProfile.user_id == current_user.id)
    )
    profile = result.scalar_one_or_none()

    if not profile:
        profile = UserProfile(user_id=current_user.id, email=current_user.email, skills=[], work_history=[], education=[])
        db.add(profile)

    previous = resume_file(profile.resume_path)
    for field, value in parsed.items():
        setattr(profile, field, value)

    profile.resume_path = str(pdf_path)
    profile.updated_at = utcnow()
    try:
        async with aiofiles.open(pdf_path, "xb") as handle:
            await handle.write(content)
        await db.commit()
    except Exception:
        remove_resume(pdf_path)
        raise

    if previous and previous.name.startswith(f"{current_user.id}_"):
        remove_resume(previous)
    return {"message": message, "profile": parsed, "saved_profile": profile_payload(profile)}


@router.get("/resume")
async def download_resume(db: AsyncSession = Depends(get_db), current_user: User = Depends(get_current_user)):
    profile = await db.scalar(select(UserProfile).where(UserProfile.user_id == current_user.id))
    path = resume_file(profile.resume_path) if profile else None
    if path is None:
        raise HTTPException(404, "Resume not found")
    return FileResponse(path, media_type="application/pdf", filename="resume.pdf", headers={"Cache-Control": "private, no-store"})


@router.get("/me")
async def get_profile(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(UserProfile).where(UserProfile.user_id == current_user.id)
    )
    profile = result.scalar_one_or_none()
    if not profile:
        raise HTTPException(status_code=404, detail="Create a profile or upload your resume first.")
    return profile_payload(profile)


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = None
    phone: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    country: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    skills: Optional[list[str]] = Field(default=None, max_length=50)
    experience_years: Optional[float] = Field(default=None, ge=0, le=50)
    summary: Optional[str] = Field(default=None, max_length=5000)


@router.patch("/me")
async def update_profile(
    req: ProfileUpdateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(UserProfile).where(UserProfile.user_id == current_user.id)
    )
    profile = result.scalar_one_or_none()
    if not profile:
        profile = UserProfile(user_id=current_user.id, email=current_user.email, skills=[], work_history=[], education=[])
        db.add(profile)

    for field, value in req.model_dump(exclude_none=True).items():
        setattr(profile, field, value)

    profile.updated_at = utcnow()
    await db.commit()
    return {"message": "Profile updated"}
