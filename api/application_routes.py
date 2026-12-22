"""User-owned application tracking; updates use optimistic concurrency control."""
import csv
import io
from datetime import date, datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth_routes import get_current_user
from db.database import get_db
from db.models import Application, ApplicationEvent, User, utcnow
from agents.matching import canonical_url

router = APIRouter(prefix="/applications", tags=["applications"])
Stage = Literal["saved", "applied", "interview", "offer", "rejected", "withdrawn"]
STAGES = ("saved", "applied", "interview", "offer", "rejected", "withdrawn")


class ApplicationCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: str = Field(min_length=1, max_length=255)
    company: str = Field(min_length=1, max_length=255)
    url: HttpUrl = Field(max_length=2000)
    location: str = Field(default="", max_length=255)
    source: str = Field(default="", max_length=100)
    status: Stage = "saved"
    notes: str = Field(default="", max_length=10000)
    follow_up: date | None = None


class ApplicationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1)
    status: Stage | None = None
    notes: str | None = Field(default=None, max_length=10000)
    follow_up: date | None = None

    @field_validator("status", "notes")
    @classmethod
    def non_null(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")
        return value


def serialize(item):
    return {column.name: getattr(item, column.name) for column in Application.__table__.columns if column.name != "user_id"}


def visible_applications(user_id):
    return (Application.user_id == user_id, Application.url.is_not(None))


async def owned(db, user_id, application_id):
    item = await db.scalar(select(Application).where(Application.id == application_id, *visible_applications(user_id)))
    if item is None:
        raise HTTPException(404, "Application not found")
    return item


@router.post("", status_code=201)
async def create_application(req: ApplicationCreate, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    values = req.model_dump()
    values["url"] = canonical_url(str(req.url))
    if not values["url"]:
        raise HTTPException(422, "Use a public HTTP or HTTPS listing URL without credentials")
    item = Application(user_id=user.id, **values)
    db.add(item)
    try:
        await db.flush()
        db.add(ApplicationEvent(application_id=item.id, message=f"Added to workspace as {item.status}"))
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, "This job is already in your workspace")
    return serialize(item)


@router.get("")
async def list_applications(status: Stage | None = None, q: str = Query(default="", max_length=200),
                            overdue: bool = False, offset: int = Query(default=0, ge=0),
                            limit: int = Query(default=20, ge=1, le=100),
                            db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    filters = list(visible_applications(user.id))
    if status:
        filters.append(Application.status == status)
    if q.strip():
        filters.append(or_(Application.title.icontains(q.strip(), autoescape=True), Application.company.icontains(q.strip(), autoescape=True)))
    if overdue:
        filters.extend([Application.follow_up <= date.today(), Application.status.in_(["saved", "applied", "interview"])])
    total = await db.scalar(select(func.count()).select_from(Application).where(*filters))
    items = (await db.scalars(select(Application).where(*filters).order_by(Application.updated_at.desc(), Application.id.desc()).offset(offset).limit(limit))).all()
    return {"items": [serialize(item) for item in items], "total": total}


@router.get("/summary")
async def summary(db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    rows = (await db.execute(select(Application.status, func.count()).where(*visible_applications(user.id)).group_by(Application.status))).all()
    counts = {stage: 0 for stage in STAGES}
    counts.update(dict(rows))
    due = await db.scalar(select(func.count()).select_from(Application).where(*visible_applications(user.id), Application.follow_up <= date.today(), Application.status.in_(["saved", "applied", "interview"])))
    return {"counts": counts, "total": sum(counts.values()), "follow_ups_due": due}


@router.get("/export")
async def export(include_notes: bool = False, status: Stage | None = None, q: str = Query(default="", max_length=200), overdue: bool = False,
                 db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    filters = list(visible_applications(user.id))
    if status:
        filters.append(Application.status == status)
    if q.strip():
        filters.append(or_(Application.title.icontains(q.strip(), autoescape=True), Application.company.icontains(q.strip(), autoescape=True)))
    if overdue:
        filters.extend([Application.follow_up <= date.today(), Application.status.in_(["saved", "applied", "interview"])])
    items = (await db.scalars(select(Application).where(*filters).order_by(Application.id))).all()
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    fields = ["title", "company", "url", "location", "status", "notes", "follow_up", "created_at", "updated_at", "source"]
    if not include_notes:
        fields.remove("notes")
    writer.writerow(fields)
    for item in items:
        row = []
        for field in fields:
            value = str(getattr(item, field) or "")
            # Prevent spreadsheet applications from interpreting user text as formulas.
            row.append("'" + value if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")) else value)
        writer.writerow(row)
    return Response("\ufeff" + output.getvalue(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="uphired-applications.csv"'})


@router.get("/{application_id}/events")
async def events(application_id: int, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    await owned(db, user.id, application_id)
    rows = (await db.scalars(select(ApplicationEvent).where(ApplicationEvent.application_id == application_id).order_by(ApplicationEvent.id.desc()))).all()
    return [{"id": row.id, "message": row.message, "created_at": row.created_at} for row in rows]


@router.patch("/{application_id}")
async def edit(application_id: int, req: ApplicationUpdate, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    item = await owned(db, user.id, application_id)
    changes = req.model_dump(exclude_unset=True, exclude={"version"})
    changes = {key: value for key, value in changes.items() if getattr(item, key) != value}
    if item.version != req.version:
        raise HTTPException(409, "This application changed. Refresh and try again.")
    if not changes:
        return serialize(item)
    message = f"Stage changed from {item.status} to {changes['status']}" if "status" in changes else "Updated application details"
    result = await db.execute(update(Application).where(Application.id == item.id, Application.user_id == user.id, Application.version == req.version).values(**changes, version=req.version + 1, updated_at=utcnow()).execution_options(synchronize_session=False))
    if result.rowcount != 1:
        await db.rollback()
        raise HTTPException(409, "This application changed. Refresh and try again.")
    db.add(ApplicationEvent(application_id=item.id, message=message))
    await db.commit()
    await db.refresh(item)
    return serialize(item)


@router.delete("/{application_id}", status_code=204)
async def remove(application_id: int, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    item = await owned(db, user.id, application_id)
    await db.execute(delete(ApplicationEvent).where(ApplicationEvent.application_id == item.id))
    await db.delete(item)
    await db.commit()
    return Response(status_code=204)
