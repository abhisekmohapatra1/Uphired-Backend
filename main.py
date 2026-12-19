from contextlib import asynccontextmanager
import asyncio
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from sqlalchemy import select

from api.routes import router, tasks
from api.websocket import ws_router
from api.auth_routes import router as auth_router
from api.profile_routes import router as profile_router
from api.application_routes import router as application_router
from db.database import init_db, AsyncSessionLocal, engine
from db.models import SearchSession
from evals.trace import init_tracing

os.makedirs("./uploads/resumes", exist_ok=True)
os.makedirs("./uploads/screenshots", exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    async with AsyncSessionLocal() as db:
        rows = (await db.scalars(select(SearchSession))).all()
        for row in rows:
            if row.payload.get("status") == "running":
                row.payload = {**row.payload, "status": "error", "error": "Server restarted during this search. Please run it again."}
        await db.commit()
    init_tracing()
    logger.info("UpHired API started")
    try:
        yield
    finally:
        pending = list(tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await engine.dispose()


app = FastAPI(title="UpHired API", version="3.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix="/api")
app.include_router(ws_router)
app.include_router(auth_router, prefix="/api")
app.include_router(profile_router, prefix="/api")
app.include_router(application_router, prefix="/api")
app.mount("/uploads/screenshots", StaticFiles(directory="./uploads/screenshots"), name="screenshots")


@app.get("/health")
async def health():
    return {"status": "ok", "version": "3.0.0"}
