"""Optional authenticated WebSocket transport; first message contains a bearer token."""
import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from api.auth_routes import get_current_user
from api.routes import owned_run
from db.database import AsyncSessionLocal

ws_router = APIRouter()


@ws_router.websocket("/ws/execution/{workflow_id}")
async def execution_ws(websocket: WebSocket, workflow_id: str):
    await websocket.accept()
    try:
        credentials = await asyncio.wait_for(websocket.receive_json(), timeout=5)
        async with AsyncSessionLocal() as db:
            user = await get_current_user(token=credentials.get("token", ""), db=db)
            user_id = user.id
        last_count = 0
        while True:
            async with AsyncSessionLocal() as db:
                row = await owned_run(workflow_id, user_id, db)
                payload = row.payload
            logs = payload.get("logs", [])
            for message in logs[last_count:]:
                await websocket.send_json({"type": "log", "message": message})
            last_count = len(logs)
            if payload["status"] != "running":
                await websocket.send_json({"type": "complete", **{k: v for k, v in payload.items() if k not in {"user_id", "_review"}}})
                break
            await asyncio.sleep(1)
    except (HTTPException, TimeoutError, ValueError, AttributeError):
        await websocket.close(code=1008)
    except WebSocketDisconnect:
        return
    else:
        await websocket.close()
