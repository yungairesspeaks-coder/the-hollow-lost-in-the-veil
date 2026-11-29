import os, json, sqlite3, time
from pathlib import Path
from typing import Optional
import httpx
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DATABASE_PATH", str(APP_DIR / "tasks.sqlite3")))
AGNES_BASE_URL = os.getenv("AGNES_BASE_URL", "https://apihub.agnes-ai.com").rstrip("/")
AGNES_API_KEY = os.getenv("AGNES_API_KEY", "")
CHATGPT_ACTION_API_KEY = os.getenv("CHATGPT_ACTION_API_KEY", "")
MODEL = os.getenv("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash")
SCENES_PATH = APP_DIR.parent / "trailer" / "scenes.json"

app = FastAPI(title="THE HOLLOW Trailer API", version="1.0.0",
              description="Secure Agnes video-generation bridge for THE HOLLOW: LOST IN THE VEIL.")

def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS tasks (
            video_id TEXT PRIMARY KEY, scene_id TEXT NOT NULL, title TEXT NOT NULL,
            model_name TEXT NOT NULL, created_at INTEGER NOT NULL, raw_json TEXT
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS scene_submissions (
            scene_id TEXT PRIMARY KEY, state TEXT NOT NULL, video_id TEXT,
            error TEXT, updated_at INTEGER NOT NULL
        )""")
init_db()

def require_action_key(x_integration_key: Optional[str] = Header(default=None)):
    if not CHATGPT_ACTION_API_KEY:
        raise HTTPException(503, "Server setup incomplete: CHATGPT_ACTION_API_KEY is not configured.")
    if not x_integration_key or x_integration_key != CHATGPT_ACTION_API_KEY:
        raise HTTPException(401, "Invalid integration credential.")
    return True

def get_scenes():
    return json.loads(SCENES_PATH.read_text(encoding="utf-8"))

def find_scene(scene_id: str):
    for scene in get_scenes():
        if scene["scene_id"] == scene_id:
            return scene
    raise HTTPException(404, "Unknown scene_id.")

class GenerateRequest(BaseModel):
    prompt_override: Optional[str] = Field(default=None, max_length=4000)
    seconds: int = Field(default=8, ge=4, le=12)
    model: Optional[str] = None


async def submit_scene_once(scene, model):
    """Submit one scene and persist its provider task ID; do not resubmit accepted scenes."""
    scene_id = scene["scene_id"]
    with db() as con:
        existing = con.execute("SELECT * FROM scene_submissions WHERE scene_id=?", (scene_id,)).fetchone()
        if existing and existing["state"] == "accepted":
            return {"scene_id": scene_id, "title": scene["title"], "video_id": existing["video_id"], "status": "already_submitted"}
        if existing and existing["state"] == "submitting":
            raise HTTPException(409, f"Scene {scene_id} is already being submitted; refusing a duplicate.")
        con.execute("INSERT OR REPLACE INTO scene_submissions(scene_id,state,video_id,error,updated_at) VALUES (?,?,?,?,?)",
                    (scene_id, "submitting", None, None, int(time.time())))
    payload = {"model": model, "prompt": scene["prompt"], "mode": "text",
               "seconds": str(scene.get("seconds", 8)),
               "size": scene.get("size", "720P"), "aspect_ratio": "16:9"}
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(f"{AGNES_BASE_URL}/v1/videos",
                headers={"Authorization": f"Bearer {AGNES_API_KEY}", "Content-Type": "application/json"},
                json=payload)
        if response.status_code >= 400:
            detail = f"Agnes HTTP {response.status_code}: {response.text[:900]}"
            with db() as con:
                con.execute("UPDATE scene_submissions SET state='failed',error=?,updated_at=? WHERE scene_id=?",
                            (detail, int(time.time()), scene_id))
            raise HTTPException(response.status_code if response.status_code in (400,401,403,404,429,503) else 502,
                                {"scene_id": scene_id, "message": "Agnes rejected this scene.", "details": detail})
        data = response.json()
        video_id = data.get("video_id") or data.get("id") or data.get("task_id")
        if not video_id:
            raise ValueError("Agnes response did not include a video_id/task_id.")
        with db() as con:
            con.execute("INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?,?)",
                        (str(video_id), scene_id, scene["title"], model, int(time.time()), json.dumps(data)))
            con.execute("UPDATE scene_submissions SET state='accepted',video_id=?,error=NULL,updated_at=? WHERE scene_id=?",
                        (str(video_id), int(time.time()), scene_id))
        return {"scene_id": scene_id, "title": scene["title"], "video_id": str(video_id),
                "model_name": model, "status": data.get("status", "queued")}
    except HTTPException:
        raise
    except Exception as exc:
        with db() as con:
            con.execute("UPDATE scene_submissions SET state='failed',error=?,updated_at=? WHERE scene_id=?",
                        (str(exc)[:900], int(time.time()), scene_id))
        raise HTTPException(502, {"scene_id": scene_id, "message": "Scene submission failed.", "details": str(exc)[:900]})


@app.post("/v1/trailer/submit-all", dependencies=[Depends(require_action_key)])
async def submit_all_scenes():
    if not AGNES_API_KEY:
        raise HTTPException(503, "AGNES_API_KEY is not configured on the server.")
    model = MODEL
    if model not in ("agnes-video-2.5-flash", "agnes-video-2.5"):
        raise HTTPException(400, "Unsupported Agnes model.")
    if model == "agnes-video-2.5" and os.getenv("ALLOW_PAID_AGNES_MODEL", "false").lower() != "true":
        raise HTTPException(403, "Paid Agnes model disabled. Review pricing before enabling.")
    scenes = get_scenes()
    if len(scenes) != 15:
        raise HTTPException(500, f"Expected exactly 15 trailer scenes; found {len(scenes)}.")
    accepted = []
    for scene in scenes:
        result = await submit_scene_once(scene, model)
        accepted.append(result)
    return {"project": "THE HOLLOW: LOST IN THE VEIL", "submitted_count": len(accepted),
            "target_count": 15, "model_name": model, "tasks": accepted,
            "message": "All 15 scene requests were accepted or were already submitted. Poll each video_id for completion."}


@app.get("/v1/trailer/submissions", dependencies=[Depends(require_action_key)])
def list_submissions():
    with db() as con:
        rows = con.execute("SELECT scene_id,state,video_id,error,updated_at FROM scene_submissions ORDER BY scene_id").fetchall()
    return {"submission_count": len(rows), "submissions": [dict(row) for row in rows]}

@app.get("/health")
def health():
    return {"ok": True, "service": "the-hollow-agnes-bridge", "agnes_key_configured": bool(AGNES_API_KEY)}

@app.get("/v1/trailer/scenes", dependencies=[Depends(require_action_key)])
def list_scenes():
    scenes = get_scenes()
    return {"project": "THE HOLLOW: LOST IN THE VEIL", "production": "YUNG AIRES PRODUCTIONS",
            "target_duration_seconds": 120, "scene_count": len(scenes),
            "scenes": [{k:v for k,v in s.items() if k != "prompt"} | {"prompt_preview": s["prompt"][:180]} for s in scenes]}

@app.post("/v1/trailer/scenes/{scene_id}/generate", dependencies=[Depends(require_action_key)])
async def generate_scene(scene_id: str, request: GenerateRequest):
    if not AGNES_API_KEY:
        raise HTTPException(503, "AGNES_API_KEY is not configured on the server.")
    scene = find_scene(scene_id)
    model = request.model or MODEL
    if model not in ("agnes-video-2.5-flash", "agnes-video-2.5"):
        raise HTTPException(400, "Unsupported Agnes model.")
    if model == "agnes-video-2.5" and os.getenv("ALLOW_PAID_AGNES_MODEL", "false").lower() != "true":
        raise HTTPException(403, "Paid Agnes model disabled. Review pricing before enabling.")
    payload = {"model": model, "prompt": request.prompt_override or scene["prompt"],
               "mode": "text", "seconds": str(request.seconds),
               "size": "720P" if model.endswith("-flash") else os.getenv("AGNES_VIDEO_SIZE", "720P"),
               "aspect_ratio": "16:9"}
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(f"{AGNES_BASE_URL}/v1/videos",
            headers={"Authorization": f"Bearer {AGNES_API_KEY}", "Content-Type": "application/json"},
            json=payload)
    if response.status_code >= 400:
        raise HTTPException(response.status_code if response.status_code in (400,401,403,404,429,503) else 502,
            {"message":"Agnes rejected the generation request.", "provider_status":response.status_code,
             "details":response.text[:1200]})
    data = response.json()
    video_id = data.get("video_id") or data.get("id") or data.get("task_id")
    if not video_id:
        raise HTTPException(502, "Agnes response did not include a video_id/task_id.")
    with db() as con:
        con.execute("INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?,?)",
            (str(video_id), scene_id, scene["title"], model, int(time.time()), json.dumps(data)))
    return {"scene_id":scene_id, "title":scene["title"], "video_id":str(video_id),
            "model_name":model, "status":data.get("status","queued"),
            "note":"Generation is asynchronous. Poll the task endpoint for completion."}

@app.get("/v1/trailer/tasks/{video_id}", dependencies=[Depends(require_action_key)])
async def task_status(video_id: str):
    with db() as con:
        row = con.execute("SELECT * FROM tasks WHERE video_id=?", (video_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown video_id for this integration.")
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.get(f"{AGNES_BASE_URL}/agnesapi",
            params={"video_id":video_id, "model_name":row["model_name"]},
            headers={"Authorization": f"Bearer {AGNES_API_KEY}"})
    if response.status_code >= 400:
        raise HTTPException(response.status_code if response.status_code in (400,401,403,404,429,503) else 502,
            {"message":"Could not retrieve Agnes task status.", "provider_status":response.status_code,
             "details":response.text[:1000]})
    data = response.json()
    status = data.get("status") or data.get("data",{}).get("status") or "unknown"
    metadata = data.get("metadata") or data.get("data",{}).get("metadata") or {}
    url = metadata.get("url") or data.get("url") or data.get("data",{}).get("url")
    return {"video_id":video_id, "scene_id":row["scene_id"], "title":row["title"],
            "model_name":row["model_name"], "status":status, "video_url":url,
            "provider_response":data}
