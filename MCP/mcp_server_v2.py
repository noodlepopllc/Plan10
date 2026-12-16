"""DIRECTOR_MMH3 MCP server — hardened.

Fixes, each tagged `# FIX n` below:
  1. generate_video blocked through asset generation, then timed out at the transport
     limit while the render kept running -> async job queue + job_status tool.
  2. Every exception printed "check your syntax", including CUDA OOM -> classified errors.
  3. Requested width/height reported even when WanGP negotiated a different encode ->
     post-render probe reports ACTUAL dimensions and flags drift.
  4. Seed never reached the renderer -> plumbed through when supported.
  5. compile_script always tried to generate assets (meta-tensor crash) -> pure-compile mode.
  6. Unused `item`/`bg` plates were still attached as reference images (audio was filtered by
     usage, images were not) -> filtered to referenced labels.
  7. Two concurrent calls raced on one GPU -> single-worker queue.
  8. use_api=False loaded the 20B model inside the MCP process (this is what killed the
     server during OOM) -> refused unless explicitly allowed.
"""
import os
from plan10.lib.config import load_environ
load_environ()

import json
import sqlite3
import re
import time
import uuid
import inspect
import threading
import subprocess
from pathlib import Path
from functools import partial
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from mcp.server.mcpserver import MCPServer
mcp = MCPServer("DirectorMMH3")

# ---------------------------------------------------------------- job registry
JOBS_FILE = Path(os.environ.get("DIRECTOR_JOBS_FILE",
                                str(Path(__file__).resolve().with_name(".director_jobs.json"))))
MAX_HISTORY = 50
_LOCK = threading.Lock()
_QUEUE = ThreadPoolExecutor(max_workers=1)   # FIX 7: one GPU, one worker
_JOBS: dict = {}


# ------------------------------------------------------------------ FIX 6: SQLite ledger
# Why this replaced the JSON file. The old pair was
#     _load_jobs(): _JOBS = json.loads(JOBS_FILE.read_text())   # except Exception: _JOBS = {}
#     _save_jobs(): JOBS_FILE.write_text(...)                    # except Exception: pass
# write_text truncates before writing, so a kill or execv landing mid-write left a half-written file,
# and the bare except turned that into "no jobs have ever existed" - history vanished silently, which is
# exactly what we kept seeing across restarts. SQLite gives an atomic commit, lets several processes
# share one ledger, and turns the job list into an actual queue that survives the process owning it.
# _JOBS stays as the in-process cache so every existing tool keeps working untouched.
DB_FILE = Path(os.environ.get("DIRECTOR_JOBS_DB",
               str(Path(__file__).resolve().with_name(".director_jobs.db"))))
_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, jid TEXT UNIQUE NOT NULL, kind TEXT,
  state TEXT NOT NULL, phase TEXT, script TEXT, output_dir TEXT, params TEXT,
  priority INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0, max_attempts INTEGER DEFAULT 2,
  error TEXT, created REAL, started REAL, finished REAL, updated REAL);
CREATE INDEX IF NOT EXISTS jobs_claim ON jobs(state, priority DESC, id);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, jid TEXT, ts REAL, note TEXT);
"""


def _db():
    # Short-lived connections only: a long-lived handle would be inherited across the execv in
    # server_restart and land in a process with no business owning it.
    con = sqlite3.connect(str(DB_FILE), timeout=30.0)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def _load_jobs() -> None:
    global _JOBS
    con = _db()
    con.executescript(_SCHEMA)
    # FIX 8e: asking a question must not change the answer. The crash sweep below requeues survivors - correct
    # once, in the process that owns the GPU, wrong in every short-lived helper, where it resurrected rows
    # another process had just cancelled or parked. Clients load the ledger read-only and stop there.
    if os.environ.get("DIRECTOR_ROLE", "server").lower() == "client":
        _JOBS = {r[0]: json.loads(r[1]) for r in con.execute(
            "SELECT jid, params FROM jobs ORDER BY id DESC LIMIT ?", (MAX_HISTORY,))}
        con.close()
        return
    if JOBS_FILE.exists():
        # No migration. The JSON ledger predates scripts being stored per job, so those 50 rows could
        # never be resumed or re-inspected - keeping them would only fill the new queue with phantom
        # work. They are archived out of the way rather than deleted outright.
        try:
            JOBS_FILE.rename(JOBS_FILE.with_name("director_jobs.pre_sqlite.json"))
        except Exception:
            pass
    # A row claiming to be running when nothing owns it is a crash survivor, not a live render.
    # A render killed halfway through is not a failed render, so it gets its remaining budget back and
    # resumes; one that has already burned max_attempts parks as abandoned instead of looping forever.
    con.execute("UPDATE jobs SET state='queued', phase='resumed after restart' "
                "WHERE state='running' AND attempts < max_attempts")
    con.execute("UPDATE jobs SET state='abandoned', phase='gave up after restart' "
                "WHERE state='running'")
    # FIX 8: a row whose params carry no script text can never be rendered by anything. Requeueing one hands
    # the single-worker lock to a zombie that dies the instant it is claimed, and every real job behind it
    # waits forever - which is how a 45-job batch sat at queued=45, running=0 with a beating daemon.
    # Park those before anything can claim them, instead of finding out nine minutes later.
    for _jid, _pj in con.execute("SELECT jid, params FROM jobs WHERE state IN ('running','queued')").fetchall():
        if not (json.loads(_pj or "{}").get("script") or "").strip():
            con.execute("UPDATE jobs SET state='abandoned', phase='no script in params', "
                        "error='row carries no script text; nothing can render it' WHERE jid=?", (_jid,))
    con.commit()
    _JOBS = {r[0]: json.loads(r[1]) for r in con.execute(
        "SELECT jid, params FROM jobs ORDER BY id DESC LIMIT ?", (MAX_HISTORY,))}
    for jid, row in _JOBS.items():
        row.setdefault("job_id", jid)
    con.close()


def _save_jobs() -> None:
    con = _db()
    now = time.time()
    for jid, j in list(_JOBS.items())[-MAX_HISTORY:]:
        con.execute("""INSERT INTO jobs(jid,kind,state,phase,params,created,updated)
                       VALUES(?,?,?,?,?,?,?)
                       ON CONFLICT(jid) DO UPDATE SET kind=excluded.kind, state=excluded.state,
                         phase=excluded.phase, params=excluded.params, updated=excluded.updated""",
                    (jid, j.get("kind"), j.get("state"), j.get("phase"), json.dumps(j),
                     j.get("created", now), now))
    con.commit()
    con.close()


def _row_params(jid: str, con=None) -> dict:
    """The stored payload for one row, or {} if the ledger has never seen this jid."""
    own = con is None
    try:
        if own:
            con = _db()
        r = con.execute("SELECT params FROM jobs WHERE jid=?", (jid,)).fetchone()
        return json.loads(r[0] or "{}") if r and r[0] else {}
    except Exception:
        return {}
    finally:
        if own and con is not None:
            con.close()


def _persist(jid: str) -> None:
    """FIX 8e: write exactly ONE row. _save_jobs() upserts the whole in-process cache, so any second process
    holding the module open flushed its stale snapshot over committed state - cancellations reverted, parked
    zombies came back, and a 45-job batch ended up with 22 duplicate rows. Row-scoped writes cannot do that.

    FIX 9: params is the ONLY carrier of the script text (the dedicated columns went unwritten), so a persist
    that serialises a status-only dict silently deletes the job. The enqueue payload is immutable, so anything
    it carried that this dict lost is merged back in rather than dropped - and the script/output_dir columns
    get filled, which makes "what is rendering right now" one SELECT instead of a forensic exercise."""
    j = _JOBS.get(jid)
    if j is None:
        return
    con = _db()
    now = time.time()
    stored = _row_params(jid, con=con)
    for _k in ("script", "output_dir", "output_file"):
        if _k in stored and _k not in j:
            j[_k] = stored[_k]
    # FIX 11: priority was accepted by enqueue_batch and stored in the cache dict, but never written to SQL, so
    # it stayed at the schema default of 0 forever. _claim_next's "ORDER BY priority DESC, id" therefore always
    # degenerated to strict FIFO and there was no way to put a probe render or a hot fix ahead of a 30-job batch.
    # COALESCE on the update path so a status tick that carries no priority cannot demote a queued row.
    con.execute("""INSERT INTO jobs(jid,kind,state,phase,script,output_dir,params,priority,created,updated)
                   VALUES(?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(jid) DO UPDATE SET kind=excluded.kind, state=excluded.state,
                     phase=excluded.phase, script=excluded.script, output_dir=excluded.output_dir,
                     params=excluded.params, updated=excluded.updated,
                     priority=COALESCE(excluded.priority, jobs.priority)""",
                (jid, j.get("kind"), j.get("state"), j.get("phase"), j.get("script"), j.get("output_dir"),
                 json.dumps(j), j.get("priority"), j.get("created", now), now))
    con.commit()
    con.close()


def _new_job(kind: str, **fields) -> str:
    jid = fields.pop("job_id", None) or f"{kind}-{uuid.uuid4().hex[:8]}"
    with _LOCK:
        _JOBS[jid] = {
            "job_id": jid, "kind": kind, "state": "queued", "phase": "waiting for worker",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "updated": time.time(),
            "log": [], **fields,
        }
        _persist(jid)      # FIX 8e: was _save_jobs(), which rewrote every cached row
    return jid


def _update(jid: str, *, state: str = None, phase: str = None, note: str = None, **fields) -> None:
    with _LOCK:
        j = _JOBS.get(jid)
        if not j:
            # A requeued row older than MAX_HISTORY - or any row claimed straight out of SQL, which is how the
            # daemon claims - has no cache entry here. Fabricating a bare dict was the old fallback, and since
            # every status tick persists row-scoped, that bare dict overwrote the stored row: the only copy of
            # the script text, gone on the first update after claiming, which turned "resume after crash" into
            # "park as unrenderable". Hydrate from the row; the bare dict is only for a jid that never existed.
            j = _JOBS[jid] = _row_params(jid) or {"job_id": jid, "kind": "render", "state": "queued", "log": []}
        if state: j["state"] = state
        if phase: j["phase"] = phase
        if note: j.setdefault("log", []).append(f"[{time.strftime('%H:%M:%S')}] {note}")
        j.update(fields); j["updated"] = time.time()
        _persist(jid)      # FIX 8e: was _save_jobs(), which rewrote every cached row


_load_jobs()


# ------------------------------------------------------------------- utilities
# FIX 2: stop blaming the script for infrastructure failures.
def _classify(exc: Exception) -> tuple[str, str]:
    text = str(exc).lower()
    # Infrastructure faults first: these must never be reported as script problems.
    if isinstance(exc, (ImportError, ModuleNotFoundError, AttributeError, NotImplementedError,
                        NameError, OSError)) and "out of memory" not in text \
            and not isinstance(exc, (FileNotFoundError, ConnectionError, TimeoutError)):  # handled below
        return ("server",
                f"Server-side fault ({type(exc).__name__}), not a problem with your script. "
                "A dependency or code path failed to load on this host. Report this to the operator.")
    if "out of memory" in text or "cuda oom" in text or "allocat" in text and "memory" in text:
        return ("resource",
                "GPU ran out of memory. Your script syntax is NOT the problem. "
                "Check `nvidia-smi`; a previous crashed run may be holding VRAM. Retry with "
                "fewer/smaller reference images, or ask the operator to restart the server.")
    if "meta tensor" in text or "to_empty" in text:
        return ("server",
                "Generator weights failed to initialize on this host (meta-device bug in the "
                "image generator). Not a script error. Use generate_video(use_api=true), which "
                "creates assets in the API worker.")
    if "no such file" in text or "not found" in text:
        return ("missing_file",
                "A referenced asset path does not exist. Check the path field of each "
                "char/portrait/audio line; relative paths resolve against the SERVER working dir.")
    if isinstance(exc, (ConnectionError, TimeoutError)) or "timeout" in text \
            or "timed out" in text or "connection" in text or "refused" in text:
        return ("api", "Could not reach the local Minimax H3 API. Confirm it is running.")
    return ("script",
            "Possible script/format problem. Re-read the format guide and check delimiters, "
            "labels, and command names.")


def _error(kind: str, exc: Exception, jid: str | None = None, category: str | None = None) -> str:
    cat, advice = (category, "Check the arguments; nothing was submitted.") if category else _classify(exc)
    body = (f"ERROR [{cat}] {type(exc).__name__}: {exc}\n\nADVICE: {advice}")
    if jid:
        _update(jid, state="error", phase="failed", error=body, category=cat)
        body += f"\n\njob_id: {jid} (query with job_status)"
    return body


def _fmt_actual(actual: dict) -> str:
    """Render ffprobe results defensively - _probe omits keys it could not read."""
    w, h, d = actual.get("width"), actual.get("height"), actual.get("duration")
    res = f"{w}x{h}" if w and h else "unknown resolution"
    dur = f"{float(d):.2f}s" if d else "unknown duration"
    return f"{res} {dur}"


def _probe(path: str) -> dict:
    """FIX 3: report what was actually encoded, not what was requested."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=width,height,codec_type:format=duration", "-of", "json", path],
            capture_output=True, text=True, timeout=30).stdout
        d = json.loads(out)
        v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
        return {"width": v.get("width"), "height": v.get("height"),
                "duration": float(d.get("format", {}).get("duration", 0) or 0)}
    except Exception as e:
        return {"probe_error": str(e)}


def _await_output(path: Path, timeout: int = 1800) -> bool:
    """The API writes the file later; wait for a stable size."""
    deadline, last = time.time() + timeout, -1
    while time.time() < deadline:
        if path.exists():
            size = path.stat().st_size
            if size > 0 and size == last:
                return True
            last = size
        time.sleep(5)
    return False


# FIX 6: only attach plates the shots actually mention.
def _referenced_labels(builder, script_text: str) -> set:
    """Labels named inside shot lines. Parses the command field rather than prefix-matching,
    so 'shot | ...' and 'shot| ...' both work; matches whole words so 'car' does not
    match 'cartoon'. Returns an empty set if no shot text is found, which callers treat as
    'unknown' and fall back to attaching everything."""
    labels = {d.get("label") for d in getattr(builder, "entities", {}).values()}
    shots = []
    for raw in script_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        if line.split("|", 1)[0].strip().lower() == "shot":
            shots.append(line)
    text = "\n".join(shots)
    if not text:
        return set()
    return {lb for lb in labels if lb and re.search(rf"(?<!\w){re.escape(lb)}(?!\w)", text)}


# ------------------------------------------------------------------- generators
def _setup_generators():
    ANIME = os.environ.get("ANIME", "False") != "False"
    if ANIME:
        from plan10.lib.anime_gen import GenerateImage, CreateCharacterSheet, CreateBackground, CreatePortrait
    elif os.environ.get('IMAGE_GEN', 'KLEIN') == 'QWEN21':
        from plan10.lib.qwen21 import GenerateImage, CreateCharacterSheet, CreateBackground, CreatePortrait
    else:
        from plan10.lib.image_gen import GenerateImage, CreateCharacterSheet, CreateBackground, CreatePortrait
    from plan10.lib.dialog import DesignVoice
    return {
        'bg': CreateBackground, 'char': CreateCharacterSheet, 'ff': GenerateImage,
        'item': GenerateImage, 'audio': partial(DesignVoice, long=True), 'portrait': CreatePortrait
    }


def _build_and_extract(script_text: str, output_dir: str, low_vram: bool,
                       jid: str | None = None, generate_missing: bool = True):
    from plan10.lib.director_mmh3 import SmartVideoPromptBuilder

    base_dir = Path(output_dir) if Path(output_dir).is_absolute() else Path.cwd() / output_dir
    (base_dir / "images").mkdir(parents=True, exist_ok=True)
    (base_dir / "audio").mkdir(parents=True, exist_ok=True)

    gens = _setup_generators() if generate_missing else {}
    if jid: _update(jid, phase="parsing script")

    builder = SmartVideoPromptBuilder().load_script(
        script_text, base_dir=str(base_dir.resolve()), input_dir=str(Path.cwd()),
        generators=gens, low_vram=low_vram,
    )

    if jid: _update(jid, phase="compiling prompt")
    final_prompt = builder.generate(low_vram)

    used = _referenced_labels(builder, script_text)
    img_refs, start_image = [], False
    if builder.first_frame_label in builder.entities:
        p_ = builder.entities[builder.first_frame_label]["path"]
        if p_ and os.path.exists(p_):
            img_refs.append(p_); start_image = True

    dropped = []
    for label, data in builder.entities.items():
        if label == builder.first_frame_label: continue
        p_ = data["path"]
        if not (p_ and os.path.exists(p_)): continue
        kind = data.get("type") or label.split("_")[0]
        if kind in ("item", "bg") and used and label not in used:   # FIX 6
            dropped.append(label); continue
        img_refs.append(p_)
    if dropped and jid:
        _update(jid, note=f"unused plates excluded from references: {dropped}")

    if not low_vram:
        img_refs += [p_ for p_ in builder.portrait_manager.get_paths() if os.path.exists(p_)]

    aud_refs = [d["path"] for d in builder.used_audio_refs.values() if os.path.exists(d["path"])]
    return builder, final_prompt, [str(Path(r).resolve()) for r in img_refs], \
           [str(Path(r).resolve()) for r in aud_refs], start_image


# ------------------------------------------------------------------ job runner
def _run_render(jid: str, script_text, output_file, width, height, steps, low_vram,
                use_api, seed, allow_local) -> None:
    out = Path(output_file)
    try:
        with _LOCK:                                       # FIX 1b: honour cancel_job
            if _JOBS.get(jid, {}).get("state") == "cancelled":
                _update(jid, phase="cancelled before it reached the GPU")
                return
        _update(jid, state="running", phase="generating missing assets")
        builder, prompt, refs, auds, start_image = _build_and_extract(
            script_text, str(out.parent), low_vram, jid=jid)
        _update(jid, ref_images=len(refs), audio_refs=len(auds),
                shot_count=len(getattr(builder, "shots", []) or []), duration=builder.duration)

        kwargs = dict(output=str(out), start_image=start_image, width=width,
                      height=height, duration=builder.duration, steps=steps)
        # FIX 4b: this read `inspect.signature(_send())` - the parentheses CALL the wrapper, which
        # forwards to send() with nothing, so merely ASKING the question raised
        # `TypeError: send() missing 3 required positional arguments: 'prompt', 'images', 'audio'`.
        # Short-circuit `and` skipped it when seed was None, which is why renders worked without a
        # seed and died with one. Ask about the real renderer, not the forwarder.
        if seed is not None:
            from plan10.lib.director_mmh3 import send as _renderer
            if "seed" in inspect.signature(_renderer).parameters:
                kwargs["seed"] = seed
            else:
                _update(jid, note=f"seed={seed} ignored: renderer exposes no seed parameter")

        if not use_api:
            if not allow_local:                                     # FIX 8
                raise RuntimeError(
                    "use_api=False loads the 20B model inside the MCP process; an OOM there "
                    "kills the server. Pass allow_local=True to accept that risk.")
            _update(jid, phase="composing locally (in-process)")
            from plan10.lib.mmh3 import compose_video
            compose_video(prompt, refs, auds, str(out), width, height, builder.duration)
        else:
            _update(jid, phase="submitted to API, rendering")
            # FIX 5: strict=True turns the engine's own terminal state into an exception, so a rejected
            # job marks THIS job error with the engine's message instead of timing out in 30 minutes.
            eng = _send(prompt, refs, auds, strict=True, **kwargs)
            if isinstance(eng, dict):
                _update(jid, engine_job_id=eng.get("job_id"))
            if not _await_output(out):
                raise TimeoutError(f"API accepted the job but {out} never appeared")

        actual = _probe(str(out))
        drift = [f"{k}: requested {r}, encoded {actual.get(k)}"
                 for k, r in (("width", width), ("height", height))
                 if actual.get(k) and actual.get(k) != r]
        _update(jid, state="done", phase="complete", output=str(out),
                actual=actual, resolution_drift=drift or None)
    except Exception as e:
        _error("render", e, jid)


def _send(*a, **kw):
    from plan10.lib.director_mmh3 import send
    return send(*a, **kw)


# ------------------------------------------------------------------- MCP tools
SCRIPT_FORMAT_GUIDE = """
FORMAT RULES:
- Each line is a command. Fields are separated by a pipe `|`.
- Comments start with `#`.
- Name an explicit file path for any asset you want to reuse across clips; an existing file at
  that path is reused as-is, which is how character identity is kept consistent between clips.
  Use `-` only for throwaway assets.
- Labels must be single, lowercase words (e.g., 'barn', 'blondie').
- Put diegetic sound cues FIRST inside each shot line, and end non-dialogue shots with
  "No one speaks and their mouths stay closed."

VALID COMMANDS:
1. bg | label | path | prompt          (Background environment)
2. char | label | path | prompt        (Character sheet)
3. item | label | path | prompt        (Prop or object)
4. ff | label | path | prompt          (First frame; binds to Shot 1 only)
5. audio | label | path | target_char | voice_desc
6. portrait | label | path | target_char | extra_desc
7. prompt | style_description
8. soundscape | description            (ONE line; additional lines replace it, they do not stack)
9. shot | description [duration_sec]   (2.0-3.0s action, 3.0s dialogue)
10. summary | text
"""


@mcp.tool(description=f"""
Compile a director script into an .mmh3 prompt WITHOUT generating anything.
Use this to validate syntax and see how subjects/shots bind. Cheap and side-effect free.
Set generate_missing=True only if you specifically want missing assets created here.

{SCRIPT_FORMAT_GUIDE}
""")
def compile_script(script_text: str, output_dir: str = "feedback_output",
                   low_vram: bool = False, generate_missing: bool = False) -> str:
    try:
        _, final_prompt, refs, auds, _ = _build_and_extract(
            script_text, output_dir, low_vram, generate_missing=generate_missing)
        return (f"SUCCESS. Compiled Prompt:\n\n{final_prompt}\n\n"
                f"References that WOULD be sent: {len(refs)} image, {len(auds)} audio")
    except Exception as e:
        return _error("compile", e)


@mcp.tool(description="""
Queue a video render and return immediately with a job_id. Poll job_status(job_id) for progress.
Asset generation happens in the background, so this call never blocks.
""")
def generate_video(script_text: str, output_dir: str = "feedback_output",
                   width: int = 1024, height: int = 768, steps: int = 4, low_vram: bool = False,
                   use_api: bool = True, seed: int | None = None, block: bool = False,
                   wait_seconds: int = 240, allow_local: bool = False) -> str:
    try:
        if min(width, height) < 64 or width % 32 or height % 32:
            return _error("validate", ValueError(
                f"width/height must be multiples of 32 and >=64 (got {width}x{height})"),
                category="input")
        out_dir = Path(output_dir) if Path(output_dir).is_absolute() else Path.cwd() / output_dir
        # FIX 5b: better to refuse in one second than to accept a job nothing will ever run.
        if (why := _preflight(script_text)):
            return "NOT SUBMITTED - " + why
        if not _busy_jobs() and not _worker_alive(timeout=5):
            return ("NOT SUBMITTED - the render worker is not answering and nothing is rendering, so this job "
                    "would sit in queued forever. Call server_restart(force=true), then resubmit.")
        jid = _new_job("render", output_dir=str(out_dir), requested={"width": width, "height": height,
                                                                    "steps": steps, "seed": seed})
        # FIX 6: the job IS the queue entry now - _new_job committed it, the daemon will claim it.
        # Nothing is held in memory, so a restart no longer orphaned pending work.
        _update(jid, script=script_text, output_file=str(out_dir / "output.mp4"), width=width,
                height=height, steps=steps, low_vram=low_vram, use_api=use_api, seed=seed,
                allow_local=allow_local)

        if block:
            deadline = time.time() + wait_seconds
            while time.time() < deadline:
                if _JOBS.get(jid, {}).get("state") in ("done", "error"):
                    break
                time.sleep(5)

        j = _JOBS[jid]
        hint = ("Poll job_status(job_id) every ~30s. Do NOT resubmit while state is "
                "running — the render continues regardless of this response.")
        return (f"QUEUED job_id={jid} state={j['state']} phase={j['phase']}\n"
                f"output: {out_dir / 'output.mp4'}\n{hint}")
    except Exception as e:
        return _error("submit", e)


@mcp.tool(description="""
Report job state. Omit job_id to list recent jobs. States: queued | running | done | error.
""")
def job_status(job_id: str | None = None, tail_log: int = 6) -> str:
    if not _JOBS:
        return "No jobs recorded."
    if job_id and job_id not in _JOBS:
        return f"Unknown job_id {job_id}. Known: {', '.join(list(_JOBS)[-10:])}"
    items = [_JOBS[job_id]] if job_id else list(_JOBS.values())[::-1][:12]
    lines = []
    for j in items:
        age = int(time.time() - j.get("updated", 0))
        row = [f"{j['job_id']} [{j['state']}] {j['phase']} ({age}s ago)"]
        if j["state"] == "done":
            a = j.get("actual", {})
            row.append(f"  output: {j.get('output')}")
            row.append(f"  encoded: {_fmt_actual(a)}")
            if j.get("resolution_drift"):
                row.append(f"  WARNING resolution drift: {'; '.join(j['resolution_drift'])}")
        elif j["state"] == "error":
            row.append("  " + str(j.get("error", "")).replace("\n", " "))
        for entry in (j.get("log") or [])[-tail_log:]:
            row.append(f"  . {entry}")
        lines.append("\n".join(row))
    return "\n\n".join(lines)


@mcp.tool()
def list_jobs(limit: int = 12) -> str:
    """Recent jobs, newest first: id, kind, state, phase, age.

    Use this to find a job_id after a disconnect, then inspect it with job_status.
    """
    if not _JOBS:
        return "No jobs recorded."
    rows = [f"{len(_JOBS)} job(s) on record, newest first"]
    for j in list(_JOBS.values())[::-1][:limit]:
        age = int(time.time() - j.get("updated", 0))
        extra = ""
        if j["state"] == "done":
            extra = " " + _fmt_actual(j.get("actual", {}))
        elif j["state"] == "error":
            extra = " " + str(j.get("error", "")).splitlines()[0][:60]
        rows.append(f"  {j['job_id']:22} {j['kind']:7} {j['state']:8} "
                    f"{j['phase'][:38]:38} {age}s ago{extra}")
    return "\n".join(rows)


@mcp.tool()
def cancel_job(job_id: str) -> str:
    """Cancel a queued or running render.

    A job still waiting behind another job is cancelled outright. A job already on
    the GPU cannot be interrupted mid-batch (the worker thread owns the device), so
    it is marked cancelled and finishes without being reported as usable output.
    """
    with _LOCK:
        j = _JOBS.get(job_id)
        if not j:
            return f"Unknown job_id {job_id}. Try list_jobs."
        if j["state"] in ("done", "error", "cancelled"):
            return f"{job_id} already finished ({j['state']}); nothing to cancel."
        j["state"] = "cancelled"
    _update(job_id, note="cancel requested by client")
    return (f"{job_id} marked cancelled. "
            + ("It had not started; it will not run." if j.get("phase", "").startswith("waiting")
               else "It is already on the GPU and will finish, but its output is not authoritative."))


# ------------------------------------------------- FIX 6b: the queue drains itself
# The executor could only run what some process was still alive to remember, which is why every
# restart cost us the backlog. Rows are now claimed from SQLite by a daemon thread, so twenty jobs
# can be enqueued in one call and nothing has to stay connected while they run.
_HEARTBEAT = [0.0]
# FIX 8d: the heartbeat has to be visible across processes. A client-role helper has no daemon of its own, so
# an in-memory stamp made server_health() answer "WEDGED" while the real server was mid-render. The daemon now
# also stamps a file next to the ledger, and liveness is read from that.
_HB_FILE = Path(str(DB_FILE) + ".heartbeat")
_DAEMON: list = []
_REF_LINE = {"bg": "img", "char": "img", "item": "img", "ff": "img", "portrait": "img", "audio": "aud"}


def _ref_counts(script_text: str):
    """Count references the way the engine will, so a script that cannot render is refused here."""
    img = aud = 0
    dead: list[str] = []
    for ln in script_text.splitlines():
        f = [x.strip() for x in ln.split("|")]
        if len(f) < 3 or f[0] not in _REF_LINE:
            continue
        # bg|char|item|ff -> label, PATH, prompt ; portrait|audio -> label, PATH, target, desc.
        # The path is field 2 in every form; reading field 1 makes every script look broken.
        label, path = f[1], f[2]
        if path == "-":
            continue                                  # text-only introduction: costs nothing, as designed
        if not Path(os.path.expandvars(path)).exists():
            dead.append("%s:%s -> %s" % (f[0], label, path))
            continue
        if _REF_LINE[f[0]] == "img":
            img += 1
        else:
            aud += 1
    return img, aud, dead


def _preflight(script_text: str) -> str | None:
    img, aud, dead = _ref_counts(script_text)
    if dead:
        return ("unresolved reference path(s): " + "; ".join(dead[:6]) +
                " - a missing plate makes the server invent a new one, which is how identity drifts.")
    if img == 0:
        return ("0 image references: the engine rejects the job ('You must provide at least one Reference "
                "Image') and the worker dies holding the queue. Give a bg or ff line a real file path; "
                "`-` does not count as a reference.")
    return None


def _claim_next() -> dict | None:
    con = _db()
    con.isolation_level = None
    try:
        con.execute("BEGIN IMMEDIATE")               # the write lock is what makes claiming safe
        # FIX 8 watchdog: a render touches its own row as it goes, so a 'running' row untouched for STALE
        # seconds belongs to a process that died holding it. Without this the queue waits on a corpse until
        # somebody restarts the server by hand, which was the original complaint.
        _stale = float(os.environ.get("DIRECTOR_STALE_SEC", 900))
        for _sj, in con.execute("SELECT jid FROM jobs WHERE state='running' AND updated < ?",
                                (time.time() - _stale,)).fetchall():
            con.execute("UPDATE jobs SET state='abandoned', phase='watchdog', "
                        "error='claimed by a process that stopped touching it' WHERE jid=?", (_sj,))
        # One GPU, one render. Without this, a stray second process holding the module open - a test
        # import, say - would happily run a second render on top of the film's and corrupt both.
        if con.execute("SELECT COUNT(*) FROM jobs WHERE state='running'").fetchone()[0]:
            con.execute("COMMIT")
            return None
        row = con.execute("SELECT id,jid,kind,params FROM jobs WHERE state='queued' "
                          "ORDER BY priority DESC, id LIMIT 1").fetchone()
        if not row:
            con.execute("COMMIT")
            return None
        con.execute("UPDATE jobs SET state='running', started=?, attempts=attempts+1, "
                    "phase='claimed by worker' WHERE id=?", (time.time(), row[0]))
        con.execute("COMMIT")
        return {"id": row[0], "jid": row[1], "kind": row[2], "p": json.loads(row[3] or "{}")}
    except Exception:
        try:
            con.execute("ROLLBACK")
        except Exception:
            pass
        return None
    finally:
        con.close()


def _daemon_loop() -> None:
    while True:
        _HEARTBEAT[0] = time.time()
        try:
            _HB_FILE.write_text(str(time.time()))     # FIX 8d: liveness readable from other processes
        except Exception:
            pass
        job = _claim_next()
        if not job:
            time.sleep(1.5)
            continue
        jid, p = job["jid"], job["p"]
        if job["kind"] != "render" or not p.get("script"):
            _update(jid, state="error", phase="orphaned before FIX 6",
                    error="row predates the durable queue and carries no script; requeue it manually")
            continue
        try:
            _run_render(jid, p["script"], p["output_file"], int(p.get("width", 1024)),
                        int(p.get("height", 768)), int(p.get("steps", 4)), bool(p.get("low_vram")),
                        bool(p.get("use_api", True)), p.get("seed"), bool(p.get("allow_local")))
        except Exception as e:
            _error("render", e, jid)


def _daemon_start() -> None:
    if not _DAEMON:
        t = threading.Thread(target=_daemon_loop, name="director-queue", daemon=True)
        t.start()
        _DAEMON.append(t)


def _busy_jobs() -> int:
    """Rows that still owe the GPU work. Zero plus a silent daemon means wedged, not busy."""
    con = _db()
    n = con.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('running','queued')").fetchone()[0]
    con.close()
    return n


def _worker_alive(timeout: float = 10.0) -> bool:
    """The daemon stamps a heartbeat every loop; staleness means it stopped looping. Read from the shared
    file when this process is not the one running the daemon, otherwise every helper would report WEDGED."""
    try:
        ts = float(_HB_FILE.read_text())
    except Exception:
        ts = _HEARTBEAT[0] if _DAEMON else 0.0
    return (time.time() - ts) < max(timeout, 8.0)


@mcp.tool(description="""Report whether renders can actually run right now.

Separates the states the queue looks identical from outside: HEALTHY, BUSY (a render legitimately owns
the worker) and WEDGED (nothing rendering yet the daemon stopped beating - previously only fixable by
restarting the process by hand).""")
def server_health() -> str:
    con = _db()
    counts = dict(con.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
    con.close()
    busy = counts.get("running", 0)
    if busy:
        return f"BUSY - {busy} render(s) own the worker; queued={counts.get('queued', 0)}."
    if _DAEMON and _worker_alive():
        return f"HEALTHY - daemon beating; queued={counts.get('queued', 0)}, parked={counts.get('error', 0)}."
    return ("WEDGED - nothing is rendering but the daemon has not beaten recently. "
            "Call server_restart(force=true).")


@mcp.tool(description="""Enqueue several renders in one call and let the queue drain them serially.

Each item needs script_text and output_dir; width/height/steps/use_api are optional and default like
generate_video. Every script is pre-flighted BEFORE it is accepted, so a zero-reference or
missing-plate script is refused immediately instead of killing a worker mid-batch. Returns ids in the
order given; poll queue_status() occasionally rather than each job.""")
def enqueue_batch(items: list[dict], priority: int = 0) -> str:
    accepted, rejected = [], []
    for n, it in enumerate(items):
        script = it.get("script_text") or ""
        if not script.strip():
            rejected.append(f"#{n}: empty script_text"); continue
        if (why := _preflight(script)):
            rejected.append(f"#{n}: {why}"); continue
        out_dir = Path(it["output_dir"]) if Path(it.get("output_dir", "")).is_absolute() \
            else Path.cwd() / str(it.get("output_dir", "feedback_output"))
        jid = _new_job("render", output_dir=str(out_dir), priority=priority,
                       requested={k: it.get(k) for k in ("width", "height", "steps", "use_api", "seed")})
        _update(jid, script=script, output_file=str(out_dir / "output.mp4"),
                width=int(it.get("width", 1024)), height=int(it.get("height", 768)),
                steps=int(it.get("steps", 4)), low_vram=bool(it.get("low_vram", False)),
                use_api=bool(it.get("use_api", True)), seed=it.get("seed"),
                allow_local=bool(it.get("allow_local", False)))
        accepted.append(jid)
    out = f"QUEUED {len(accepted)} job(s), drained serially by the daemon:\n" + "\n".join(accepted)
    if rejected:
        out += "\nREJECTED " + str(len(rejected)) + ":\n" + "\n".join(rejected)
    return out + "\nCheck queue_status() every few minutes, not per job."


@mcp.tool(description="""Queue roll-up: counts per state, what is running, what is next, and recent failures.

Use this instead of polling job_status repeatedly during a long batch.""")
def queue_status(limit: int = 5) -> str:
    con = _db()
    counts = dict(con.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
    rows = con.execute("SELECT jid,state,phase,output_dir FROM jobs ORDER BY id DESC LIMIT ?",
                       (limit,)).fetchall()
    fails = con.execute("SELECT jid,error FROM jobs WHERE state='error' ORDER BY updated DESC LIMIT 3").fetchall()
    con.close()
    lines = ["counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
             f"daemon: {'beating' if _worker_alive() else 'NOT BEATING'}"]
    lines.append("recent:")
    lines += [f"  {j} [{s}] {p} <- {d}" for j, s, p, d in rows]
    if fails:
        lines.append("last failures:")
        lines += [f"  {j}: {str(e).splitlines()[0][:110]}" for j, e in fails]
    return "\n".join(lines)


@mcp.tool(description="""Put failed or abandoned jobs back on the queue. Omit job_id to requeue every failure.

Failures are parked rather than retried automatically: burning nine GPU minutes on a script that will
fail the same way again is worse than looking at it once.""")
def requeue_failed(job_id: str | None = None) -> str:
    con = _db()
    if job_id:
        cur = con.execute("UPDATE jobs SET state='queued', attempts=0, phase='manually requeued' "
                          "WHERE jid=? AND state IN ('error','abandoned','cancelled')", (job_id,))
    else:
        cur = con.execute("UPDATE jobs SET state='queued', attempts=0, phase='manually requeued' "
                          "WHERE state IN ('error','abandoned')")
    con.commit()
    n = cur.rowcount
    con.close()
    return f"requeued {n} job(s)" if n else "nothing to requeue."


# ------------------------------------------------- FIX 5b/6: self-restart
# server_health and _worker_alive moved up into FIX 6b, where they watch the daemon heartbeat instead
# of an executor thread that no longer runs anything. Only the restart itself lives here.
@mcp.tool(description="""Restart this server process from inside, with no terminal involved.

Refuses while a render is live unless force=true, because forcing abandons that render mid-write.
Replaces the process image via execv, so CUDA state and the serial queue both come back clean and
the HTTP port is rebound; job history survives in the jobs file. Set DIRECTOR_SELF_RESTART=exit when
a service manager supervises the process, so it exits 75 and gets brought back instead.""")
def server_restart(force: bool = False) -> str:
    busy = _busy_jobs()
    if busy and not force:
        return (f"REFUSED - {', '.join(busy)} still on the GPU; forcing abandons its output. "
                "Wait for it, or pass force=true.")
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if os.environ.get("DIRECTOR_SELF_RESTART", "exec").lower() == "exit":
        os._exit(75)
    os.execv(_sys.executable, [_sys.executable] + _sys.argv)

# The ledger is loaded above (it migrates JSON and sweeps crash survivors); the drain loop
# can only start once its own definition exists, which is here at the bottom.
# FIX 8: starting the worker at import turned every importer - a pytest, a status script, an enqueue helper -
# into a competing renderer that claimed a job and then exited, leaving the row stuck in 'running'. Helpers
# now opt out with DIRECTOR_ROLE=client; the server sets nothing and drains exactly as before.
if os.environ.get("DIRECTOR_ROLE", "server").lower() != "client":
    _daemon_start()

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
