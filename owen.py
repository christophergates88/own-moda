"""Owen's training on Modal (Dec 7 2026).

He asked: "Vast.ai is not accepting any payments can we attach another vendor to gates hq as well to train Owen?"
RunPod and Vast both bill through Stripe, which turns away his prepaid gift card. Modal's Starter plan carries $30 of
free compute every month, so a run there needs no payment at all while the month's credit lasts.

This file is the whole Modal side. It is deployed by .github/workflows/modal.yml in this public repo (never by hand,
never from the Mac; public because GitHub runs public repos' jobs free, and nothing private is in it):

  train(script, env)   one A100 80 GB for one run. It runs the same helper the RunPod and Vast GPUs run (POD_PY in
                       brain/src/pod.js, sent by Gates HQ 2 with each run): the helper fetches the week's notebook from
                       Gates HQ 2 with the run's one-time token, trains, sends the files home and says done. Nothing
                       about him is in this file or in Modal: the notebook carries stand-ins only, like Kaggle's.
  web                  a small door only Gates HQ 2 can open (header x-owen-key, a random key Gates HQ 2 made and the
                       deploy stored as the Modal secret "gateshq-owen"):
                         POST /start {script, env}   start train(), answer {id}
                         POST /state {id}            "running", "ended" or "gone"
                         POST /stop  {id}            cancel the run (the GPU is let go)
                         GET  /health                no key, no data: {ok, app, v}

Caps: Gates HQ 2 checks his $5 a run and $40 a month before it starts anything. The GPU also stops itself: TIMEOUT_MIN
is the run cap at Modal's own A100 80 GB + 4 cores + 24 GiB price (about $3.07 an hour, Dec 7 2026), so a run that
hangs is ended by Modal before it can cost more than $5, even if Gates HQ 2 were down.
"""
import hmac
import os
import subprocess

import modal

APP = "gateshq-owen"
V = "2026-12-09.1"
IMAGE = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"   # the same image RunPod and Vast run (brain/src/pod.js IMAGE)
GPU = "A100-80GB"
CPU, MEM_MB = 4, 24 * 1024
TIMEOUT_MIN = 97                                       # $5 / $3.07 an hour, rounded down

app = modal.App(APP)
# the helper's installs, done once at deploy instead of on every run's clock
gpu_image = (modal.Image.from_registry(IMAGE)
             .apt_install("curl", "git", "zstd", "cmake")
             .pip_install("nbconvert", "ipykernel", "nbformat"))
# OWEN_DOOR: the first 12 hex of the door key's SHA-256, set by modal.yml at deploy (never the key). A new key changes
# the image, so Modal really redeploys the door onto the new secret (Dec 9 2026: a deploy re-made the secret, Modal
# skipped the deploy as "no changes", and the live door was left on a secret that no longer existed).
web_image = (modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
             .env({"OWEN_DOOR": os.environ.get("OWEN_DOOR", "")[:12]}))
door_key = modal.Secret.from_name("gateshq-owen")

# what Gates HQ 2 may set for a run: the helper's own variables, nothing else
ENV_OK = {"GATESHQ_BRAIN", "GATESHQ_JOB", "GATESHQ_POD_TOKEN", "GATESHQ_MAX_MIN"}


@app.function(image=gpu_image, gpu=GPU, cpu=CPU, memory=MEM_MB, timeout=TIMEOUT_MIN * 60, retries=0, max_containers=1)
def train(script: str, env: dict):
    os.makedirs("/workspace/run", exist_ok=True)
    os.chdir("/workspace/run")
    with open("pod.py", "w") as f:
        f.write(script)
    run_env = dict(os.environ)
    run_env.update({k: str(v) for k, v in (env or {}).items() if k in ENV_OK})
    with open("pod.log", "w") as log:
        r = subprocess.run(["python3", "pod.py"], env=run_env, stdout=log, stderr=subprocess.STDOUT)
    return {"code": r.returncode}


def _ok(req) -> bool:
    want = os.environ.get("OWEN_KEY", "")
    got = req.headers.get("x-owen-key", "")
    return len(want) >= 32 and hmac.compare_digest(want.encode(), got.encode())


@app.function(image=web_image, secrets=[door_key], timeout=60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    no = lambda: JSONResponse({"ok": False}, status_code=404)

    @api.get("/health")
    def health():
        return {"ok": True, "app": APP, "v": V, "gpu": GPU, "cap_min": TIMEOUT_MIN}

    @api.post("/start")
    async def start(req: Request):
        if not _ok(req):
            return no()
        b = await req.json()
        script, env = str(b.get("script") or ""), b.get("env") or {}
        if not script.startswith("import ") or len(script) > 64000 or not isinstance(env, dict):
            return JSONResponse({"ok": False, "error": "not a run"}, status_code=400)
        call = await train.spawn.aio(script, {k: v for k, v in env.items() if k in ENV_OK})
        return {"ok": True, "id": call.object_id, "gpu": GPU, "cap_min": TIMEOUT_MIN}

    @api.post("/state")
    async def state(req: Request):
        if not _ok(req):
            return no()
        cid = str((await req.json()).get("id") or "")
        if not cid.startswith("fc-"):
            return JSONResponse({"ok": False, "error": "no such run"}, status_code=400)
        try:
            call = modal.FunctionCall.from_id(cid)
            await call.get.aio(timeout=0)
            return {"ok": True, "state": "ended"}
        except TimeoutError:
            return {"ok": True, "state": "running"}
        except modal.exception.NotFoundError:
            return {"ok": True, "state": "gone"}
        except Exception as e:            # it ran and failed, was cancelled, or hit its time cap: it's over either way
            return {"ok": True, "state": "ended", "why": type(e).__name__}

    @api.post("/stop")
    async def stop(req: Request):
        if not _ok(req):
            return no()
        cid = str((await req.json()).get("id") or "")
        if not cid.startswith("fc-"):
            return JSONResponse({"ok": False, "error": "no such run"}, status_code=400)
        try:
            await modal.FunctionCall.from_id(cid).cancel.aio(terminate_containers=True)
        except modal.exception.NotFoundError:
            pass
        return {"ok": True}

    return api
