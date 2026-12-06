from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services import orchestrator as orch
from services.hw_probe import probe
from services.paths import CANDIDATE, INCLUDE

app = FastAPI(title="ArchLoop")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


class BaselineReq(BaseModel):
    target_id: str
    workload: str
    purpose: str = "max_throughput"


class OptimizeReq(BaseModel):
    target_id: str
    purpose: str
    workload: str
    user_constraint: str | None = None
    simulate_429: bool = False


class ExecuteReq(BaseModel):
    workload: str = "telemetry_1m"
    threshold: int = 0


def _bad(e: Exception):
    return JSONResponse(status_code=400, content={"error": str(e)})


@app.exception_handler(orch.InvalidInput)
async def _invalid(_, e):
    return _bad(e)


@app.exception_handler(RequestValidationError)
async def _validation(_, e):
    return JSONResponse(status_code=400, content={"error": "invalid request", "detail": [x["msg"] + ": " + ".".join(map(str, x["loc"])) for x in e.errors()]})


@app.get("/api/system")
def system():
    p = orch.load_profiles()
    host = probe()
    return {"host": host, "targets": p["targets"], "purposes": p["purposes"], "workloads": p["workloads"],
            "target_modes": {k: orch.mode_for(v, host) for k, v in p["targets"].items()},
            "baseline_source": (INCLUDE / "baseline_kernel.hpp").read_text(),
            "candidate_source": CANDIDATE.read_text()}


@app.post("/api/baseline")
def baseline(req: BaselineReq):
    return orch.baseline(req.target_id, req.purpose, req.workload)


@app.post("/api/optimize")
def optimize(req: OptimizeReq):
    return orch.optimize(req.target_id, req.purpose, req.workload, req.user_constraint, req.simulate_429)


@app.post("/api/execute")
def execute(req: ExecuteReq):
    rep = orch.execute(req.workload, req.threshold)
    return JSONResponse(content=rep, headers={"Content-Disposition": 'attachment; filename="archloop_report.json"'})


@app.get("/api/history")
def history():
    return orch.read_history()
