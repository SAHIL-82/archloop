from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services import failure_logger as fl
from services import custom_cpp
from services import orchestrator as orch
from services.hw_probe import probe
from services.paths import CANDIDATE, INCLUDE
from routers import simulator

app = FastAPI(title="ArchLoop")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
app.include_router(simulator.router)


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


class CustomCppReq(BaseModel):
    target_id: str
    purpose: str
    code: str
    user_constraint: str | None = None


class ExecuteReq(BaseModel):
    workload: str = "telemetry_1m"
    threshold: int = 0


def _bad(e: Exception):
    return JSONResponse(status_code=400, content={"error": str(e)})


def _log_400(request, summary, ctx, raw=""):
    fl.log_failure("input_validation", "invalid_input", summary, f"{request.method} {request.url.path}: {raw or summary}",
                   run_id=ctx.get("run_id"), workload=ctx.get("workload"), target_id=ctx.get("target_id"), purpose=ctx.get("purpose"))


@app.exception_handler(orch.InvalidInput)
async def _invalid(request: Request, e):
    _log_400(request, str(e), getattr(e, "ctx", {}) or {})
    return _bad(e)


@app.exception_handler(orch.Busy)
async def _busy(request: Request, e):
    return JSONResponse(status_code=409, content={"error": str(e)})


@app.exception_handler(RequestValidationError)
async def _validation(request: Request, e):
    body = e.body if isinstance(e.body, dict) else {}
    detail = [x["msg"] + ": " + ".".join(map(str, x["loc"])) for x in e.errors()]
    _log_400(request, "; ".join(detail)[:300], {k: body.get(k) for k in ("workload", "target_id", "purpose")}, "; ".join(detail))
    return JSONResponse(status_code=400, content={"error": "invalid request", "detail": [x["msg"] + ": " + ".".join(map(str, x["loc"])) for x in e.errors()]})


@app.get("/api/system")
def system():
    p = orch.load_profiles()
    host = probe()
    return {"host": host, "targets": p["targets"], "purposes": p["purposes"], "workloads": p["workloads"],
            "target_modes": {k: orch.mode_for(v, host) for k, v in p["targets"].items()},
            "baseline_source": (INCLUDE / "baseline_kernel.hpp").read_text(),
            "candidate_source": CANDIDATE.read_text(),
            "negative_control_source": (INCLUDE / "negative_control.hpp").read_text(),
            "custom_cpp_sample": custom_cpp.SAMPLE, "custom_cpp_max_bytes": custom_cpp.MAX_BYTES}


@app.post("/api/baseline")
def baseline(req: BaselineReq):
    return orch.baseline(req.target_id, req.purpose, req.workload)


@app.post("/api/optimize")
def optimize(req: OptimizeReq):
    return orch.optimize(req.target_id, req.purpose, req.workload, req.user_constraint, req.simulate_429)


@app.post("/api/custom_cpp")
def custom_cpp_static(req: CustomCppReq):
    return custom_cpp.analyze(req.target_id, req.purpose, req.code, req.user_constraint)


@app.post("/api/execute")
def execute(req: ExecuteReq):
    rep = orch.execute(req.workload, req.threshold)
    return JSONResponse(content=rep, headers={"Content-Disposition": 'attachment; filename="archloop_report.json"'})


@app.get("/api/history")
def history():
    return orch.read_history()


class RejectReq(BaseModel):
    run_id: str | None = None
    reason: str | None = None


@app.get("/api/failures")
def failures(format: str | None = None, limit: int | None = None):
    data = fl.read_failures(limit)
    if format == "download":
        return JSONResponse(content=data, headers={"Content-Disposition": 'attachment; filename="archloop_failures.json"'})
    return data


@app.post("/api/reject")
def reject(req: RejectReq):
    return orch.reject(req.run_id, req.reason)
