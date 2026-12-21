# Real ARTHA analysis run (same call the /api/analyze route makes), progress log captured verbatim.
import json, sys, time, uuid, logging
from datetime import datetime
from dotenv import load_dotenv; load_dotenv()
logging.disable(logging.WARNING)
from app.crew.analysis_crew import AnalysisCrew
out = sys.argv[1]
job_id = f"analysis_TCS_{uuid.uuid4().hex[:8]}"
log = []
def on_progress(stage, msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] [{stage.upper()}] {msg}"
    log.append(line); print(line, flush=True)
t0 = time.time()
log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Analysis queued for TCS  job={job_id}")
res = AnalysisCrew().run(symbol="TCS", job_id=job_id, skip_llm=False, on_progress=on_progress)
json.dump({"job_id": job_id, "log": log, "status": res.get("status"), "duration": time.time()-t0,
           "stages": res.get("stages"), "report": res.get("report")}, open(out, "w"), indent=1, default=str)
print("DONE", res.get("status"), round(time.time()-t0,1))
