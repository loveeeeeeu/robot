"""Inject late semantic decisions, using the real local A1 service for every detection."""
import argparse
import json
from pathlib import Path
import threading
import time
import urllib.request

from cognitive_service import Service
from run_stage3c_smoke import run_isolated, service_slot


class DelayedSemantics:
    cache = None

    def __init__(self, port):
        self.url = "http://127.0.0.1:%d/observe"%port
        self.slot = threading.Lock()

    def observe(self,payload):
        request=urllib.request.Request(self.url,json.dumps(payload).encode(),
                                        {"Content-Type":"application/json"})
        # This fixture injects *only* semantic delay. Never race the dedicated
        # A1 observations against the detection used to form a delayed reply.
        with self.slot, urllib.request.urlopen(request,timeout=1.5) as resp:
            return json.load(resp)

    def decide(self,payload):
        started = time.monotonic()
        obs = self.observe(payload)
        time.sleep(max(0.,3.6-(time.monotonic()-started)))
        return dict(obs,intent="SLOW_DOWN",direction="RIGHT",source="fault_injection")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=18831)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    with service_slot(args.port), Service(("127.0.0.1",0),"delayed_semantic_fixture",out/"fault.jsonl",
                 DelayedSemantics(args.port)) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            row=run_isolated(out/"ep01",server.server_port,None,"probe_fixture")
        finally:
            server.shutdown()
    records=[json.loads(s) for s in (out/"ep01/client.jsonl").read_text(encoding="utf-8").splitlines()]
    server_log=[json.loads(s) for s in (out/"fault.jsonl").read_text(encoding="utf-8").splitlines()]
    completed=[s for s in server_log if s["event"]=="decision"]
    errors=[s for s in server_log if s["event"] not in ("observation","decision")]
    moves=[e for e in records if e.get("substate")=="REFRESH_PROBE"]
    start=next((e for e in records if e["event"]=="refresh_recovery" and e["mode"]=="crawl"),{})
    abort=[e for e in records if e.get("substate")=="ABORT_REFRESH"]
    sent=[e for e in records if e["event"]=="request"]
    rejections=[e for e in records if e["event"]=="projection_rejected"]
    gap=sent[3]["mono"]-rejections[2]["mono"] if len(sent)>=4 and len(rejections)>=3 else None
    row.update(probe_ticks=len(moves),independent_failures=start.get("failures"),
               requests=len(sent),final_request_delay_s=gap,
               delayed_decisions=len(completed),service_errors=len(errors),
               expired_projections=sum(e["event"]=="projection_rejected" and e.get("reason")=="frame_stale"
                                       for e in records),
               peak_probe_m_s=max([abs(e["v"]) for e in moves] or [0.]),
               probe_span_s=moves[-1]["mono"]-moves[0]["mono"] if moves else None,
               aborted_at_rest=bool(abort and all(e["v"]==0 and e["w"]==0 for e in abort)))
    row["fault_test_passed"]=bool(moves and not errors and len(completed)>=3
        and len(sent)==4 and gap is not None and gap>=1.5
        and all(e["server_elapsed_s"]>=3.59 for e in completed) and row["independent_failures"]==3 and
        0<row["peak_probe_m_s"]<=.040001 and row["probe_span_s"]<=1.5 and row["aborted_at_rest"]
        and row["outcome"]=="abort_refresh" and row["elapsed_s"]<35)
    print(row)
    (out/"probe_check.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
    raise SystemExit(0 if row["fault_test_passed"] else 1)


if __name__=="__main__":
    main()
