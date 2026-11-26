"""
Wall-time measurement of the front methods on an idle machine.

The E12 "fast" re-run shared the CPUs with E13, so its times are not usable.
Here 8 E12 instances (seeds 1000-1003, sizes M and L) are solved by AIS-GA+
front, ILS front and ILS front with 8x the evaluations, all 24 jobs started
together with one core each, through the same code path as the campaign
(campaign.run._run_front) and the same E12 settings.

    python -u -m experiments.timing_front > campaign/results/full/timing_front.jsonl
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from campaign.config import experiments
from campaign.instances import build

METHODS = ("AIS-GA+ front", "ILS front", "ILS front (equal time)")


def job(a):
    spec, method = a
    from campaign.run import _run_front
    cfg = experiments("full")["E12"]["front"]
    problem, meta = build(spec)
    t = time.perf_counter()
    r = _run_front(problem, method, 0, cfg)
    return {"seed": spec["seed"], "size": spec["size"], "method": method, "obj": r["obj"],
            "held": r["held"], "time": r["time"], "wall_total": time.perf_counter() - t}


if __name__ == "__main__":
    specs = [s for s in experiments("full")["E12"]["instances"] if s["seed"] in (1000, 1001, 1002, 1003)]
    jobs = [(s, m) for s in specs for m in METHODS]
    with ProcessPoolExecutor(len(jobs)) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            print(json.dumps(f.result()), flush=True)
