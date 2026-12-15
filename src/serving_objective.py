"""Apply the declared serving objective using exact arrival counts."""
import math


def passes_serving_objective(point):
    """p95 <=200 ms and failures <=1%; recall eligibility is checked separately.

    Computing 1-successes/arrivals can put an exact 1% failure rate just above
    .01 in floating point. Keep the recorded fraction, but decide eligibility
    from integer counts. Missing/inconsistent accounting cannot pass.
    """
    total=point.get('scheduled')
    counts=point.get('status_counts')
    if type(total) is not int or total<=0 or not isinstance(counts,dict):
        return False
    if any(type(n) is not int or n<0 for n in counts.values()) or sum(counts.values())!=total:
        return False
    p95=point.get('latency_ms_successes',{}).get('p95')
    failures=total-counts.get('ok',0)
    return (isinstance(p95,(int,float)) and not isinstance(p95,bool)
            and math.isfinite(p95) and 0<=p95<=200
            and failures*100<=total)
