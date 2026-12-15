"""Bounded throttling retries for idempotent, untimed catalog setup only."""
import json
import time


def setup_retry(call, log_path):
    for attempt in range(6):
        try:
            return call()
        except Exception as exc:
            if type(exc).__name__!='ManagedHTTPError' or exc.status not in {429,503} or attempt==5:
                raise
            delay=min(30,max(2**attempt,exc.retry_after))
            with log_path.open('a') as stream:
                stream.write(json.dumps({'attempt':attempt+1,'provider_status':exc.status,
                    'delay_seconds':delay,'scope':'untimed idempotent setup only','at_unix':time.time()})+'\n')
            time.sleep(delay)
