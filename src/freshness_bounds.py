"""Conservative write-to-searchable bounds from post-acknowledgment probes."""


def write_bounds(ack_ms,visibility_lower_ms,visibility_upper_ms):
    no_negative_probe=visibility_lower_ms==0
    return {
        'write_to_searchable_lower_ms':0.0 if no_negative_probe else ack_ms+visibility_lower_ms,
        'write_to_searchable_upper_ms':None if visibility_upper_ms is None else ack_ms+visibility_upper_ms,
        'first_poll_visible':no_negative_probe and visibility_upper_ms is not None,
        'write_lower_bound_basis':'write_request_start_no_negative_search' if no_negative_probe else 'last_negative_search_request_send',
        'bounds_version':2,
    }
