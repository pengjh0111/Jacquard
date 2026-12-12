// RUN: jq-opt --verify-diagnostics %s

// expected-error @+1 {{'jq_warp.channel' op invalid channel capacity or arrivals}}
jq_warp.channel @bad fill(st_shared) stages(0) slot_bytes(64) producer(@controller) consumers [@compute] arrivals(1)
