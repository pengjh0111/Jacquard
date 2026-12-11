// RUN: jq-opt --verify-diagnostics %s

// expected-error @+1 {{'jq_warp.channel' op invalid channel capacity or arrivals}}
jq_warp.channel @bad stages(0) slot_bytes(64) producer(@controller) consumers [@compute] arrivals(1) {fill = "st_shared"}
