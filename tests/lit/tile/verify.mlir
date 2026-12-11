// RUN: jq-opt %s --verify-diagnostics

// expected-error @+1 {{'jq_tile.buffer' op invalid buffer kind}}
jq_tile.buffer @wrong "invalid" [1] bf16
