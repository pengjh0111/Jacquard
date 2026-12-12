// RUN: jq-opt %s --verify-diagnostics

// expected-error @+2 {{BufferKind to be one of}}
// expected-error @+1 {{failed to parse Tile_BufferKindAttr}}
jq_tile.buffer @wrong invalid [1] bf16
