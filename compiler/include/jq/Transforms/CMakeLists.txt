set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Jq)
add_public_tablegen_target(JqPassIncGen)
