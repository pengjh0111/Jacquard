#pragma once
#include "llvm/ADT/StringRef.h"

namespace jq::schema {
inline constexpr llvm::StringLiteral H = "H";
inline constexpr llvm::StringLiteral I = "I";
inline constexpr llvm::StringLiteral E = "E";
inline constexpr llvm::StringLiteral K = "K";
inline constexpr llvm::StringLiteral BM = "BM";
inline constexpr llvm::StringLiteral BK = "BK";
inline constexpr llvm::StringLiteral Nmax = "Nmax";
inline constexpr llvm::StringLiteral Bmax = "Bmax";
inline constexpr llvm::StringLiteral R = "R";
inline constexpr llvm::StringLiteral S = "S";
inline constexpr llvm::StringLiteral G13 = "G13";
inline constexpr llvm::StringLiteral G2 = "G2";
inline constexpr llvm::StringLiteral G13s = "G13s";
inline constexpr llvm::StringLiteral Is = "Is";
inline constexpr llvm::StringLiteral events = "events";
inline constexpr llvm::StringLiteral trace = "trace";
inline constexpr llvm::StringLiteral barriers = "barriers";
inline constexpr llvm::StringLiteral plan_counts = "plan_counts";
inline constexpr llvm::StringLiteral plan_offsets = "plan_offsets";
inline constexpr llvm::StringLiteral plan_pairs = "plan_pairs";
inline constexpr llvm::StringLiteral cta_done = "cta_done";
inline constexpr llvm::StringLiteral swiglu = "jq_tile.epilogue swiglu";
inline constexpr llvm::StringLiteral identity = "jq_tile.epilogue identity";
} // namespace jq::schema
