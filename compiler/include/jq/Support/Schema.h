#pragma once
#include "llvm/ADT/StringRef.h"

namespace jq::schema {
inline constexpr llvm::StringLiteral H = "H";
inline constexpr llvm::StringLiteral I = "I";
inline constexpr llvm::StringLiteral E = "E";
inline constexpr llvm::StringLiteral K = "K";
inline constexpr llvm::StringLiteral Bmax = "Bmax";
inline constexpr llvm::StringLiteral Is = "Is";
inline constexpr llvm::StringLiteral partials = "partials";
inline constexpr llvm::StringLiteral events = "events";
inline constexpr llvm::StringLiteral trace = "trace";
inline constexpr llvm::StringLiteral barriers = "barriers";
inline constexpr llvm::StringLiteral plan_counts = "plan_counts";
inline constexpr llvm::StringLiteral plan_offsets = "plan_offsets";
inline constexpr llvm::StringLiteral plan_pairs = "plan_pairs";
inline constexpr llvm::StringLiteral cta_done = "cta_done";
inline constexpr llvm::StringLiteral swiglu = "jq_warp.finish.swiglu";
inline constexpr llvm::StringLiteral identity = "jq_warp.finish.store_f32";
} // namespace jq::schema
