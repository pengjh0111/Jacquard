#pragma once

#include <string_view>

namespace jq::reg {
struct OpTraits {
  std::string_view name, cls, header, cpp;
  std::string_view requirements = "{}", params = "{}", stream = {};
  std::string_view implements, templ, fill = {};
  int priority = 0;
  // The indivisible primitive and its last legal handoff.
  std::string_view handoff = {};
  int participantWarps = 0;
  int rowsPerWg = 0, maxK = 0, maxE = 0;
};
} // namespace jq::reg
