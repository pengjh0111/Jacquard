#pragma once

#include <string_view>

namespace jq::reg {
struct OpTraits {
  std::string_view name, cls, role, header, cpp;
  std::string_view requirements = "{}", params = "{}", stream = {};
  std::string_view implements, templ, fill = {};
  int priority = 0;
  int rowsPerWg = 0, maxK = 0, maxE = 0;
};
} // namespace jq::reg
