#include "jq/registry/ops.h"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: jq-lib-manifest OUTPUT.json\n";
    return 2;
  }
  std::ofstream file(argv[1]);
  file << "{\"ops\":[\n";
  const char *separator = "";
  for (const auto &op : jq::reg::Operations::traits) {
    file << separator << "  {\"name\":\"" << op.name << "\",\"cls\":\"" << op.cls
         << "\",\"role\":\"" << op.role << "\",\"header\":\"" << op.header << "\",\"cpp\":\""
         << op.cpp << "\",\"requires\":" << op.requirements << ",\"params\":" << op.params;
    if (!op.stream.empty())
      file << ",\"stream\":\"" << op.stream << '"';
    if (op.rowsPerWg)
      file << ",\"rows_per_wg\":" << op.rowsPerWg;
    if (op.maxK)
      file << ",\"max_k\":" << op.maxK << ",\"max_e\":" << op.maxE;
    file << '}';
    separator = ",\n";
  }
  file << "\n]}\n";
  file.close();
  if (file.fail()) {
    std::cerr << "jq-lib-manifest: could not write " << argv[1] << '\n';
    return 1;
  }
  return 0;
}
