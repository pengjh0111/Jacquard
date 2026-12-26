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
         << "\",\"header\":\"" << op.header << "\",\"cpp\":\"" << op.cpp
         << "\",\"requires\":" << op.requirements << ",\"params\":" << op.params;
    file << ",\"implements\":\"" << op.implements << "\",\"priority\":" << op.priority
         << ",\"template\":[";
    auto names = op.templ;
    while (!names.empty()) {
      auto comma = names.find(',');
      file << '"' << names.substr(0, comma) << '"';
      if (comma == std::string_view::npos)
        break;
      file << ',';
      names.remove_prefix(comma + 1);
    }
    file << ']';
    if (!op.fill.empty())
      file << ",\"fill\":\"" << op.fill << '"';
    if (!op.stream.empty())
      file << ",\"stream\":\"" << op.stream << '"';
    if (op.participantWarps)
      file << ",\"participant_warps\":" << op.participantWarps << ",\"handoff\":\"" << op.handoff
           << '"';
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
