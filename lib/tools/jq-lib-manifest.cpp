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
  for (auto op : jq::reg::ops) {
    file << separator << R"({"arch":"sm_90a","tile":[64,128],"groups":2,"action":")" << op.action
         << R"(","input":")" << op.input << R"(","output":")" << op.output << R"(","from":")"
         << op.from << R"(","to":")" << op.to << R"(","header":")" << op.header << R"(","cpp":")"
         << op.cpp << R"(","registers":)" << op.regs << R"(,"split":)" << op.split << R"(,"copy":")"
         << op.copy << R"(","shared":)" << std::boolalpha << op.shared << "}";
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
