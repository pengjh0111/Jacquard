#include "jq/registry/ops.h"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: jq-lib-manifest OUTPUT.json\n";
    return 2;
  }
  std::ofstream f(argv[1]);
  f << "{\"ops\":[\n";
  const char *sep = "";
  for (const auto &o : jq::reg::ops) {
    f << sep << "{";
    auto text = [&](const char *key, std::string_view v) {
      f << '"' << key << "\":\"" << v << "\",";
    };
    text("action", o.action);
    text("input", o.input);
    text("output", o.output);
    text("from", o.from);
    text("to", o.to);
    text("header", o.header);
    text("cpp", o.cpp);
    text("arch", o.arch);
    text("transport", o.transport);
    text("read", o.read);
    text("write", o.write);
    f << "\"registers\":" << o.registers << ",\"rows\":" << o.rows << ",\"cols\":" << o.cols
      << ",\"partition\":\""
      << (o.rows == 0    ? "any"
          : o.rows == 64 ? "columns"
                         : "rows")
      << "\",\"scratch\":" << o.scratch << ",\"barriers\":" << o.barriers
      << ",\"arrivals\":" << o.arrivals << ",\"slots\":" << o.slots << "}";
    sep = ",\n";
  }
  f << "\n]}\n";
  f.close();
  return !f;
}
