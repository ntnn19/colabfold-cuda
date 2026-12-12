// Added by Biomni. Compile against the actual options/parser extracted by
// run_red_standalone.sh; no CUDA, frameworks or substitute parser involved.
#include "../src/red_options.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "red_sampler_parser.inc"

int main() {
  DiffusionOptions o;
  assert(!o.compat && o.compatTrace.empty() && !o.red.active());
  assert(diffusionFlag("--af3-red-compat", o) == 1 && o.compat);
  assert(!o.red.active());  // Compatibility does NOT enable repulsion.
  assert(diffusionFlag("--af3-red-trace=/tmp/native traces", o) == 1);
  assert(o.compatTrace == "/tmp/native traces");
  assert(diffusionFlag("--af3-red-trace=", o) == -1);
  assert(o.compatTrace == "/tmp/native traces");
  assert(diffusionFlag("--af3-red-compat=false", o) == 0);
  assert(diffusionFlag("--update=euler", o) == 1 && !o.exponential);
  assert(diffusionFlag("--schedule=karras", o) == 1 && !o.geometric);
  assert(diffusionFlag("--bias-weight=0", o) == 1 && !o.red.active() && o.compat);
  DiffusionOptions ordinary;
  assert(diffusionFlag("--bias-weight=0", ordinary) == 1 && !ordinary.compat);
  assert(ordinary.geometric && ordinary.exponential && !ordinary.red.active());
  DiffusionOptions next = ordinary;
  next = o;
  assert(next.compat && next.compatTrace == o.compatTrace);
  next = ordinary;
  assert(!next.compat && next.compatTrace.empty());
  std::puts("PASS actual sampler parser: compatibility, tracing, zero weight, option copies");
}
