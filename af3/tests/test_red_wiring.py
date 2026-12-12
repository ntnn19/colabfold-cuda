# Added by Biomni
"""CPU-only parser compilation and source-wiring checks, NOT CUDA execution."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SAMPLER = (ROOT / "af3/src/sampler.cuh").read_text()
DRIVER = (ROOT / "af3/src/af3.cu").read_text()


class WiringTests(unittest.TestCase):
    def test_actual_diffusion_parser_and_inactive_single_seed(self):
        start = SAMPLER.index("struct DiffusionOptions {")
        options = SAMPLER[start:SAMPLER.index("\n};", start) + 3]
        start = SAMPLER.index("inline int diffusionFlag(")
        parser = SAMPLER[start:SAMPLER.index("\n}\n", start) + 3]
        source = (
            '// Added by Biomni\n#include <cassert>\n#include <cstring>\n#include <cstdio>\n'
            '#include <string>\n#include <vector>\n'
            f'#include "{ROOT / "af3/src/red_options.h"}"\n'
            + options + "\n" + parser + r"""
int main() {
  DiffusionOptions defaults;
  auto validate = [](const DiffusionOptions& o) {
    return af3red::validateRun(o.red, "af3", 1, 1, o.geometric,
      o.exponential, o.multistep, o.churn, false, false, false, false);
  };
  assert(!defaults.red.active() && validate(defaults).empty());
  auto off=defaults;
  assert(diffusionFlag("--repulsive-bias",off)==1 && off.red.active());
  assert(!validate(off).empty());
  assert(diffusionFlag("--bias-weight=0",off)==1);
  assert(!off.red.active() && validate(off).empty());
  assert(off.geometric==defaults.geometric && off.exponential==defaults.exponential);
  assert(diffusionFlag("--no-repulsive-bias",off)==1 && validate(off).empty());
  auto active=defaults;
  assert(diffusionFlag("--bias_weight=100",active)==1);
  assert(diffusionFlag("--schedule=karras",active)==1);
  assert(diffusionFlag("--update=euler",active)==1);
  assert(af3red::validateRun(active.red,"af3",2,1,active.geometric,
    active.exponential,active.multistep,active.churn,false,false,false,false).empty());
  assert(diffusionFlag("--bias-sigma=nan",active)==-1);
  assert(diffusionFlag("--unknown-red-option",active)==0);
  active=defaults;
  assert(!active.red.active() && validate(active).empty());
}
""")
        with tempfile.TemporaryDirectory(prefix="red-wiring-") as d:
            cpp, binary = Path(d) / "parser.cpp", Path(d) / "parser"
            cpp.write_text(source)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                            str(cpp), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_per_job_guard_and_reset(self):
        self.assertLess(DRIVER.index("auto runInput ="), DRIVER.index("std::unique_ptr<af3red::History>"))
        self.assertLess(DRIVER.index("if (diffusion.red.active())"), DRIVER.index("af3red::makeLayout("))
        self.assertIn("diffusion = diffusion0;", DRIVER)
        self.assertIn("if (int r = af3red::parseFlag(f, o.red, redError))", SAMPLER)

    def test_signed_sampler_update_and_no_override(self):
        self.assertIn("af3red::DeviceBias* red = nullptr", SAMPLER)
        call = "if (red) red->apply(dNoisy, dX, level, stepScale * (level - tHat));"
        self.assertIn(call, SAMPLER)
        self.assertGreater(SAMPLER.index(call), SAMPLER.index("eulerK<<<blocks(all3)"))
        self.assertNotIn("diffusion.geometric =", DRIVER)
        self.assertNotIn("diffusion.exponential =", DRIVER)

    def test_sequential_commits_and_batched_samples(self):
        self.assertIn("if (redHistory || ((t.drawn || mcPossible) && mg::WORLD == 1))", DRIVER)
        self.assertIn("size_t perBatch = std::max<size_t>(samples, 10);", DRIVER)
        self.assertLess(DRIVER.index("if (redHistory) redPlddt.push_back(ck.plddt)"),
                        DRIVER.index("redHistory->finishSeed(xs, redPlddt)"))
        self.assertIn("redDevice->appliedSteps()", DRIVER)
        self.assertIn("redDevice->histories()", DRIVER)

    def test_native_randomness_warning_is_active_path_only(self):
        active = DRIVER.index("if (diffusion.red.active())")
        warning = DRIVER.index("native diffusion/MSA random streams are not JAX-compatible")
        end = DRIVER.index('setAdaMode(', active)
        self.assertLess(active, warning)
        self.assertLess(warning, end)
        self.assertIn("(including --msa-draw=pass)", DRIVER[warning:end])

    def test_incremental_build_includes_new_headers(self):
        build = (ROOT / "build.sh").read_text()
        self.assertIn('"$here"/af3/src/*.h', build)
        for name in ("red_math.h", "red_state.h", "red_options.h"):
            self.assertTrue((ROOT / "af3/src" / name).is_file())

    def test_new_code_labels(self):
        files = list((ROOT / "af3/src").glob("red_*"))
        files += list((ROOT / "af3/tests").glob("*red*"))
        for path in files:
            if path.is_file() and path.suffix in (".h", ".cuh", ".cpp", ".cu", ".py", ".sh"):
                self.assertIn("Added by Biomni", "\n".join(path.read_text().splitlines()[0:3]))

    def test_runtime_diagnostics_reject_missing_sampler_calls(self):
        scope = {"__name__": "red_inference_cpu_test"}
        path = ROOT / "af3/tests/test_red_inference.py"
        exec(compile(path.read_text(), str(path), "exec"), scope)
        validate = scope["validate_history_diagnostics"]
        log = "\n".join(
            f"AF3-ReD: seed {s} force_steps={0 if s == 1 else 20} references={(s-1)*2}\n"
            f"AF3-ReD: seed {s} complete; stored {s*2} samples, {s*2} admitted references, 13 selected CAs"
            for s in (1, 2, 3)
        )
        validate(log)
        for bad in (log.replace("force_steps=20", "force_steps=0"),
                    log.replace("references=4", "references=2"),
                    log.replace("stored 4", "stored 3"),
                    log.replace("seed 3 complete", "seed 2 complete")):
            with self.assertRaises(RuntimeError):
                validate(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
