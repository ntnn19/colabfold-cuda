# Added by Biomni
"""Independent CPU parity against functions extracted from an original ReD file.

Run: python3 af3/tests/test_red_reference.py --reference /path/to/original/bias.py
Only six named function definitions are compiled; module imports/top-level code
are never executed. NumPy replaces jnp. No reference source is bundled/copied.
All coordinates below are synthetic numerical fixtures, not biological results.
The seeded stress cases are reproducible synthetic tests.
"""

import __future__
import argparse
import ast
import ctypes
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

import numpy as np


FUNCTIONS = {"kabsch_align", "smooth_diffs", "broadcast_mask", "bias_grad", "get_rmsd",
             "create_plddt_mask"}
BASE = np.array([
    [0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3],
    [1, 2, 3], [-1, 1, .5], [2, -1, 1], [.5, 3, -2],
], dtype=np.float32)
ROTATION = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)


def load_reference(path):
    source = path.read_bytes()
    tree = ast.parse(source, filename=str(path))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    if {node.name for node in functions} != FUNCTIONS or len(functions) != len(FUNCTIONS):
        raise ValueError("Reference must define exactly the six requested functions")
    # Annotation evaluation is suppressed, but function bodies are unchanged.
    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"jnp": np, "np": np}
    exec(compile(module, str(path), "exec",
                 flags=__future__.annotations.compiler_flag, dont_inherit=True), namespace)
    print(f"REFERENCE {path.resolve()}\nSHA256 {hashlib.sha256(source).hexdigest()}")
    print("EXTRACTED " + ", ".join(sorted(FUNCTIONS)), flush=True)
    return namespace


class Bridge:
    def __init__(self, build_dir, cxx):
        source = Path(__file__).resolve().with_name("red_math_bridge.cpp")
        build_dir.mkdir(parents=True, exist_ok=True)
        output = build_dir / "libred_math_bridge.so"
        command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                   "-shared", "-fPIC", str(source), "-o", str(output)]
        print("BUILD " + shlex.join(command), flush=True)
        subprocess.run(command, check=True)
        self.library = ctypes.CDLL(str(output))
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        u = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.library.red_fit.argtypes = [f, f, u, ctypes.c_int, d, d, d, d]
        self.library.red_fit.restype = ctypes.c_int
        self.library.red_gradient.argtypes = [
            f, f, u, ctypes.c_int, u, i, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, f]
        self.library.red_gradient.restype = None
        self.library.red_confidence_masks.argtypes = [
            f, i, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, u]
        self.library.red_confidence_masks.restype = ctypes.c_int

    def fit(self, current, reference, selected):
        rotation = np.empty((3, 3), dtype=np.float64)
        centers = [np.empty(3, dtype=np.float64) for _ in range(2)]
        msd = np.empty(1, dtype=np.float64)
        count = self.library.red_fit(
            np.ascontiguousarray(current, dtype=np.float32),
            np.ascontiguousarray(reference, dtype=np.float32),
            np.ascontiguousarray(selected, dtype=np.uint8), len(current),
            rotation, *centers, msd)
        fitted = (np.asarray(reference, dtype=np.float64) - centers[1]) @ rotation + centers[0]
        return count, rotation, fitted, msd[0]

    def gradient(self, current, history, accepted, selected, chain,
                 smooth=1, sigma=2., weight=100., noise=3., tmin=2.):
        result = np.full(np.shape(current), np.nan, dtype=np.float32)
        self.library.red_gradient(
            np.ascontiguousarray(current, dtype=np.float32),
            np.ascontiguousarray(history, dtype=np.float32),
            np.ascontiguousarray(accepted, dtype=np.uint8), len(history),
            np.ascontiguousarray(selected, dtype=np.uint8),
            np.ascontiguousarray(chain, dtype=np.int32), len(current), smooth,
            sigma, weight, noise, tmin, result)
        return result

    def confidence_masks(self, plddt, slots, threshold):
        plddt = np.ascontiguousarray(plddt, dtype=np.float32)
        rounds, samples, tokens, dense = plddt.shape
        ca_slots = np.ascontiguousarray(np.arange(tokens) * dense + slots, dtype=np.int32)
        result = np.empty((rounds, tokens), dtype=np.uint8)
        status = self.library.red_confidence_masks(
            plddt, ca_slots, rounds, samples, tokens, dense, threshold, result)
        if status:
            raise RuntimeError("Native history rejected confidence-mask fixture")
        return result.astype(bool)


def dense_coordinates(ca, dense):
    """Vary CA slots and real-atom masks, including holes and dense != 24."""
    ca = np.asarray(ca, dtype=np.float32)
    n = ca.shape[-2]
    slots = (np.arange(n) * 5 + dense - 1) % dense
    offsets = (np.arange(dense * 3).reshape(dense, 3) + 1) * .125
    full = ca[..., :, None, :].astype(np.float64) + offsets
    full[..., np.arange(n), slots, :] = ca
    live = np.ones((n, dense), dtype=bool)
    live[:, ::3] = False
    live[np.arange(n), slots] = True
    return full, slots, live


class ReferenceTests(unittest.TestCase):
    metrics = {}
    parity_cases = 0
    fit_cases = 0

    def confidence_fixture(self, samples, dense=24):
        tokens = len(BASE)
        slots = (np.arange(tokens) * 5 + dense - 1) % dense
        names = np.zeros((tokens, dense, 4), dtype=np.int32)
        names[np.arange(tokens), slots] = [35, 33, 0, 0]
        confidence = np.full((samples, tokens, dense), 99., dtype=np.float32)
        confidence[:, np.arange(tokens), slots] = 90.
        return slots, names, confidence

    def test_float32_first_seed_confidence_mask(self):
        # At five samples, even one representable increment above 60 rounds
        # back to exactly 60 in the reference's float32 mean. Double averaging
        # incorrectly includes the residue and changes every later seed's fit.
        for samples in (3, 5):
            for dense in (7, 24, 31):
                with self.subTest(samples=samples, dense=dense):
                    slots, names, confidence = self.confidence_fixture(samples, dense)
                    confidence[:, 3:, :] = 60.
                    confidence[-1, 3, slots[3]] = np.nextafter(np.float32(60), np.float32(np.inf))
                    confidence[-1, 4, slots[4]] = np.nextafter(np.float32(60), np.float32(-np.inf))
                    confidence[:, 5, slots[5]] = 61.
                    expected = REFERENCE["create_plddt_mask"](
                        {"ref_atom_name_chars": names}, {"predicted_lddt": confidence}, 60.)
                    np.testing.assert_array_equal(
                        expected, [True, True, True, False, False, True, False, False])
                    actual = BRIDGE.confidence_masks(confidence[None], slots, 60.)[0]
                    np.testing.assert_array_equal(actual, expected)

    def test_float32_confidence_threshold_and_frozen_mask(self):
        slots, names, confidence = self.confidence_fixture(5)
        confidence[:, 3:, :] = 60.
        # A Python float cutoff is compared in float32 by NumPy for this input.
        threshold = float(np.nextafter(60., -np.inf))
        expected = REFERENCE["create_plddt_mask"](
            {"ref_atom_name_chars": names}, {"predicted_lddt": confidence}, threshold)
        later = np.full_like(confidence, 100.)
        actual = BRIDGE.confidence_masks(np.stack([confidence, later]), slots, threshold)
        np.testing.assert_array_equal(actual[0], expected)
        np.testing.assert_array_equal(actual[1], expected)

    def close(self, kind, actual, expected, atol=2e-6, rtol=2e-6):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.assertTrue(np.isfinite(actual).all(), f"{kind}: non-finite native result")
        self.assertTrue(np.isfinite(expected).all(), f"{kind}: non-finite reference")
        delta = np.abs(actual - expected)
        maximum = float(delta.max(initial=0))
        normalized = float((delta / (atol + rtol * np.abs(expected))).max(initial=0))
        record = self.metrics.setdefault(kind, [0, 0., 0.])
        record[0] += 1
        record[1] = max(record[1], maximum)
        record[2] = max(record[2], normalized)
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)

    def fit_parity(self, current, reference, selected):
        current = np.asarray(current, dtype=np.float32)
        reference = np.asarray(reference, dtype=np.float32)
        selected = np.asarray(selected, dtype=bool)
        count, rotation, fitted, msd = BRIDGE.fit(current, reference, selected)
        self.assertEqual(count, int(selected.sum()))
        valid = selected[None, :, None, None]
        fitted_ref = REFERENCE["kabsch_align"](
            current[:, None, :].astype(np.float64),
            reference[None, :, None, :].astype(np.float64), valid, count)
        self.close("aligned_CA", fitted[selected], fitted_ref[0, selected, 0])
        rmsd = REFERENCE["get_rmsd"](
            current[:, None, :].astype(np.float64),
            reference[None, :, None, :].astype(np.float64),
            selected[:, None], np.array([True]))
        self.close("MSD", msd, rmsd[0] ** 2)
        self.close("orthogonality", rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=1e-8)
        self.__class__.fit_cases += 1
        return rotation, msd

    def gradient_parity(self, current, history, accepted, selected, chain, dense=7, **params):
        current = np.asarray(current, dtype=np.float32)
        history = np.asarray(history, dtype=np.float32)
        accepted = np.asarray(accepted, dtype=bool)
        selected = np.asarray(selected, dtype=bool)
        # Original kabsch_align centers current coordinates with valid_mask[0].
        # Mixed first-inactive/later-active histories are not the normal state
        # trajectory: seed one's samples are all admitted, or all fail at cut=0.
        self.assertTrue(len(history) > 0 and accepted[0])
        full, slots, live = dense_coordinates(current, dense)
        history_full, _, _ = dense_coordinates(history, dense)
        mask = live & selected[:, None]
        ca_mask = np.zeros_like(mask)
        ca_mask[np.arange(len(current)), slots] = selected
        config = dict(smooth=1, sigma=2., weight=100., noise=3., tmin=2.)
        config.update(params)
        actual = BRIDGE.gradient(current, history, accepted, selected, chain, **config)
        expected = REFERENCE["bias_grad"](
            full, history_full, mask, ca_mask, accepted, np.asarray(chain),
            config["noise"], config["smooth"], config["sigma"],
            config["weight"], config["tmin"])
        broadcast = actual[:, None, :] * mask[:, :, None]
        self.close("gradient_dense", broadcast, expected, atol=3e-7, rtol=3e-5)
        self.close("gradient_CA", actual, expected[np.arange(len(current)), slots],
                   atol=3e-7, rtol=3e-5)
        self.__class__.parity_cases += 1
        return actual

    def test_rotation_translation_and_masked_fit(self):
        selected = np.array([1, 1, 0, 1, 1, 0, 1, 1], dtype=bool)
        reference = BASE @ ROTATION + [12., -3., 6.]
        reference[~selected] += 10000
        rotation, msd = self.fit_parity(BASE, reference, selected)
        self.assertLess(msd, 1e-20)
        self.close("known_rotation", rotation, ROTATION.T)

    def test_reflection_is_not_determinant_corrected(self):
        reference = BASE * [-1, 1, 1] + [3, 5, -7]
        rotation, msd = self.fit_parity(BASE, reference, np.ones(8, dtype=bool))
        self.assertLess(np.linalg.det(rotation), -.999999)
        self.assertLess(msd, 1e-20)

    def test_rank_deficient_finite(self):
        line = np.arange(8, dtype=np.float32)[:, None] * np.array([[1, 2, 3]], dtype=np.float32)
        plane = BASE.copy()
        plane[:, 2] = 0
        point = np.tile(np.array([[2, -1, 5]], dtype=np.float32), (8, 1))
        for name, current in [("line", line), ("plane", plane), ("point", point)]:
            with self.subTest(rank=name):
                history = (current @ ROTATION + [10, -4, 2]).astype(np.float32)
                self.fit_parity(current, history, np.ones(8, dtype=bool))
                self.gradient_parity(current, history[None], [1], np.ones(8, bool),
                                     np.ones(8, dtype=np.int32))

    def test_masked_multichain_smoothing_and_dense_broadcast(self):
        selected = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
        chain = np.array([2, 2, 0, 2, 27, 27, 0, 27], dtype=np.int32)
        history = BASE * [1.2, .7, 1.3] + [4, 9, -2]
        history[~selected] += 9999
        for dense in (7, 24, 31):
            for smooth in (0, 1, 2, 7):
                with self.subTest(dense=dense, smooth=smooth):
                    self.gradient_parity(BASE, history[None], [1], selected, chain,
                                         dense=dense, smooth=smooth)
        # Native caps overlarge smoothing radii; original's slice construction
        # only supports radius <= N. Compare to the equivalent full window.
        capped = BRIDGE.gradient(BASE, history[None], [1], selected, chain, smooth=1000000)
        normal = BRIDGE.gradient(BASE, history[None], [1], selected, chain, smooth=7)
        self.close("smooth_cap", capped, normal)

    def test_scaling_cutoff_and_zero_weight(self):
        selected = np.ones(8, dtype=bool)
        chain = np.ones(8, dtype=np.int32)
        history = (BASE * [1.4, .7, 1.1])[None]
        baseline = self.gradient_parity(BASE, history, [1], selected, chain)
        doubled = self.gradient_parity(BASE, history, [1], selected, chain, weight=200)
        self.close("linear_weight", doubled, baseline * 2)
        for noise in (1., 2., np.nextafter(2., np.inf), 8.):
            with self.subTest(noise=noise):
                actual = self.gradient_parity(BASE, history, [1], selected, chain, noise=noise)
                if noise <= 2:
                    self.assertTrue(np.array_equal(actual, np.zeros_like(actual)))
        actual = self.gradient_parity(BASE, history, [1], selected, chain, weight=0)
        self.assertTrue(np.array_equal(actual, np.zeros_like(actual)))
        for scale in (.01, 100.):
            actual = self.gradient_parity(BASE * scale, history * scale, [1],
                                         selected, chain, sigma=2*scale,
                                         noise=3*scale, tmin=2*scale)
            self.close("length_scaling", actual * scale, baseline, atol=3e-7, rtol=3e-5)

    def test_history_masking_and_addition(self):
        selected = np.ones(8, dtype=bool)
        chain = np.array([2, 2, 2, 2, 27, 27, 27, 27], dtype=np.int32)
        history = np.stack([BASE * [1.2, .8, 1.3], BASE + 1e5,
                            BASE * [.9, 1.3, 1.4], BASE - 2e5])
        actual = self.gradient_parity(BASE, history, [1, 0, 1, 0], selected, chain)
        dropped = self.gradient_parity(BASE, history[[0, 2]], [1, 1], selected, chain)
        self.close("inactive_history", actual, dropped)
        parts = [self.gradient_parity(BASE, history[[h]], [1], selected, chain) for h in (0, 2)]
        self.close("history_sum", actual, parts[0] + parts[1], atol=3e-7, rtol=3e-5)

    def test_empty_and_all_inactive_history(self):
        selected = np.ones(8, dtype=bool)
        chain = np.ones(8, dtype=np.int32)
        for history, accepted in [(np.empty((0, 8, 3), dtype=np.float32), []),
                                  (np.stack([BASE, BASE * 2]), [0, 0])]:
            actual = BRIDGE.gradient(BASE, history, accepted, selected, chain)
            self.assertTrue(np.array_equal(actual, np.zeros_like(actual)))
        # No selected atoms: reference divides by zero, so validate native's
        # explicit safe-zero behavior without calling the reference.
        count, rotation, _, msd = BRIDGE.fit(BASE, BASE, np.zeros(8, dtype=bool))
        self.assertEqual(count, 0)
        self.assertEqual(msd, 0)
        self.close("empty_fit_rotation", rotation, np.eye(3))
        actual = BRIDGE.gradient(BASE, BASE[None], [1], np.zeros(8, bool), np.zeros(8, np.int32))
        self.assertTrue(np.array_equal(actual, np.zeros_like(actual)))

    def test_seeded_synthetic_stress(self):
        rng = np.random.default_rng(20250308)
        for case in range(32):
            with self.subTest(synthetic_stress=case):
                n, h = int(rng.integers(6, 30)), int(rng.integers(1, 6))
                scale = 10. ** rng.uniform(-2, 2)
                current = rng.normal(size=(n, 3)).astype(np.float32) * scale
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                history = ((current[None] + rng.normal(size=(h, n, 3)) * scale * .2)
                           @ q + rng.normal(size=(h, 1, 3)) * scale * 3).astype(np.float32)
                selected = rng.random(n) > .25
                selected[:4] = True
                chain = np.where(np.arange(n) < n//2, 2, 27) * selected
                accepted = rng.random(h) > .4
                accepted[0] = True
                self.fit_parity(current, history[0], selected)
                self.gradient_parity(
                    current, history, accepted, selected, chain,
                    dense=(1, 7, 24, 31)[case % 4], smooth=int(rng.integers(n)),
                    sigma=2*scale, noise=3*scale, tmin=2*scale, weight=23.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path,
                        help="User-supplied original AF3-ReD bias.py (not bundled)")
    parser.add_argument("--build-dir", type=Path,
                        default=Path("/workspace/af3red_native/test_build"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    args = parser.parse_args()
    REFERENCE = load_reference(args.reference)
    BRIDGE = Bridge(args.build_dir.resolve(), args.cxx)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReferenceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"COUNTS test_methods={result.testsRun} fit_parity_cases={ReferenceTests.fit_cases} "
          f"gradient_parity_cases={ReferenceTests.parity_cases}")
    for kind, (count, absolute, normalized) in sorted(ReferenceTests.metrics.items()):
        print(f"ERROR {kind}: comparisons={count} max_abs={absolute:.9g} "
              f"max_tolerance_fraction={normalized:.9g}")
    sys.exit(0 if result.wasSuccessful() else 1)
