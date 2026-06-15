#!/usr/bin/env python3
"""Validation and integration tests for pd_vs_agg_compare.py configuration system.

Covers:
- Valid configuration loading
- Invalid configuration rejection with clear messages
- Device constraints
- Model validation
- Topology-based TP/DP/PP checks via gpu_count
- Heterogeneous configuration validation
"""

import json
import sys
import tempfile
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from pd_vs_agg_compare import (
    ComparisonConfig,
    ConfigValidationError,
    create_sample_configs,
    create_invalid_configs_for_testing,
)


def test_valid_configs():
    print("=" * 70)
    print("TEST 1: Valid configurations load successfully")
    print("=" * 70)

    samples = create_sample_configs()
    passed = 0
    failed = 0

    for name, cfg in samples.items():
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
                cfg.to_jsonl(f.name)
                temp_path = f.name

            _ = ComparisonConfig.from_jsonl(temp_path)
            print(f"  PASS {name}")
            passed += 1
            Path(temp_path).unlink()
        except Exception as e:
            print(f"  FAIL {name}: {e}")
            failed += 1

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def test_invalid_configs():
    print("=" * 70)
    print("TEST 2: Invalid configurations are rejected")
    print("=" * 70)

    invalid_samples = create_invalid_configs_for_testing()
    passed = 0
    failed = 0

    for name, config_dict in invalid_samples.items():
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
                json.dump(config_dict, f)
                temp_path = f.name

            try:
                _ = ComparisonConfig.from_jsonl(temp_path)
                print(f"  FAIL {name}: should have been rejected")
                failed += 1
            except ConfigValidationError as e:
                print(f"  PASS {name}: rejected")
                error_lines = str(e).split("\n")
                if len(error_lines) > 1:
                    print(f"      {error_lines[1]}")
                passed += 1
            finally:
                Path(temp_path).unlink()
        except Exception as e:
            print(f"  FAIL {name}: unexpected error: {e}")
            failed += 1

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def test_device_constraints():
    print("=" * 70)
    print("TEST 3: Device-specific TP constraints")
    print("=" * 70)

    test_cases = [
        ("h100_sxm TP=8", "h100_sxm", 8, True),
        ("h100_sxm TP=9", "h100_sxm", 9, False),
        ("h20_sxm TP=4", "h20_sxm", 4, True),
        ("h20_sxm TP=5", "h20_sxm", 5, False),
        ("a100_sxm TP=8", "a100_sxm", 8, True),
    ]

    passed = 0
    failed = 0

    for name, device, tp, should_pass in test_cases:
        config_dict = {
            "workload": {"requests": 32, "burst": True, "model": "llama7b"},
            "agg": {"device": device, "gpu_count": 8, "tp": tp},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            json.dump(config_dict, f)
            temp_path = f.name

        try:
            _ = ComparisonConfig.from_jsonl(temp_path)
            ok = should_pass
        except ConfigValidationError:
            ok = not should_pass
        finally:
            Path(temp_path).unlink()

        if ok:
            print(f"  PASS {name}")
            passed += 1
        else:
            print(f"  FAIL {name}")
            failed += 1

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def test_model_validation():
    print("=" * 70)
    print("TEST 4: Model validation")
    print("=" * 70)

    valid_models = ["llama7b", "llama13b", "llama70b", "qwen8b"]
    invalid_models = ["gpt-large", "llama-7b", "unknown_model"]

    passed = 0
    failed = 0

    for model in valid_models:
        config_dict = {
            "workload": {"requests": 32, "burst": True, "model": model},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            json.dump(config_dict, f)
            temp_path = f.name
        try:
            _ = ComparisonConfig.from_jsonl(temp_path)
            print(f"  PASS valid model {model}")
            passed += 1
        except Exception as e:
            print(f"  FAIL valid model {model}: {e}")
            failed += 1
        finally:
            Path(temp_path).unlink()

    for model in invalid_models:
        config_dict = {
            "workload": {"requests": 32, "burst": True, "model": model},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            json.dump(config_dict, f)
            temp_path = f.name
        try:
            _ = ComparisonConfig.from_jsonl(temp_path)
            print(f"  FAIL invalid model {model}: should reject")
            failed += 1
        except ConfigValidationError:
            print(f"  PASS invalid model {model}: rejected")
            passed += 1
        finally:
            Path(temp_path).unlink()

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def test_topology_constraints():
    print("=" * 70)
    print("TEST 5: Topology constraints via gpu_count")
    print("=" * 70)

    test_cases = [
        ("8 GPUs TP=8 DP=1 PP=1", 8, 8, 1, 1, True),
        ("8 GPUs TP=8 DP=2 PP=1", 8, 8, 2, 1, False),
        ("8 GPUs TP=4 DP=2 PP=1", 8, 4, 2, 1, True),
        ("2 GPUs TP=4 DP=1 PP=1", 2, 4, 1, 1, False),
        ("2 GPUs TP=2 DP=1 PP=1", 2, 2, 1, 1, True),
    ]

    passed = 0
    failed = 0

    for name, gpu_count, tp, dp, pp, should_pass in test_cases:
        config_dict = {
            "workload": {"requests": 32, "burst": True, "model": "llama70b"},
            "agg": {
                "device": "h100_sxm",
                "gpu_count": gpu_count,
                "tp": tp,
                "dp": dp,
                "pp": pp,
            },
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            json.dump(config_dict, f)
            temp_path = f.name

        try:
            _ = ComparisonConfig.from_jsonl(temp_path)
            ok = should_pass
        except ConfigValidationError:
            ok = not should_pass
        finally:
            Path(temp_path).unlink()

        if ok:
            print(f"  PASS {name}")
            passed += 1
        else:
            print(f"  FAIL {name}")
            failed += 1

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def test_heterogeneous_configs():
    print("=" * 70)
    print("TEST 6: Heterogeneous config validity")
    print("=" * 70)

    test_cases = [
        ("H100 prefill + H20 decode", "h100_sxm", "h20_sxm", True),
        ("H20 prefill + H100 decode", "h20_sxm", "h100_sxm", True),
        ("H100 + H100", "h100_sxm", "h100_sxm", True),
        ("H20 + H20", "h20_sxm", "h20_sxm", True),
    ]

    passed = 0
    failed = 0

    for name, prefill_dev, decode_dev, should_pass in test_cases:
        config_dict = {
            "workload": {"requests": 32, "burst": True, "model": "llama70b"},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": prefill_dev, "gpu_count": 8, "tp": 4},
                "decode": {"device": decode_dev, "gpu_count": 8, "tp": 4},
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            json.dump(config_dict, f)
            temp_path = f.name

        try:
            _ = ComparisonConfig.from_jsonl(temp_path)
            ok = should_pass
        except ConfigValidationError:
            ok = not should_pass
        finally:
            Path(temp_path).unlink()

        if ok:
            print(f"  PASS {name}")
            passed += 1
        else:
            print(f"  FAIL {name}")
            failed += 1

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def test_decode_queue_mode_validation():
    print("=" * 70)
    print("TEST 7: decode_queue_mode validation")
    print("=" * 70)

    test_cases = [
        ("single_replica", True),
        ("per_replica_queue", True),
        ("invalid_mode", False),
    ]

    passed = 0
    failed = 0

    for decode_queue_mode, should_pass in test_cases:
        config_dict = {
            "workload": {"requests": 32, "burst": True, "model": "llama7b"},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode_queue_mode": decode_queue_mode,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            json.dump(config_dict, f)
            temp_path = f.name

        try:
            _ = ComparisonConfig.from_jsonl(temp_path)
            ok = should_pass
        except ConfigValidationError:
            ok = not should_pass
        finally:
            Path(temp_path).unlink()

        if ok:
            print(f"  PASS decode_queue_mode={decode_queue_mode}")
            passed += 1
        else:
            print(f"  FAIL decode_queue_mode={decode_queue_mode}")
            failed += 1

    print(f"\nResult: {passed} passed, {failed} failed\n")
    return failed == 0


def main():
    print("\n" + "=" * 70)
    print("PD VS AGG CONFIG TEST SUITE")
    print("=" * 70 + "\n")

    results = [
        ("Valid Configs", test_valid_configs()),
        ("Invalid Configs", test_invalid_configs()),
        ("Device Constraints", test_device_constraints()),
        ("Model Validation", test_model_validation()),
        ("Topology Constraints", test_topology_constraints()),
        ("Heterogeneous Configs", test_heterogeneous_configs()),
        ("Decode Queue Mode", test_decode_queue_mode_validation()),
    ]

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")

    all_passed = all(passed for _, passed in results)
    print("=" * 70)
    if all_passed:
        print("ALL TESTS PASSED\n")
        return 0

    print("SOME TESTS FAILED\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
