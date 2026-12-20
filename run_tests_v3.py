import json
import unittest

from carbon_utils import CarbonMeasurement, save_json


def main():
    measurement = CarbonMeasurement("v3_full_unit_test_suite")
    with measurement:
        suite = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    payload = {
        "status": "success" if result.wasSuccessful() else "failed",
        "category": "unit_tests",
        "tests_run": result.testsRun,
        "failure_count": len(result.failures),
        "error_count": len(result.errors),
        "failures": [{"test": str(test), "traceback": traceback} for test, traceback in result.failures],
        "errors": [{"test": str(test), "traceback": traceback} for test, traceback in result.errors],
        "carbon": measurement.summary(),
    }
    save_json("results/raw/v3_unit_tests.json", payload)
    print(json.dumps({key: value for key, value in payload.items() if key not in {"failures", "errors"}}, indent=2))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
