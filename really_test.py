"""Run standard_module on user voltage-before/after data (volt mode).

This script reads VS/before.txt and VS/after.txt (two columns: index/time, voltage),
parses VS/pm.txt for instrument parameters (sampling period, applied power/current/voltage),
computes the voltage difference (after - before), converts the first column to seconds
(using the sampling period from pm.txt when the first column is an index), and runs the
standard_module evaluation in volt mode with structure-function calculation enabled.

Outputs are saved under tests/output/user_voltage_test as CSVs and figures (same exporters
used by the test-suite). This mirrors the pattern in tests/cases/test_standard_module.py.
"""

import os
import re
import numpy as np
from typing import Optional, Tuple


def _parse_value_unit_pairs(text: str):
    # Find floats/ints followed by optional unit tokens (may include unicode micro)
    token_re = re.compile(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(?:\s*([%\wµμ]+))?")
    pairs = []
    for m in token_re.finditer(text):
        val = float(m.group(1))
        unit = (m.group(2) or "").strip()
        pairs.append((val, unit))
    return pairs


def _normalize_unit(u: str) -> str:
    if not u:
        return ""
    u = u.replace("µ", "u").replace("μ", "u")
    return u.lower()


def parse_pm_file(pm_path: str) -> Tuple[float, float]:
    """Try to extract sampling_period (s) and power_step (W) from pm.txt.

    Returns (sampling_period_seconds, power_step_watts). Falls back to defaults
    (1e-6 s, 1.0 W) when values cannot be determined.
    """
    sampling_period = None
    power = None
    last_voltage = None
    last_current = None

    with open(pm_path, encoding="utf-8", errors="ignore") as fh:
        text = fh.read()

    pairs = _parse_value_unit_pairs(text)
    for val, unit in pairs:
        u = _normalize_unit(unit)
        # time units
        if u in ("s", "sec", "secs"):
            # choose the smallest positive time seen (likely sampling interval)
            if val > 0 and (sampling_period is None or val < sampling_period):
                sampling_period = val
        elif u in ("ms",):
            sec = val * 1e-3
            if sec > 0 and (sampling_period is None or sec < sampling_period):
                sampling_period = sec
        elif u in ("us", "us", "u s", "us"):
            sec = val * 1e-6
            if sec > 0 and (sampling_period is None or sec < sampling_period):
                sampling_period = sec
        # power
        elif "w" in u:
            # 'w' or 'kw' etc.
            if "kw" in u:
                pw = val * 1e3
            else:
                pw = val
            power = pw
        # voltage
        elif "v" in u and "mv" not in u:
            last_voltage = val
        elif "mv" in u:
            last_voltage = val * 1e-3
        # current
        elif "a" in u and "ma" not in u:
            last_current = val
        elif "ma" in u:
            last_current = val * 1e-3

    # If power not found, compute from last voltage/current if available
    if power is None and last_voltage is not None and last_current is not None:
        power = abs(last_voltage * last_current)

    # Fallbacks
    if sampling_period is None:
        sampling_period = 1e-6
    if power is None:
        power = 1.0

    return sampling_period, power


def main():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    vs_dir = os.path.join(repo_root, "VS")
    before_path = os.path.join(vs_dir, "before.txt")
    after_path = os.path.join(vs_dir, "after.txt")
    # Use voltage.txt only: columns are time (us) and voltage (mV) for cooling transient
    voltage_path = os.path.join(vs_dir, "voltage.txt")

    if not os.path.exists(voltage_path):
        raise FileNotFoundError(f"Voltage file not found: {voltage_path}")

    v = np.loadtxt(voltage_path)
    if v.ndim == 1:
        v = v.reshape(-1, 2)

    # Convert time from microseconds to seconds, voltage from mV to V
    time_s = v[:, 0] * 1e-6
    volt_v = v[:, 1] * 1e-3

    # Build data array expected by StructureFunction: [time_s, voltage]
    data = np.column_stack((time_s, volt_v))

    # Build parameters for a single standard_module run using LASSO and full structure flow
    from tests.data.measurement_data import MOSFET_CALIB_DATA
    from tests.test_transient_base import run_evaluation_test

    runs = []

    # 1) Lasso with CV (automatic alpha selection) + Sobhy
    runs.append(
        {
            "name": "user_lassocv_sobhy",
            "params": {
                "data": data,
                "output_dir": "tests/output/user_voltage_test",
                "label": "user_lassocv_sobhy",
                "input_mode": "volt",
                "calib": MOSFET_CALIB_DATA,
                "deconv_mode": "lasso",
                "lasso_cv_folds": 5,
                "lasso_alpha": np.logspace(-8, -3, 20),
                "lasso_selection": "cyclic",
                "struc_method": "sobhy",
                "extrapolate": False,
                "power_step": 1.0,
                "power_scale_factor": 1.0,
                "is_heating": False,
                "calc_struc": True,
            },
        }
    )

    # 2) Bayesian deconvolution + Sobhy
    runs.append(
        {
            "name": "user_bayesian_sobhy",
            "params": {
                "data": data,
                "output_dir": "tests/output/user_voltage_test",
                "label": "user_bayesian_sobhy",
                "input_mode": "volt",
                "calib": MOSFET_CALIB_DATA,
                "deconv_mode": "bayesian",
                "bay_steps": 1000,
                "struc_method": "sobhy",
                "extrapolate": False,
                "power_step": 1.0,
                "power_scale_factor": 1.0,
                "is_heating": False,
                "calc_struc": True,
            },
        }
    )

    os.makedirs("tests/output/user_voltage_test", exist_ok=True)

    # Execute runs with fallbacks for empty Lasso spectra
    for run in runs:
        name = run["name"]
        params = run["params"].copy()
        try:
            print(f"Running {name}...")
            run_evaluation_test(name, params, evaluation_module="standard_module")
            print(f"{name} completed.")
        except Exception as e:
            msg = str(e)
            print(f"{name} failed on first attempt: {msg}")

            # Specific fallback: empty Lasso spectrum -> try smaller alphas / fewer folds
            if "time constant spectrum is empty" in msg or "no active Lasso components" in msg:
                if params.get("deconv_mode") == "lasso":
                    print("Detected empty Lasso spectrum. Retrying with tighter alpha grid and fewer CV folds...")
                    params_retry = params.copy()
                    params_retry["lasso_alpha"] = np.logspace(-12, -6, 30)
                    params_retry["lasso_cv_folds"] = 3
                    params_retry["lasso_selection"] = params.get("lasso_selection", "cyclic")
                    try:
                        run_evaluation_test(name + "_retry", params_retry, evaluation_module="standard_module")
                        print(f"{name} retry completed as {name}_retry.")
                        continue
                    except Exception as e2:
                        print(f"Retry for {name} failed: {e2}")

            # Fallback for Bayesian numba issues or other failures: try Fourier
            if params.get("deconv_mode") == "bayesian":
                print("Bayesian run failed; falling back to Fourier deconvolution for robustness.")
                params_retry = params.copy()
                params_retry["deconv_mode"] = "fourier"
                params_retry["filter_name"] = params_retry.get("filter_name", "hann")
                params_retry["filter_range"] = params_retry.get("filter_range", 0.9)
                try:
                    run_evaluation_test(name + "_fourier", params_retry, evaluation_module="standard_module")
                    print(f"{name} fallback completed as {name}_fourier.")
                    continue
                except Exception as e3:
                    print(f"Fourier fallback for {name} also failed: {e3}")

            print(f"All attempts for {name} exhausted.")

    print("All runs complete. Outputs are under: tests/output/user_voltage_test")



if __name__ == "__main__":
    main()
