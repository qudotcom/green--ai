import hashlib
import json
import time
from pathlib import Path

from codecarbon import OfflineEmissionsTracker


class CarbonMeasurement:
    def __init__(self, project_name):
        self.project_name = project_name
        self.tracker = None
        self.started_at = None
        self._summary = None

    def __enter__(self):
        self.started_at = time.perf_counter()
        self.tracker = OfflineEmissionsTracker(
            project_name=self.project_name,
            country_iso_code="FRA",
            output_methods=[],
            log_level="error",
            measure_power_secs=1,
            allow_multiple_runs=True,
        )
        self.tracker.start()
        return self

    def __exit__(self, exception_type, exception, traceback):
        emissions_kg = self.tracker.stop()
        wall_duration = time.perf_counter() - self.started_at
        data = self.tracker.final_emissions_data
        emissions_g = None if emissions_kg is None else float(emissions_kg * 1000.0)
        energy_kwh = None if data is None else float(data.energy_consumed)
        rapl_available = Path("/sys/class/powercap/intel-rapl").exists()
        self._summary = {
            "project_name": self.project_name,
            "emissions_g": emissions_g,
            "energy_kwh": energy_kwh,
            "duration_s": float(wall_duration),
            "tracker_duration_s": None if data is None else float(data.duration),
            "cpu_energy_kwh": None if data is None else float(data.cpu_energy),
            "ram_energy_kwh": None if data is None else float(data.ram_energy),
            "gpu_energy_kwh": None if data is None else float(data.gpu_energy),
            "cpu_power_w": None if data is None else float(data.cpu_power),
            "ram_power_w": None if data is None else float(data.ram_power),
            "cpu_utilization_percent": None if data is None else float(data.cpu_utilization_percent),
            "tracking_mode": None if data is None else str(data.tracking_mode),
            "power_source": "rapl" if rapl_available else "codecarbon_cpu_load_tdp_estimate",
            "cpu_model": None if data is None else str(data.cpu_model),
            "cpu_count": None if data is None else int(data.cpu_count),
            "country_iso_code": "FRA",
            "codecarbon_version": None if data is None else str(data.codecarbon_version),
            "carbon_intensity_g_per_kwh": (
                None
                if not energy_kwh or emissions_g is None
                else float(emissions_g / energy_kwh)
            ),
        }
        return False

    def summary(self):
        if self._summary is None:
            raise RuntimeError("Carbon measurement has not finished")
        return dict(self._summary)


def combined_emissions(measurements):
    values = [measurement["emissions_g"] for measurement in measurements]
    energies = [measurement["energy_kwh"] for measurement in measurements]
    if any(value is None for value in values + energies):
        return {"emissions_g": None, "energy_kwh": None}
    return {
        "emissions_g": float(sum(values)),
        "energy_kwh": float(sum(energies)),
    }


def carbon_roi_metrics(dev_emissions_g, inference_emissions_g, baseline_inference_emissions_g, is_baseline=False):
    if is_baseline:
        return {
            "delta_e_inf_g_per_1000": 0.0,
            "break_even_inferences": None,
            "carbon_roi_1m_percent": None,
        }
    if dev_emissions_g is None or inference_emissions_g is None or baseline_inference_emissions_g is None:
        return {
            "delta_e_inf_g_per_1000": None,
            "break_even_inferences": None,
            "carbon_roi_1m_percent": None,
        }
    delta = float(baseline_inference_emissions_g - inference_emissions_g)
    result = {
        "delta_e_inf_g_per_1000": delta,
        "break_even_inferences": None,
        "carbon_roi_1m_percent": None,
    }
    if delta > 0.0 and dev_emissions_g > 0.0:
        result["break_even_inferences"] = float(dev_emissions_g / delta * 1000.0)
        result["carbon_roi_1m_percent"] = float(
            ((1000.0 * delta) - dev_emissions_g) / dev_emissions_g * 100.0
        )
    return result


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
