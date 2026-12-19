import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from carbon_utils import CarbonMeasurement, carbon_roi_metrics, combined_emissions, save_json, sha256_file
from model import SpectralDenoiser

SAMPLE_RATE = 8000
CLIP_LENGTH = 256
N_FREQ = CLIP_LENGTH // 2 + 1
TEST_SIZE = 1000
WINDOW = np.hanning(CLIP_LENGTH)
EPSILON = 1e-12
SPLITS = {
    "train": (2048, 1729),
    "validation": (256, 2729),
    "test": (TEST_SIZE, 3729),
}


def _generate_clean(rng, count):
    time_axis = np.arange(CLIP_LENGTH, dtype=np.float64) / SAMPLE_RATE
    clean = np.zeros((count, CLIP_LENGTH), dtype=np.float64)
    for index in range(count):
        fundamental = rng.uniform(240.0, 980.0)
        harmonic_count = int(rng.integers(2, 6))
        harmonics = np.arange(1, harmonic_count + 1, dtype=np.float64)
        frequencies = fundamental * harmonics
        valid = frequencies < SAMPLE_RATE / 2.0
        frequencies = frequencies[valid]
        harmonics = harmonics[valid]
        phases = rng.uniform(0.0, 2.0 * np.pi, size=len(frequencies))
        amplitudes = rng.uniform(0.5, 1.0, size=len(frequencies)) / np.power(harmonics, 0.65)
        envelope_frequency = rng.uniform(2.0, 7.0)
        envelope_phase = rng.uniform(0.0, 2.0 * np.pi)
        envelope = 0.8 + 0.2 * np.sin(2.0 * np.pi * envelope_frequency * time_axis + envelope_phase)
        signal = np.sum(
            amplitudes[:, None] * np.sin(2.0 * np.pi * frequencies[:, None] * time_axis + phases[:, None]),
            axis=0,
        )
        signal *= envelope
        clean[index] = signal / (np.sqrt(np.mean(signal**2)) + EPSILON) * 0.2
    return clean


@lru_cache(maxsize=None)
def load_split(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    count, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    clean = _generate_clean(rng, count)
    noisy_snr_db = rng.uniform(-5.0, 7.5, size=count)
    noise = rng.normal(0.0, 1.0, size=clean.shape)
    noise /= np.sqrt(np.mean(noise**2, axis=1, keepdims=True)) + EPSILON
    clean_rms = np.sqrt(np.mean(clean**2, axis=1, keepdims=True))
    noise *= clean_rms / np.power(10.0, noisy_snr_db[:, None] / 20.0)
    noisy = clean + noise
    return {
        "clean": clean,
        "noisy": noisy,
        "noisy_snr_db": noisy_snr_db,
    }


def spectrum_from_audio(audio):
    return np.fft.rfft(audio * WINDOW, axis=1)


def features_from_spectrum(spectrum):
    return np.log1p(100.0 * np.abs(spectrum)) / 5.0


def ideal_ratio_mask(clean, noisy):
    clean_magnitude = np.abs(spectrum_from_audio(clean))
    noisy_magnitude = np.abs(spectrum_from_audio(noisy))
    return np.clip(clean_magnitude / (noisy_magnitude + 1e-8), 0.0, 1.0)


def denoise_clips(model, noisy):
    spectrum = spectrum_from_audio(noisy)
    features = features_from_spectrum(spectrum)
    mask = model.predict_mask(features)
    return np.fft.irfft(spectrum * mask, n=CLIP_LENGTH, axis=1)


def snr_metrics(clean, noisy, estimate):
    clean_windowed = clean * WINDOW
    noisy_windowed = noisy * WINDOW
    signal_power = np.sum(clean_windowed**2, axis=1)
    estimate_error = np.sum((clean_windowed - estimate) ** 2, axis=1)
    noisy_error = np.sum((clean_windowed - noisy_windowed) ** 2, axis=1)
    output_snr = 10.0 * np.log10((signal_power + EPSILON) / (estimate_error + EPSILON))
    input_snr = 10.0 * np.log10((signal_power + EPSILON) / (noisy_error + EPSILON))
    improvement = output_snr - input_snr
    return {
        "snr_db": float(np.mean(output_snr)),
        "snr_std_db": float(np.std(output_snr)),
        "noisy_snr_db": float(np.mean(input_snr)),
        "snr_improvement_db": float(np.mean(improvement)),
        "snr_improvement_std_db": float(np.std(improvement)),
        "test_clips": int(len(clean)),
    }


def evaluate_model(model_path, repeats):
    with CarbonMeasurement("eval_setup") as setup_carbon:
        model = SpectralDenoiser.load(model_path)
        split = load_split("test")
    first_estimate = None
    with CarbonMeasurement("inference_1000_clips") as inference_carbon:
        for repeat in range(repeats):
            estimate = denoise_clips(model, split["noisy"])
            if repeat == 0:
                first_estimate = estimate.copy()
    inference = inference_carbon.summary()
    with CarbonMeasurement("eval_metrics") as metrics_carbon:
        metrics = snr_metrics(split["clean"], split["noisy"], first_estimate)
    setup = setup_carbon.summary()
    metric_measurement = metrics_carbon.summary()
    evaluation_total = combined_emissions([setup, inference, metric_measurement])
    inference_per_1000 = None
    energy_per_1000 = None
    if inference["emissions_g"] is not None:
        inference_per_1000 = float(inference["emissions_g"] / repeats)
    if inference["energy_kwh"] is not None:
        energy_per_1000 = float(inference["energy_kwh"] / repeats)
    return {
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "eval_sha256": sha256_file(__file__),
        "model": model.architecture(),
        "metrics": metrics,
        "inference": {
            "clips_per_repeat": int(len(split["noisy"])),
            "repeats": int(repeats),
            "total_inferences": int(len(split["noisy"]) * repeats),
            "emissions_g_per_1000": inference_per_1000,
            "energy_kwh_per_1000": energy_per_1000,
            "throughput_clips_per_s": float(len(split["noisy"]) * repeats / inference["duration_s"]),
            "measurement": inference,
        },
        "evaluation_total": {
            **evaluation_total,
            "setup": setup,
            "metrics": metric_measurement,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    result = evaluate_model(args.model, args.repeats)
    save_json(args.output, result)
    print(json.dumps({
        "output": str(Path(args.output)),
        "metrics": result["metrics"],
        "emissions_g_per_1000": result["inference"]["emissions_g_per_1000"],
        "throughput_clips_per_s": result["inference"]["throughput_clips_per_s"],
        "power_source": result["inference"]["measurement"]["power_source"],
    }, indent=2))


if __name__ == "__main__":
    main()
