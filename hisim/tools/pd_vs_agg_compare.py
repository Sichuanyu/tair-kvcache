"""Flexible HiSim comparison: aggregated vs PD disaggregation.

Compares aggregate (single-pool) vs disaggregated (prefill/decode split) 
scheduling with configurable hardware, parallelism parameters, workload, and KV transfer 
parameters. Both modes use the exact same workload and _AnalyticPredictor 
calibration, so any throughput / latency delta is purely architectural.

AGG mode: ONE replica at user-specified TP/DP/PP/EP, prefill→decode serial per request.
PD mode:  separate prefill and decode roles with user-specified parallelism per role, 
          driven by BackendA.

Configuration is loaded from a JSONL file with structure:

  {
    "workload": {"requests": 32, "burst": true, "model": "llama7b"},
    "agg": {"device": "h100_sxm", "tp": 8, "dp": 1, "pp": 1, "ep": 1},
    "pd": {
      "prefill": {"device": "h100_sxm", "tp": 4, "dp": 1, "pp": 1, "ep": 1},
      "decode": {"device": "h100_sxm", "tp": 4, "dp": 1, "pp": 1, "ep": 1},
      "bw_gbps": 100.0,
      "latency_us": 10.0
    },
    "dtype": "fp16",
    "backend_version": "0.5.10"
  }

Usage:
  # Generate sample config
    /home/cjia/projects/tair-kvcache/venv/bin/python hisim/tools/pd_vs_agg_compare.py --generate-sample config.jsonl

  # Run comparison
  PYTHONPATH=hisim/src:../aiconfigurator/src \\
        /home/cjia/projects/tair-kvcache/venv/bin/python hisim/tools/pd_vs_agg_compare.py config.jsonl

Examples:
  # H100 baseline: AGG TP=8 vs PD TP=4+4
  {
    "workload": {"requests": 32, "burst": true, "model": "llama7b"},
    "agg": {"device": "h100_sxm", "tp": 8},
    "pd": {
      "prefill": {"device": "h100_sxm", "tp": 4},
      "decode": {"device": "h100_sxm", "tp": 4},
      "bw_gbps": 100.0,
      "latency_us": 10.0
    }
  }

  # H20 baseline: AGG TP=4 vs PD TP=2+2
  {
    "workload": {"requests": 32, "burst": true, "model": "llama7b"},
    "agg": {"device": "h20_sxm", "tp": 4},
    "pd": {
      "prefill": {"device": "h20_sxm", "tp": 2},
      "decode": {"device": "h20_sxm", "tp": 2}
    }
  }

  # Heterogeneous: H100 prefill + H20 decode with DP
  {
    "workload": {"requests": 32, "burst": true, "model": "llama70b"},
    "agg": {"device": "h100_sxm", "tp": 8, "dp": 2},
    "pd": {
      "prefill": {"device": "h100_sxm", "tp": 4, "dp": 2},
      "decode": {"device": "h20_sxm", "tp": 4, "dp": 2}
    }
  }
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from hisim.spec import DataType, ModelInfo
from hisim.simulation.types import SchedulerConfig
from hisim.simulation.pd_config import (
    BandwidthTransferConfig,
    DisaggConfig,
    RolePredictorConfig,
)
from hisim.simulation.pd_factory import DisaggPredictors, build_disagg
from hisim.simulation.pd_backend_a import BackendA
from hisim.simulation.pd_runtime import (
    admit_prefill_batch_latency,
    decode_batch_latency,
    drain_kv_ready_and_admit_decode,
    finalize_prefill_batch,
)
from hisim.simulation.pd_types import PDRequestState, RequestPhase
try:
    from hisim.time_predictor import AIConfiguratorTimePredictor, FakeRequest, ScheduleBatch
except Exception:
    AIConfiguratorTimePredictor = None
    FakeRequest = None
    ScheduleBatch = None

# Reuse the SAME analytic predictor that pd_demo ships so the two modes use
# identical per-token / per-step coefficients.
from pd_demo import _AnalyticPredictor, _hw_factory  # type: ignore


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WorkloadConfig:
    """Workload configuration."""
    requests: int = 32
    burst: bool = True
    model: str = "llama7b"
    input_lens: list[int] | None = None
    output_lens: list[int] | None = None


@dataclass
class ParallelismConfig:
    """Parallelism settings for a role."""
    device: str = "h100_sxm"
    gpu_count: int = 8
    tp: int = 1
    dp: int = 1
    pp: int = 1
    ep: int = 1


@dataclass
class PdConfig:
    """PD disaggregation configuration."""
    prefill: ParallelismConfig | None = None
    decode: ParallelismConfig | None = None
    bw_gbps: float = 100.0
    latency_us: float = 10.0
    decode_queue_mode: str = "single_replica"


@dataclass
class AicPrecheckConfig:
    """Optional AIC predictor availability precheck at config-load time."""
    enabled: bool = False
    database_mode: str = "HYBRID"
    database_path: str | None = None


@dataclass
class ComparisonConfig:
    """Full comparison configuration."""
    workload: WorkloadConfig
    agg: ParallelismConfig
    pd: PdConfig
    aic_precheck: AicPrecheckConfig = field(default_factory=AicPrecheckConfig)
    dtype: str = "fp16"
    backend_version: str = "0.5.10"

    @staticmethod
    def from_jsonl(path: str | Path) -> "ComparisonConfig":
        """Load configuration from JSONL file."""
        with open(path) as f:
            data = json.load(f)
        
        wl = data.get("workload", {})
        workload = WorkloadConfig(
            requests=wl.get("requests", 32),
            burst=wl.get("burst", True),
            model=wl.get("model", "llama7b"),
            input_lens=wl.get("input_lens"),
            output_lens=wl.get("output_lens"),
        )
        
        agg_cfg = data.get("agg", {})
        agg = ParallelismConfig(
            device=agg_cfg.get("device", "h100_sxm"),
            gpu_count=agg_cfg.get("gpu_count", 8),
            tp=agg_cfg.get("tp", 8),
            dp=agg_cfg.get("dp", 1),
            pp=agg_cfg.get("pp", 1),
            ep=agg_cfg.get("ep", 1),
        )
        
        pd_data = data.get("pd", {})
        prefill_cfg = pd_data.get("prefill", {})
        prefill = ParallelismConfig(
            device=prefill_cfg.get("device", "h100_sxm"),
            gpu_count=prefill_cfg.get("gpu_count", 8),
            tp=prefill_cfg.get("tp", 4),
            dp=prefill_cfg.get("dp", 1),
            pp=prefill_cfg.get("pp", 1),
            ep=prefill_cfg.get("ep", 1),
        )
        
        decode_cfg = pd_data.get("decode", {})
        decode = ParallelismConfig(
            device=decode_cfg.get("device", "h100_sxm"),
            gpu_count=decode_cfg.get("gpu_count", 8),
            tp=decode_cfg.get("tp", 4),
            dp=decode_cfg.get("dp", 1),
            pp=decode_cfg.get("pp", 1),
            ep=decode_cfg.get("ep", 1),
        )
        
        pd = PdConfig(
            prefill=prefill,
            decode=decode,
            bw_gbps=pd_data.get("bw_gbps", 100.0),
            latency_us=pd_data.get("latency_us", 10.0),
            decode_queue_mode=pd_data.get("decode_queue_mode", "single_replica"),
        )

        aic_data = data.get("aic_precheck", {})
        aic_precheck = AicPrecheckConfig(
            enabled=aic_data.get("enabled", False),
            database_mode=aic_data.get("database_mode", "HYBRID"),
            database_path=aic_data.get("database_path"),
        )
        
        cfg = ComparisonConfig(
            workload=workload,
            agg=agg,
            pd=pd,
            aic_precheck=aic_precheck,
            dtype=data.get("dtype", "fp16"),
            backend_version=data.get("backend_version", "0.5.10"),
        )
        
        # Validate configuration on load
        validator = ConfigValidator()
        validator.validate(cfg)
        
        return cfg

    def to_jsonl(self, path: str | Path) -> None:
        """Save configuration to JSONL file."""
        data = {
            "workload": {
                "requests": self.workload.requests,
                "burst": self.workload.burst,
                "model": self.workload.model,
                "input_lens": self.workload.input_lens,
                "output_lens": self.workload.output_lens,
            },
            "agg": {
                "device": self.agg.device,
                "gpu_count": self.agg.gpu_count,
                "tp": self.agg.tp,
                "dp": self.agg.dp,
                "pp": self.agg.pp,
                "ep": self.agg.ep,
            },
            "pd": {
                "prefill": {
                    "device": self.pd.prefill.device,
                    "gpu_count": self.pd.prefill.gpu_count,
                    "tp": self.pd.prefill.tp,
                    "dp": self.pd.prefill.dp,
                    "pp": self.pd.prefill.pp,
                    "ep": self.pd.prefill.ep,
                } if self.pd.prefill else {},
                "decode": {
                    "device": self.pd.decode.device,
                    "gpu_count": self.pd.decode.gpu_count,
                    "tp": self.pd.decode.tp,
                    "dp": self.pd.decode.dp,
                    "pp": self.pd.decode.pp,
                    "ep": self.pd.decode.ep,
                } if self.pd.decode else {},
                "bw_gbps": self.pd.bw_gbps,
                "latency_us": self.pd.latency_us,
                "decode_queue_mode": self.pd.decode_queue_mode,
            },
            "aic_precheck": {
                "enabled": self.aic_precheck.enabled,
                "database_mode": self.aic_precheck.database_mode,
                "database_path": self.aic_precheck.database_path,
            },
            "dtype": self.dtype,
            "backend_version": self.backend_version,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def create_sample_configs() -> dict[str, ComparisonConfig]:
    """Create sample configurations for common scenarios."""
    return {
        "h100_baseline": ComparisonConfig(
            workload=WorkloadConfig(requests=32, burst=True, model="llama7b"),
            agg=ParallelismConfig(device="h100_sxm", gpu_count=8, tp=8),
            pd=PdConfig(
                prefill=ParallelismConfig(device="h100_sxm", gpu_count=4, tp=4),
                decode=ParallelismConfig(device="h100_sxm", gpu_count=4, tp=4),
                bw_gbps=100.0,
                latency_us=10.0,
            ),
        ),
        "h20_baseline": ComparisonConfig(
            workload=WorkloadConfig(requests=32, burst=True, model="llama7b"),
            agg=ParallelismConfig(device="h20_sxm", gpu_count=4, tp=4),
            pd=PdConfig(
                prefill=ParallelismConfig(device="h20_sxm", gpu_count=2, tp=2),
                decode=ParallelismConfig(device="h20_sxm", gpu_count=2, tp=2),
            ),
        ),
        "heterogeneous": ComparisonConfig(
            workload=WorkloadConfig(requests=32, burst=True, model="llama70b"),
            agg=ParallelismConfig(device="h100_sxm", gpu_count=16, tp=8, dp=2),
            pd=PdConfig(
                prefill=ParallelismConfig(device="h100_sxm", gpu_count=8, tp=4, dp=2),
                decode=ParallelismConfig(device="h20_sxm", gpu_count=8, tp=4, dp=2),
            ),
        ),
        "with_pipeline_parallelism": ComparisonConfig(
            workload=WorkloadConfig(requests=16, burst=True, model="llama70b"),
            agg=ParallelismConfig(device="h100_sxm", gpu_count=8, tp=4, pp=2),
            pd=PdConfig(
                prefill=ParallelismConfig(device="h100_sxm", gpu_count=4, tp=2, pp=2),
                decode=ParallelismConfig(device="h100_sxm", gpu_count=4, tp=2, pp=2),
            ),
        ),
    }


def create_invalid_configs_for_testing() -> dict[str, dict]:
    """Create invalid configurations for testing validation. These should be rejected."""
    return {
        # Phase 1 errors
        "invalid_device": {
            "workload": {"requests": 32, "burst": True, "model": "llama7b"},
            "agg": {"device": "b100_sxm", "gpu_count": 8, "tp": 8},  # Invalid device
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        },
        "invalid_model": {
            "workload": {"requests": 32, "burst": True, "model": "gpt-large"},  # Invalid model
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        },
        "tp_exceeds_device_max": {
            "workload": {"requests": 32, "burst": True, "model": "llama7b"},
            "agg": {"device": "h20_sxm", "gpu_count": 8, "tp": 8},  # H20 max is 4
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        },
        "negative_requests": {
            "workload": {"requests": -5, "burst": True, "model": "llama7b"},  # Invalid
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        },
        "invalid_dtype": {
            "workload": {"requests": 32, "burst": True, "model": "llama7b"},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
            "dtype": "bf16",  # Not supported
        },
        # Phase 2 errors
        "tp_dp_pp_product_too_large": {
            "workload": {"requests": 32, "burst": True, "model": "llama70b"},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8, "dp": 8, "pp": 2},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 8, "tp": 4},
            },
        },
        "two_h100_tp4_invalid": {
            "workload": {"requests": 32, "burst": True, "model": "llama7b"},
            "agg": {"device": "h100_sxm", "gpu_count": 2, "tp": 4},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 2, "tp": 2},
                "decode": {"device": "h100_sxm", "gpu_count": 2, "tp": 2},
            },
        },
        "aic_missing_perf_db": {
            "workload": {"requests": 8, "burst": True, "model": "llama7b"},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 4, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 4, "tp": 4},
            },
            "aic_precheck": {
                "enabled": True,
                "database_mode": "SILICON"
            },
            "backend_version": "0.5.10"
        },
        "invalid_decode_queue_mode": {
            "workload": {"requests": 8, "burst": True, "model": "llama7b"},
            "agg": {"device": "h100_sxm", "gpu_count": 8, "tp": 8},
            "pd": {
                "prefill": {"device": "h100_sxm", "gpu_count": 4, "tp": 4},
                "decode": {"device": "h100_sxm", "gpu_count": 4, "tp": 4},
                "decode_queue_mode": "round_robin",
            },
            "backend_version": "0.5.10"
        },
    }


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------

class ConfigValidationError(Exception):
    """Configuration validation error with detailed context."""
    def __init__(self, errors: list[str]):
        self.errors = errors
        msg = "\n".join([f"  - {e}" for e in errors])
        super().__init__(f"Configuration validation failed:\n{msg}")


class ConfigValidator:
    """Validates configuration for correctness and feasibility.
    
    Phase 1: Basic structure, device support, and parameter ranges.
    Phase 2: Advanced constraints (parallelism combinations, heterogeneous compatibility).
    """
    
    def __init__(self):
        # Supported devices (match those in pd_demo._hw_factory)
        self.supported_devices = {"h100_sxm", "h20_sxm", "a100_sxm", "h200_sxm"}
        self.supported_models = set(MODELS.keys())
        
        # Device-specific constraints
        self.device_constraints = {
            "h100_sxm": {"max_tp": 8, "gpu_memory_gb": 80},
            "h20_sxm": {"max_tp": 4, "gpu_memory_gb": 141},
            "a100_sxm": {"max_tp": 8, "gpu_memory_gb": 80},
            "h200_sxm": {"max_tp": 8, "gpu_memory_gb": 141},
        }
    
    def validate(self, cfg: ComparisonConfig) -> None:
        """Validate configuration. Raises ConfigValidationError if invalid."""
        errors = []
        
        # Phase 1: Basic validation
        errors.extend(self._validate_workload(cfg.workload))
        
        # Model validation (needed for other checks)
        if cfg.workload.model not in self.supported_models:
            errors.append(
                f"workload.model '{cfg.workload.model}' not in supported models: "
                f"{sorted(self.supported_models)}"
            )
        
        # Device and basic parameter validation
        errors.extend(self._validate_parallelism(cfg.agg, "agg"))
        errors.extend(self._validate_parallelism(cfg.pd.prefill, "pd.prefill"))
        errors.extend(self._validate_parallelism(cfg.pd.decode, "pd.decode"))
        
        # KV transfer validation
        errors.extend(self._validate_kv_transfer(cfg.pd))
        
        # Dtype validation
        errors.extend(self._validate_dtype(cfg.dtype))
        
        # Phase 2: Advanced validation (only if Phase 1 passed)
        if not errors:
            errors.extend(self._validate_parallelism_product(cfg.agg, "agg"))
            errors.extend(self._validate_parallelism_product(cfg.pd.prefill, "pd.prefill"))
            errors.extend(self._validate_parallelism_product(cfg.pd.decode, "pd.decode"))
            errors.extend(self._validate_pd_consistency(cfg))
            errors.extend(self._validate_aic_predictor_availability(cfg))
        
        if errors:
            raise ConfigValidationError(errors)
    
    def _validate_workload(self, wl: WorkloadConfig) -> list[str]:
        """Validate workload configuration."""
        errors = []
        
        if wl.requests <= 0:
            errors.append(f"workload.requests must be > 0, got {wl.requests}")
        
        if wl.requests > 10000:
            errors.append(f"workload.requests > 10000 not supported, got {wl.requests}")
        
        return errors
    
    def _validate_parallelism(self, cfg: ParallelismConfig, path: str) -> list[str]:
        """Validate device and parallelism parameters."""
        errors = []
        
        # Device validation
        if cfg.device not in self.supported_devices:
            errors.append(
                f"{path}.device '{cfg.device}' not supported. "
                f"Supported devices: {sorted(self.supported_devices)}"
            )
            return errors  # Skip other checks if device invalid
        
        # Parallelism parameter validation
        if cfg.gpu_count <= 0:
            errors.append(f"{path}.gpu_count must be > 0, got {cfg.gpu_count}")

        for param in ["tp", "dp", "pp", "ep"]:
            val = getattr(cfg, param)
            if val <= 0:
                errors.append(f"{path}.{param} must be > 0, got {val}")
        
        # Device-specific constraints
        if cfg.device in self.device_constraints:
            max_tp = self.device_constraints[cfg.device]["max_tp"]
            if cfg.tp > max_tp:
                errors.append(
                    f"{path}.tp={cfg.tp} exceeds device maximum {max_tp} "
                    f"for {cfg.device}"
                )
        
        return errors
    
    def _validate_parallelism_product(self, cfg: ParallelismConfig, path: str) -> list[str]:
        """Phase 2: Validate topology feasibility from declared GPU count."""
        errors = []

        # TP cannot exceed available GPUs in this role/system.
        if cfg.tp > cfg.gpu_count:
            errors.append(
                f"{path}.tp={cfg.tp} exceeds available gpu_count={cfg.gpu_count}"
            )

        # Without explicit oversubscription controls, require TP*DP*PP <= gpu_count.
        product = cfg.tp * cfg.dp * cfg.pp
        if product > cfg.gpu_count:
            errors.append(
                f"{path}: tp*dp*pp={product} exceeds gpu_count={cfg.gpu_count} "
                f"(TP={cfg.tp}, DP={cfg.dp}, PP={cfg.pp})"
            )
        
        return errors
    
    def _validate_pd_consistency(self, cfg: ComparisonConfig) -> list[str]:
        """Phase 2: Validate PD configuration consistency and compatibility."""
        errors = []
        
        # For heterogeneous setups with different devices, warn if TP differs significantly
        if cfg.pd.prefill.device != cfg.pd.decode.device:
            # This is allowed, but check for obvious misconfigurations
            prefill_device = cfg.pd.prefill.device
            decode_device = cfg.pd.decode.device
            
            # Both devices should have compatible performance characteristics
            # (e.g., both in same generation)
            if ("h100" in prefill_device) != ("h100" in decode_device):
                if ("h20" in prefill_device) != ("h20" in decode_device):
                    # Allow H100+H20 or H20+A100 combinations, but flag unusual ones
                    if ("a100" not in prefill_device) and ("a100" not in decode_device):
                        # Only warn if mixing old and new generations
                        if ("h100" in prefill_device and "a100" in decode_device) or \
                           ("a100" in prefill_device and "h100" in decode_device):
                            pass  # This is OK
        
        # Check that prefill and decode roles have non-zero replica count
        if cfg.pd.prefill is None or cfg.pd.decode is None:
            errors.append("pd.prefill and pd.decode must both be specified")
        
        return errors
    
    def _validate_kv_transfer(self, pd: PdConfig) -> list[str]:
        """Validate KV transfer configuration."""
        errors = []
        
        if pd.bw_gbps <= 0:
            errors.append(f"pd.bw_gbps must be > 0, got {pd.bw_gbps}")
        
        if pd.bw_gbps > 10000:
            errors.append(f"pd.bw_gbps seems unreasonably high: {pd.bw_gbps} GB/s")
        
        if pd.latency_us < 0:
            errors.append(f"pd.latency_us must be >= 0, got {pd.latency_us}")
        
        if pd.latency_us > 100000:
            errors.append(f"pd.latency_us seems unreasonably high: {pd.latency_us} us")

        allowed_decode_queue_modes = {"single_replica", "per_replica_queue"}
        if pd.decode_queue_mode not in allowed_decode_queue_modes:
            errors.append(
                "pd.decode_queue_mode must be one of "
                f"{sorted(allowed_decode_queue_modes)}, got {pd.decode_queue_mode!r}"
            )
        
        return errors
    
    def _validate_dtype(self, dtype: str) -> list[str]:
        """Validate data type."""
        valid_dtypes = {"fp16", "fp32", "fp8"}
        if dtype not in valid_dtypes:
            return [f"dtype '{dtype}' not in {sorted(valid_dtypes)}"]
        return []

    def _validate_aic_predictor_availability(self, cfg: ComparisonConfig) -> list[str]:
        """Optional: probe AIC predictor initialization to catch missing perf-db support early."""
        errors = []
        if not cfg.aic_precheck.enabled:
            return errors

        if AIConfiguratorTimePredictor is None:
            return [
                "aic_precheck.enabled=true but AIConfiguratorTimePredictor is not importable in this environment"
            ]

        dtype_map = {
            "fp16": DataType.FP16,
            "fp32": DataType.FP32,
            "fp8": DataType.FP8,
        }
        dt = dtype_map.get(cfg.dtype, DataType.FP16)

        model = get_model(cfg.workload.model)

        def _probe(role_name: str, role_cfg: ParallelismConfig) -> None:
            hw = _hw_factory(role_cfg.device)
            sched = SchedulerConfig(
                model=model,
                tp_size=role_cfg.tp,
                dp_size=role_cfg.dp,
                pp_size=role_cfg.pp,
                ep_size=role_cfg.ep,
                data_type=dt,
                kv_cache_data_type=dt,
                backend_name="sglang",
                backend_version=cfg.backend_version,
            )
            try:
                pred = AIConfiguratorTimePredictor(
                    model,
                    hw=hw,
                    config=sched,
                    database_path=cfg.aic_precheck.database_path,
                    database_mode=cfg.aic_precheck.database_mode,
                )
                # Run one tiny probe to force DB/session path.
                if FakeRequest is not None and ScheduleBatch is not None:
                    _ = pred.predict_infer_time(ScheduleBatch([FakeRequest(16, 0)]))
            except Exception as e:
                errors.append(
                    f"AIC precheck failed for {role_name} ({role_cfg.device}, TP={role_cfg.tp}, "
                    f"DP={role_cfg.dp}, PP={role_cfg.pp}, backend={cfg.backend_version}): {e}"
                )

        _probe("agg", cfg.agg)
        _probe("pd.prefill", cfg.pd.prefill)
        _probe("pd.decode", cfg.pd.decode)
        return errors


# ---------------------------------------------------------------------------
# Configurable model presets
# ---------------------------------------------------------------------------

MODELS = {
    "llama7b": ModelInfo(
        hidden_size=4096,
        num_attention_heads=32,
        num_hidden_layers=32,
        vocab_size=32000,
        num_key_value_heads=8,
        head_dim=128,
        num_full_attention=32,
        model_type="llama",
        name="llama-7b-ish",
    ),
    "llama13b": ModelInfo(
        hidden_size=5120,
        num_attention_heads=40,
        num_hidden_layers=40,
        vocab_size=32000,
        num_key_value_heads=10,
        head_dim=128,
        num_full_attention=40,
        model_type="llama",
        name="llama-13b-ish",
    ),
    "llama70b": ModelInfo(
        hidden_size=8192,
        num_attention_heads=64,
        num_hidden_layers=80,
        vocab_size=128000,
        num_key_value_heads=8,
        head_dim=128,
        num_full_attention=80,
        model_type="llama",
        name="llama-70b-ish",
    ),
    "qwen8b": ModelInfo(
        hidden_size=4096,
        num_attention_heads=32,
        num_hidden_layers=36,
        vocab_size=151936,
        num_key_value_heads=8,
        head_dim=128,
        num_full_attention=36,
        model_type="qwen3",
        name="qwen3-8b-ish",
    ),
}

def get_model(model_name: str) -> ModelInfo:
    """Get a preset model or raise error."""
    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(MODELS.keys())}"
        )
    return MODELS[model_name]


# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------

def make_workload(n: int, burst: bool, input_lens: list[int] = None,
                  output_lens: list[int] = None) -> list[PDRequestState]:
    """Generate workload with configurable input/output lengths."""
    if input_lens is None:
        input_lens = [256, 512, 1024, 768, 2048, 384, 1536, 640, 320, 1280]
    if output_lens is None:
        output_lens = [64, 128, 32, 96, 48, 80, 64, 128, 96, 48]
    
    reqs: list[PDRequestState] = []
    for i in range(n):
        reqs.append(PDRequestState(
            rid=f"r{i}",
            arrival_time=0.0 if burst else i * 0.002,
            phase=RequestPhase.WAITING_PREFILL,
            input_length=input_lens[i % len(input_lens)],
            output_length=output_lens[i % len(output_lens)],
        ))
    return reqs


# ---------------------------------------------------------------------------
# AGG simulator: ONE replica at user-specified TP, prefill→decode serial per 
# request, with FCFS over arriving requests. No KV transfer (co-located).
# ---------------------------------------------------------------------------

@dataclass
class AggResult:
    rid: str
    arrival: float
    start: float
    prefill_done: float
    finish: float


def run_agg(reqs: list[PDRequestState], model: ModelInfo, device: str,
            tp: int, dp: int = 1, pp: int = 1, ep: int = 1,
            data_type: DataType = DataType.FP16,
            backend_version: str = "0.5.10") -> tuple[list[AggResult], float]:
    """Run aggregated single-pool scheduler with configurable parallelism."""
    hw = _hw_factory(device)
    cfg = SchedulerConfig(
        model=model, tp_size=tp, dp_size=dp, pp_size=pp, ep_size=ep,
        data_type=data_type, kv_cache_data_type=data_type,
        backend_name="sglang", backend_version=backend_version,
    )
    pred = _AnalyticPredictor(model, hw, cfg)

    clock = 0.0
    results: list[AggResult] = []
    for r in sorted(reqs, key=lambda x: x.arrival_time):
        start = max(clock, r.arrival_time)
        p_lat = pred.predict_prefill_seconds(r.input_length)
        prefill_done = start + p_lat
        # Decode: r.output_length steps, batch=1, past_kv grows
        t = prefill_done
        past = r.input_length
        for _ in range(r.output_length):
            t += pred.predict_decode_seconds(batch_size=1, past_kv_length=past)
            past += 1
        finish = t
        results.append(AggResult(r.rid, r.arrival_time, start, prefill_done, finish))
        clock = finish
    makespan = max(r.finish for r in results)
    return results, makespan


# ---------------------------------------------------------------------------
# PD simulator: reuse pd_demo's BackendA loop
# ---------------------------------------------------------------------------

def run_pd(reqs: list[PDRequestState], model: ModelInfo, 
           prefill_device: str, prefill_tp: int, 
           decode_device: str, decode_tp: int,
           prefill_dp: int = 1, 
           prefill_pp: int = 1, prefill_ep: int = 1,
           decode_dp: int = 1,
           decode_pp: int = 1, decode_ep: int = 1,
           bw_gbps: float = 100.0, latency_us: float = 10.0,
           decode_queue_mode: str = "single_replica",
           data_type: DataType = DataType.FP16,
           backend_version: str = "0.5.10") -> tuple[list[PDRequestState], float, dict, dict]:
    """Run disaggregated prefill+decode scheduler with configurable parallelism per role."""
    import heapq
    
    # Create base scheduler config
    base_sched = SchedulerConfig(
        model=model, tp_size=1, pp_size=1, dp_size=1, ep_size=1,
        data_type=data_type, kv_cache_data_type=data_type,
        backend_name="sglang", backend_version=backend_version,
    )
    
    cfg = DisaggConfig(
        enabled=True, backend="single_process",
        decode_queue_mode=decode_queue_mode,
        prefill=RolePredictorConfig(
            device_name=prefill_device, tp_size=prefill_tp, dp_size=prefill_dp,
            pp_size=prefill_pp, ep_size=prefill_ep,
            replicas=1, max_running_per_replica=8,
        ),
        decode=RolePredictorConfig(
            device_name=decode_device, tp_size=decode_tp, dp_size=decode_dp,
            pp_size=decode_pp, ep_size=decode_ep,
            replicas=1, max_running_per_replica=64,
        ),
        kv_transfer=BandwidthTransferConfig(bw_gbps=bw_gbps, latency_us=latency_us),
    )
    bundle: DisaggPredictors = build_disagg(
        model=model, base_sched_config=base_sched, disagg_config=cfg,
        predictor_factory=_AnalyticPredictor, hw_factory=_hw_factory,
    )
    backend = BackendA(bundle)
    decode_replicas = backend.decode_pool_size()

    events: list = []
    seq = 0
    def push(t, kind, payload):
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, payload))

    for r in reqs:
        push(r.arrival_time, "arrive", r)

    ttft: dict[str, float] = {}
    e2e: dict[str, float] = {}
    decode_inflight: dict[int, list] = {}
    pd_states = {r.rid: r for r in reqs}

    def _tick(now):
        drain_kv_ready_and_admit_decode(backend, now=now, capacity=10**6)
        in_flight = {r.rid for batch in decode_inflight.values() for r in batch}
        pending_dec = [
            s for s in pd_states.values()
            if s.phase == RequestPhase.RUNNING_DECODE and s.rid not in in_flight
        ]
        if not pending_dec:
            return
        idle = [i for i in range(decode_replicas) if i not in decode_inflight]
        if not idle:
            return
        buckets: list[list] = [[] for _ in idle]
        for j, req in enumerate(pending_dec):
            buckets[j % len(idle)].append(req)
        for slot, replica_idx in enumerate(idle):
            batch = buckets[slot]
            if not batch:
                continue
            lat = decode_batch_latency(backend, batch, now)
            end_t = now + lat
            decode_inflight[replica_idx] = batch
            for r in batch:
                if r.rid not in ttft:
                    ttft[r.rid] = end_t - r.arrival_time
            push(end_t, "decode_step_done", replica_idx)

    while events:
        now, _, kind, payload = heapq.heappop(events)
        if kind == "arrive":
            req = payload
            lat = admit_prefill_batch_latency(backend, [req], now)
            push(now + lat, "prefill_done", [req])
        elif kind == "prefill_done":
            batch = payload
            finalize_prefill_batch(backend, batch, now)
            for req in batch:
                push(req.kv_ready_time, "kv_ready", req)
        elif kind == "kv_ready":
            _tick(now)
        elif kind == "decode_step_done":
            replica_idx = payload
            batch = decode_inflight.pop(replica_idx, [])
            backend.on_decode_step_done_batch(batch, now)
            for r in batch:
                if r.phase == RequestPhase.FINISHED:
                    e2e[r.rid] = now - r.arrival_time
            _tick(now)

    makespan = max(e2e.get(r.rid, 0.0) + r.arrival_time for r in reqs)
    return reqs, makespan, ttft, e2e


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs2 = sorted(xs)
    k = max(0, min(len(xs2) - 1, int(round((p / 100) * (len(xs2) - 1)))))
    return xs2[k]


def report_agg(rs: list[AggResult], makespan: float, total_out: int,
               device: str, tp: int, dp: int = 1, pp: int = 1, ep: int = 1) -> dict:
    """Generate aggregate mode report."""
    e2e = [r.finish - r.arrival for r in rs]
    ttft = [r.prefill_done - r.arrival for r in rs]
    
    # Build parallelism string
    parallel_str = f"TP={tp}"
    if dp > 1:
        parallel_str += f" DP={dp}"
    if pp > 1:
        parallel_str += f" PP={pp}"
    if ep > 1:
        parallel_str += f" EP={ep}"
    
    return {
        "mode": f"AGG ({device}, {parallel_str}, 1 replica, P→D serial)",
        "requests": len(rs),
        "makespan_ms": makespan * 1000,
        "throughput_req_per_s": len(rs) / makespan if makespan > 0 else 0.0,
        "output_tok_per_s": total_out / makespan if makespan > 0 else 0.0,
        "ttft_mean_ms": statistics.mean(ttft) * 1000,
        "ttft_p99_ms": _pct(ttft, 99) * 1000,
        "e2e_mean_ms": statistics.mean(e2e) * 1000,
        "e2e_p99_ms": _pct(e2e, 99) * 1000,
    }


def report_pd(rs: list[PDRequestState], makespan: float, total_out: int,
              ttft: dict, e2e: dict,
              prefill_device: str, prefill_tp: int, 
              decode_device: str, decode_tp: int,
              prefill_dp: int = 1,
              prefill_pp: int = 1, prefill_ep: int = 1,
              decode_dp: int = 1,
              decode_pp: int = 1, decode_ep: int = 1) -> dict:
    """Generate PD disaggregation mode report."""
    finished = [r for r in rs if r.phase == RequestPhase.FINISHED]
    ttft_l = [ttft[r.rid] for r in finished if r.rid in ttft]
    e2e_l = [e2e[r.rid] for r in finished if r.rid in e2e]
    
    # Build parallelism strings
    prefill_str = f"TP={prefill_tp}"
    if prefill_dp > 1:
        prefill_str += f" DP={prefill_dp}"
    if prefill_pp > 1:
        prefill_str += f" PP={prefill_pp}"
    if prefill_ep > 1:
        prefill_str += f" EP={prefill_ep}"
    
    decode_str = f"TP={decode_tp}"
    if decode_dp > 1:
        decode_str += f" DP={decode_dp}"
    if decode_pp > 1:
        decode_str += f" PP={decode_pp}"
    if decode_ep > 1:
        decode_str += f" EP={decode_ep}"
    
    # Format mode string based on whether devices are same
    if prefill_device == decode_device:
        mode = f"PD ({prefill_device}, prefill:{prefill_str} + decode:{decode_str}, BackendA)"
    else:
        mode = f"PD (prefill:{prefill_device} {prefill_str} + decode:{decode_device} {decode_str}, BackendA)"
    
    return {
        "mode": mode,
        "requests": len(finished),
        "makespan_ms": makespan * 1000,
        "throughput_req_per_s": len(finished) / makespan if makespan > 0 else 0.0,
        "output_tok_per_s": total_out / makespan if makespan > 0 else 0.0,
        "ttft_mean_ms": statistics.mean(ttft_l) * 1000 if ttft_l else 0.0,
        "ttft_p99_ms": _pct(ttft_l, 99) * 1000 if ttft_l else 0.0,
        "e2e_mean_ms": statistics.mean(e2e_l) * 1000 if e2e_l else 0.0,
        "e2e_p99_ms": _pct(e2e_l, 99) * 1000 if e2e_l else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Compare aggregated vs PD disaggregation scheduling from JSONL configuration"
    )
    ap.add_argument("config", type=str, nargs="?", default=None,
                    help="Path to JSONL configuration file")
    ap.add_argument("--generate-sample", type=str, default=None,
                    help="Generate sample config to specified path; choices: h100_baseline, h20_baseline, "
                         "heterogeneous, with_pipeline_parallelism, all, or invalid-all")
    args = ap.parse_args()
    
    # Handle sample generation
    if args.generate_sample:
        samples = create_sample_configs()
        invalid_samples = create_invalid_configs_for_testing()
        
        if args.generate_sample.lower() == "all":
            # Generate all valid samples
            for name, cfg in samples.items():
                path = f"{name}.jsonl"
                cfg.to_jsonl(path)
                print(f"Generated sample config: {path}")
        elif args.generate_sample.lower() == "invalid-all":
            # Generate all invalid samples for testing validation
            for name, data in invalid_samples.items():
                path = f"invalid_{name}.jsonl"
                with open(path, "w") as f:
                    json.dump(data, f, indent=2)
                print(f"Generated invalid test config: {path}")
        elif args.generate_sample.lower() in samples:
            cfg = samples[args.generate_sample.lower()]
            cfg.to_jsonl(args.generate_sample)
            print(f"Generated sample config: {args.generate_sample}")
        elif args.generate_sample.lower() in invalid_samples:
            data = invalid_samples[args.generate_sample.lower()]
            with open(args.generate_sample, "w") as f:
                json.dump(data, f, indent=2)
            print(f"Generated invalid test config: {args.generate_sample}")
        else:
            print(f"Unknown sample: {args.generate_sample}")
            print(f"Valid samples: all, {', '.join(samples.keys())}")
            print(f"Invalid test samples: invalid-all, {', '.join(invalid_samples.keys())}")
            return
        return
    
    # Require config file for comparison
    if not args.config:
        ap.print_help()
        print("\nTo generate valid sample configs:")
        print("  /home/cjia/projects/tair-kvcache/venv/bin/python pd_vs_agg_compare.py --generate-sample h100_baseline")
        print("  /home/cjia/projects/tair-kvcache/venv/bin/python pd_vs_agg_compare.py --generate-sample all")
        print("\nTo generate invalid test configs (for validation testing):")
        print("  /home/cjia/projects/tair-kvcache/venv/bin/python pd_vs_agg_compare.py --generate-sample invalid-all")
        return
    
    # Load configuration from JSONL
    if not Path(args.config).exists():
        print(f"Error: Config file not found: {args.config}")
        return
    
    try:
        cfg = ComparisonConfig.from_jsonl(args.config)
    except ConfigValidationError as e:
        print(f"\n{e}\n")
        return
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Error loading config: {e}")
        return
    
    # Validate and set up
    model = get_model(cfg.workload.model)
    dtype_map = {
        "fp16": DataType.FP16,
        "fp32": DataType.FP32,
        "fp8": DataType.FP8,
    }
    dtype = dtype_map[cfg.dtype]
    
    # Generate workloads
    reqs_a = make_workload(
        cfg.workload.requests, 
        cfg.workload.burst,
        cfg.workload.input_lens,
        cfg.workload.output_lens
    )
    reqs_b = make_workload(
        cfg.workload.requests, 
        cfg.workload.burst,
        cfg.workload.input_lens,
        cfg.workload.output_lens
    )
    total_out = sum(r.output_length for r in reqs_a)
    
    # Print header
    print("=" * 120)
    print(f"Config: {args.config}")
    print(f"Model: {cfg.workload.model} | Workload: {cfg.workload.requests} requests, "
          f"{'burst' if cfg.workload.burst else 'staggered'} arrival | DataType: {cfg.dtype}")
    print("=" * 120)
    print(f"AGG:  {cfg.agg.device} TP={cfg.agg.tp} DP={cfg.agg.dp} PP={cfg.agg.pp} EP={cfg.agg.ep}")
    print(f"PD:   prefill={cfg.pd.prefill.device} TP={cfg.pd.prefill.tp} DP={cfg.pd.prefill.dp} "
          f"PP={cfg.pd.prefill.pp} EP={cfg.pd.prefill.ep}")
    print(f"      decode={cfg.pd.decode.device} TP={cfg.pd.decode.tp} DP={cfg.pd.decode.dp} "
          f"PP={cfg.pd.decode.pp} EP={cfg.pd.decode.ep}")
    print(f"KV Transfer: {cfg.pd.bw_gbps} GB/s, {cfg.pd.latency_us} us latency | Backend: {cfg.backend_version}")
    print("=" * 120)
    
    # Run simulations
    rs_a, mk_a = run_agg(reqs_a, model, cfg.agg.device, cfg.agg.tp,
                         cfg.agg.dp, cfg.agg.pp, cfg.agg.ep,
                         dtype, cfg.backend_version)
    rep_a = report_agg(rs_a, mk_a, total_out, cfg.agg.device, cfg.agg.tp,
                       cfg.agg.dp, cfg.agg.pp, cfg.agg.ep)
    
    rs_b, mk_b, ttft_b, e2e_b = run_pd(
        reqs_b, model,
        cfg.pd.prefill.device, cfg.pd.prefill.tp,
        cfg.pd.decode.device, cfg.pd.decode.tp,
        cfg.pd.prefill.dp, cfg.pd.prefill.pp, cfg.pd.prefill.ep,
        cfg.pd.decode.dp, cfg.pd.decode.pp, cfg.pd.decode.ep,
        cfg.pd.bw_gbps, cfg.pd.latency_us, cfg.pd.decode_queue_mode,
        dtype, cfg.backend_version
    )
    rep_b = report_pd(
        rs_b, mk_b, total_out, ttft_b, e2e_b,
        cfg.pd.prefill.device, cfg.pd.prefill.tp,
        cfg.pd.decode.device, cfg.pd.decode.tp,
        cfg.pd.prefill.dp, cfg.pd.prefill.pp, cfg.pd.prefill.ep,
        cfg.pd.decode.dp, cfg.pd.decode.pp, cfg.pd.decode.ep
    )
    
    # Print results table
    keys = ["mode", "requests", "makespan_ms", "throughput_req_per_s",
            "output_tok_per_s", "ttft_mean_ms", "ttft_p99_ms",
            "e2e_mean_ms", "e2e_p99_ms"]
    w = 28
    print(f"{'metric':<{w}} | {'AGG':>30} | {'PD':>30} | {'PD/AGG':>10}")
    print("-" * 120)
    for k in keys:
        a, b = rep_a[k], rep_b[k]
        if isinstance(a, str):
            print(f"{k:<{w}} | {str(a)[:30]:>30} | {str(b)[:30]:>30} | {'':>10}")
        else:
            ratio = (b / a) if (isinstance(a, (int, float)) and a) else 0.0
            print(f"{k:<{w}} | {a:>30.3f} | {b:>30.3f} | {ratio:>10.2f}x")
    print("-" * 120)
    print("PD wins iff: throughput ratio >1, e2e/ttft ratios <1.")


if __name__ == "__main__":
    main()
