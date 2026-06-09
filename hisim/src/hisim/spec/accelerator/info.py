from hisim.spec.accelerator.base import AcceleratorInfo


class NVIDIA:
    NVIDIA_H20 = AcceleratorInfo.from_dict(
        config={
            "name": "NVIDIA H20",
            "device_alias": ["H20", "h20_sxm"],
            "tflops": {
                "FP8_TENSOR": 296,
                "INT8_TENSOR": 296,
                "FP16_TENSOR": 148,
                "BF16_TENSOR": 148,
                "FP32": 74,
            },
            "hbm_capacity_gb": 96,
            "hbm_bandwidth_gb": 4022,
            "inter_node_bandwidth_gb": 64,
            "intra_node_bandwidth_gb": 450,
            "vendor": "NVIDIA",
            "ref": "https://viperatech.com/product/nvidia-hgx-h20",
        },
        save_to_registry=True,
    )

    NVIDIA_H100_SXM = AcceleratorInfo.from_dict(
        config={
            "name": "h100_sxm",
            "device_alias": ["H100", "H100_SXM", "NVIDIA H100 SXM"],
            "tflops": {
                "FP8_TENSOR": 1978,
                "INT8_TENSOR": 1978,
                "FP16_TENSOR": 989,
                "BF16_TENSOR": 989,
                "FP32": 67,
            },
            "hbm_capacity_gb": 80,
            "hbm_bandwidth_gb": 3350,
            "inter_node_bandwidth_gb": 50,
            "intra_node_bandwidth_gb": 450,
            "vendor": "NVIDIA",
            "ref": "https://www.nvidia.com/en-us/data-center/h100",
        },
        save_to_registry=True,
    )
