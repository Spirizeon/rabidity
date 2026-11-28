"""Run Heretic with a default offload folder for MoE disk-offloaded weights.

Heretic 2.1 passes ``device_map='auto'`` to ``from_pretrained`` but does not pass
``offload_folder``. For MoE checkpoints such as Qwen3-Coder, Accelerate may place
expert weights on disk and then needs that folder to re-save them. This launcher
supplies it without patching the installed Heretic package.
"""

from __future__ import annotations

import os
import sys
from typing import Any


def _install_shim(offload_folder: str) -> None:
    os.makedirs(offload_folder, exist_ok=True)

    from transformers.integrations import accelerate as hf_accelerate

    original_offload_weight = hf_accelerate.offload_weight

    def offload_weight(weight: Any, weight_name: str, offload_folder_arg: Any, offload_index: dict) -> Any:
        return original_offload_weight(
            weight,
            weight_name,
            offload_folder_arg or offload_folder,
            offload_index,
        )

    hf_accelerate.offload_weight = offload_weight

    from accelerate import big_modeling as accelerate_big_modeling

    original_dispatch = accelerate_big_modeling.dispatch_model

    def dispatch_model(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("offload_dir") is None:
            device_map = kwargs.get("device_map")
            if device_map is None and len(args) >= 2:
                device_map = args[1]
            if isinstance(device_map, dict) and "disk" in device_map.values():
                kwargs["offload_dir"] = offload_folder
        return original_dispatch(*args, **kwargs)

    accelerate_big_modeling.dispatch_model = dispatch_model
    hf_accelerate.dispatch_model = dispatch_model


def main() -> int:
    offload_folder = os.environ.get("RABIDITY_OFFLOAD_FOLDER")
    if offload_folder:
        try:
            _install_shim(offload_folder)
        except Exception as error:  # pragma: no cover - depends on installed versions
            print(f"[rabidity] offload shim warning: {error}", file=sys.stderr)

    from heretic.main import main as heretic_main

    return int(heretic_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
