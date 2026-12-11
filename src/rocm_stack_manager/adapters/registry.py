"""Registry for application-specific ROCm adapters."""

from typing import Any

from .comfyui.adapter import ComfyUIAdapter


_ADAPTERS: dict[str, type[Any]] = {
    "comfyui": ComfyUIAdapter,
}


def available_adapters():
    """Return registered adapter identifiers in deterministic order."""

    return tuple(sorted(_ADAPTERS))


def get_adapter(name) -> Any:
    """Create an adapter by identifier."""

    try:
        adapter_type = _ADAPTERS[name]
    except KeyError as error:
        choices = ", ".join(available_adapters())
        raise ValueError(f"unknown adapter {name!r}; available adapters: {choices}") from error
    return adapter_type()
