from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

from .schema import ProviderConfig

_ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")


def _expand(value: str) -> str:
    def _repl(m: re.Match) -> str:
        return os.environ.get(m.group(1), "")
    return _ENV_VAR_RE.sub(_repl, value)


def load_config(path: str | None = None) -> list[ProviderConfig]:
    if path is None:
        path = str(Path.home() / ".pinkcode" / "config.yaml")

    if not os.path.exists(path):
        print(f"Config file not found: {path}")
        print("Create one — see config.example.yaml")
        return []

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # 兼容早期的顶层列表，并支持与 MewCode 一致的 providers: 列表结构。
    items = raw.get("providers") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        print(f"Invalid config: expected a provider list at {path}")
        return []

    configs: list[ProviderConfig] = []
    names: set[str] = set()
    for i, raw_item in enumerate(items):
        try:
            if not isinstance(raw_item, dict):
                raise TypeError("provider entry must be a mapping")
            item = dict(raw_item)
            item["api_key"] = _expand(str(item.get("api_key", "")))
            config = ProviderConfig(**item)
            if config.protocol not in {"anthropic", "openai"}:
                raise ValueError(f"unsupported protocol: {config.protocol}")
            if not config.name or not config.model or not config.base_url:
                raise ValueError("name, model and base_url are required")
            if config.name in names:
                raise ValueError(f"duplicate provider name: {config.name}")
            names.add(config.name)
            configs.append(config)
        except (TypeError, KeyError, ValueError) as e:
            print(f"Warning: skipping config #{i} ({e})")

    return configs
