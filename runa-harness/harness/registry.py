"""Model_Registry loader and request validation (Requirements 12.2 to 12.5)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config

REQUIRED_ROLES = ("language", "vision", "image", "video", "speech", "music")


class RegistryError(Exception):
    pass


class SchemaError(ValueError):
    """Raised when request arguments do not match the documented input schema."""


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


def _validate(value: Any, schema: Dict[str, Any], path: str, errors: List[str]) -> None:
    expected = schema.get("type")
    if expected and not _TYPE_CHECKS[expected](value):
        errors.append("%s: expected %s, got %s" % (path, expected, type(value).__name__))
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append("%s: %r is not one of %s" % (path, value, schema["enum"]))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append("%s: %r is below minimum %r" % (path, value, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append("%s: %r is above maximum %r" % (path, value, schema["maximum"]))
    if isinstance(value, str):
        if "minLength" in schema and len(value.strip()) < schema["minLength"]:
            errors.append("%s: shorter than %d" % (path, schema["minLength"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append("%s: longer than %d" % (path, schema["maxLength"]))
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _validate(item, schema["items"], "%s[%d]" % (path, i), errors)
    if isinstance(value, dict) and "properties" in schema:
        for key, sub in value.items():
            if key not in schema["properties"]:
                errors.append("%s.%s: not in the documented schema" % (path, key))
            else:
                _validate(sub, schema["properties"][key], "%s.%s" % (path, key), errors)


def validate_arguments(schema: Dict[str, Any], arguments: Dict[str, Any], label: str = "request") -> None:
    errors: List[str] = []
    for key in schema.get("required", []):
        if key not in arguments:
            errors.append("%s: missing required field %s" % (label, key))
    _validate(arguments, {"type": "object", "properties": schema.get("properties", {})}, label, errors)
    if errors:
        raise SchemaError("; ".join(errors))


class Registry:
    def __init__(self, data: Dict[str, Any]):
        self.data = data
        roles = data.get("roles", {})
        missing = [r for r in REQUIRED_ROLES if r not in roles]
        if missing:
            raise RegistryError("Model_Registry is missing roles: %s" % ", ".join(missing))
        for name, entry in roles.items():
            if not entry.get("endpoint") or "input_schema" not in entry:
                raise RegistryError("Model_Registry role %s needs endpoint and input_schema" % name)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Registry":
        path = Path(path or config.REGISTRY_PATH)
        try:
            return cls(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise RegistryError("cannot read Model_Registry %s: %s" % (path, exc))

    def role(self, name: str, variant: str = "primary") -> Dict[str, Any]:
        entry = self.data["roles"][name]
        if variant == "alternate":
            alt = entry.get("alternate")
            if not alt:
                raise RegistryError("role %s has no alternate entry" % name)
            return alt
        return entry

    def has_alternate(self, name: str) -> bool:
        return bool(self.data["roles"][name].get("alternate"))

    def endpoint(self, name: str, variant: str = "primary") -> str:
        return self.role(name, variant)["endpoint"]

    def defaults(self, name: str, variant: str = "primary") -> Dict[str, Any]:
        return copy.deepcopy(self.role(name, variant).get("defaults", {}))

    def models(self, role: str, purpose: str) -> List[str]:
        return list(self.data["roles"][role].get("model_purposes", {}).get(purpose, []))

    def validate(self, name: str, arguments: Dict[str, Any], variant: str = "primary") -> None:
        validate_arguments(self.role(name, variant)["input_schema"], arguments, "%s/%s" % (name, variant))

    def snapshot(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)
