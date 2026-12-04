"""Validate a custodian signature using registration supplied by the scoring operator."""

import hashlib
import json
import os
from pathlib import Path
import re


SIGNED_CONTEXT = b"E2E_VCA paper2 C8 release v1\n"


def _hex(value, length):
    if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{length * 2}}}", value):
        raise ValueError("Invalid custody signing material")
    return bytes.fromhex(value)


def verify_release(root, release, release_sha256, signature_hex):
    """Use the scorer's independent registry after checking the release content hash."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    root = Path(root).resolve(strict=True)
    configured = os.environ.get("PAPER2_CUSTODY_REGISTRY")
    if not configured or signature_hex is None:
        raise ValueError("Custody scoring requires an operator registry and detached custodian signature")
    configured_path = Path(configured)
    registry_path = configured_path.resolve(strict=True)
    if (registry_path.is_relative_to(root) or configured_path.absolute().is_relative_to(root)
            or not registry_path.is_file()):
        raise ValueError("The scorer's trust registry must be a regular file outside the submitted payload")
    registry = json.loads(registry_path.read_bytes())
    if (not isinstance(registry, dict) or set(registry) != {"schema_version", "registrations"}
            or type(registry["schema_version"]) is not int or registry["schema_version"] != 1
            or not isinstance(registry["registrations"], list)):
        raise ValueError("Invalid independent custody registry")
    matches = []
    fields = {"protocol_id", "authority", "registration_id", "ed25519_public_key"}
    for entry in registry["registrations"]:
        if (not isinstance(entry, dict) or set(entry) != fields
                or any(not isinstance(value, str) or not value.strip() for value in entry.values())):
            raise ValueError("Invalid independent custody registration")
        _hex(entry["ed25519_public_key"], 32)
        if all(entry[key] == release[key] for key in ("protocol_id", "authority")):
            matches.append(entry)
    if len(matches) != 1:
        raise ValueError("No unique authorized custodian for the frozen protocol")
    entry = matches[0]
    key = _hex(entry["ed25519_public_key"], 32)
    message = SIGNED_CONTEXT + _hex(release_sha256, 32)
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(_hex(signature_hex, 64), message)
    except InvalidSignature as error:
        raise ValueError("Custodian signature does not authorize this exact release") from error
    return {"registration_id": entry["registration_id"], "authority": entry["authority"],
            "public_key_sha256": hashlib.sha256(key).hexdigest()}
