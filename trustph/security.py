"""Component 5: secure analytical workflow (demonstration-level controls).

Role checks, keyed pseudonyms, a hash-chained audit log and file integrity
manifests. These show the control points; they do not replace an
institution's identity management, encryption or monitoring.
"""
import hashlib, hmac, json, os, secrets
from datetime import datetime, timezone
from pathlib import Path

ROLES = {"steward": {"ingest"}, "analyst": {"model", "audit"}, "reviewer": {"verify"}}


def require(role, action):
    if action not in ROLES.get(role, set()):
        raise PermissionError(f"role '{role}' may not perform '{action}'")


def load_key(path):
    """Per-installation pseudonym key. Never commit this file."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
    return bytes.fromhex(path.read_text().strip())


def pseudonym(key, value):
    return hmac.new(key, str(value).encode(), hashlib.sha256).hexdigest()[:20]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class AuditLog:
    """Append-only log; each entry carries the hash of the one before it."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def entries(self):
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x]

    @staticmethod
    def _digest(e):
        body = {k: v for k, v in e.items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def write(self, role, action, **detail):
        prev = self.entries()
        e = {"n": len(prev), "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "role": role, "action": action, "detail": detail,
             "prev": prev[-1]["hash"] if prev else "0" * 64}
        e["hash"] = self._digest(e)
        with open(self.path, "a") as f:
            f.write(json.dumps(e, sort_keys=True) + "\n")

    def verify(self):
        prev = "0" * 64
        for i, e in enumerate(self.entries()):
            if e["n"] != i or e["prev"] != prev or e["hash"] != self._digest(e):
                return False
            prev = e["hash"]
        return True


def write_manifest(files, out):
    m = {str(Path(f).name): sha256(f) for f in files}
    Path(out).write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    return m


def verify_manifest(folder, manifest):
    m = json.loads(Path(manifest).read_text())
    return {n: (Path(folder) / n).exists() and sha256(Path(folder) / n) == h for n, h in m.items()}
