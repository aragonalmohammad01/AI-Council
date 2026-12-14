"""Check staged file contents. Findings contain only paths and rule names."""
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


PATTERNS = {
    "bearer token": rb"(?i)bearer [a-z0-9_.-]{24,}",
    "JWT": rb"eyJ[\w-]{15,}\.[\w-]{12,}\.[\w-]{12,}",
    "provider credential": rb"(?:sk-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{28,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16}|AIza[\w-]{35}|xox[baprs]-[\w-]{20,})",
    "private key": rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
    "credential assignment": rb"""(?im)^\s*["']?(?:[\w-]*api[_-]?key|password|passwd|client_secret|access_token)["']?\s*[:=]\s*["']?([\w+/=.-]{16,})(?:["',\s]|$)""",
    "embedded URL credentials": rb"https?://[^/\s:@]+:[^/\s@]{8,}@",
}


def local_values():
    env = Path(".env")
    if not env.exists():
        return []
    return [v.strip().strip(b"\"'") for line in env.read_bytes().splitlines()
            if not line.lstrip().startswith(b"#") and b"=" in line
            and re.search(rb"key|secret|token|password|passwd|credential", line.split(b"=", 1)[0], re.I)
            for v in [line.split(b"=", 1)[1]] if len(v.strip().strip(b"\"'")) >= 8]


def findings(data, values):
    rules = [name for name, pattern in PATTERNS.items() if re.search(pattern, data)]
    if any(v in data for v in values):
        rules.append("local credential")
    return rules


def main():
    paths = subprocess.check_output(["git", "diff", "--cached", "--no-renames", "--diff-filter=ACMT", "--name-only", "-z"])
    values = local_values()
    failed = False
    for raw in paths.split(b"\0"):
        if not raw:
            continue
        path = raw.decode("utf-8", "surrogateescape")
        name = PurePosixPath(path.lower())
        blocked = ("reports" in name.parts or "sessions" in name.parts or
                   name.name != ".env.example" and (name.name.startswith(".env") or name.name.endswith(".env")) or
                   name.suffix in {".pem", ".key", ".p12", ".pfx", ".log", ".jsonl"})
        data = subprocess.check_output(["git", "show", ":" + path])
        reasons = findings(data, values)
        if blocked or reasons:
            print(f"{path}: {', '.join(reasons) or 'private file type'}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
