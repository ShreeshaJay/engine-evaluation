"""Load local keys into a child environment. Never emit key values or file lines."""
import argparse
import os
from pathlib import Path
import subprocess

KEYS = ("TURBOPUFFER_API_KEY", "PINECONE_API_KEY")
DEFAULT = Path.home() / '.config' / 'engine-evaluation' / 'credentials.env'


def load_environment(path, base=None):
    env = dict(os.environ if base is None else base)
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            name, value = name.strip(), value.strip()
            if not separator or name not in KEYS:
                raise ValueError("Credential file permits only the two documented key assignments")
            if value and not env.get(name):
                env[name] = value
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        env = load_environment(args.file)
    except (OSError, UnicodeError, ValueError):
        parser.exit(2, "Could not load credentials; check file access and the documented format.\n")
    if args.check:
        for key in KEYS:
            print(f"{key}: {'present' if env.get(key) else 'missing'}")
        return
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide --check or a command after --")
    if not all(env.get(key) for key in KEYS):
        parser.exit(2, "Both managed-service keys are required. No command started.\n")
    raise SystemExit(subprocess.run(command, env=env, shell=False).returncode)


if __name__ == "__main__":
    main()
