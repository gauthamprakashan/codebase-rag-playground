"""
Quick setup validator for the workshop runtime.

Run:
    python doctor.py
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"


def line(status: str, message: str) -> None:
    print(f"[{status}] {message}")


def check_python() -> bool:
    if sys.version_info >= (3, 10):
        line(OK, f"Python version {sys.version.split()[0]}")
        return True
    line(FAIL, f"Python {sys.version.split()[0]} detected; Python 3.10+ required")
    return False


def check_packages() -> bool:
    modules = [
        "langchain_chroma",
        "langchain_openai",
        "langchain_text_splitters",
        "streamlit",
    ]
    missing = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if not missing:
        line(OK, "Required packages are installed")
        return True
    line(FAIL, f"Missing packages: {', '.join(missing)}")
    line(WARN, "Run: python -m pip install -r requirements.txt")
    return False


def check_env() -> bool:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        line(FAIL, f"Missing env file: {env_path}")
        line(WARN, "Run: cp .env.example .env")
        return False
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if key:
        line(OK, "OPENROUTER_API_KEY is set")
        return True
    line(FAIL, "OPENROUTER_API_KEY is empty")
    return False


def check_index() -> bool:
    index_dir = BASE_DIR / "chroma_index"
    if index_dir.exists():
        line(OK, f"Index found: {index_dir}")
        return True
    line(WARN, f"Index missing: {index_dir}")
    line(WARN, "Run: python vectorize.py ../repo")
    return False


def main() -> int:
    print("AI Jam workshop setup check\n")
    checks = [
        check_python(),
        check_packages(),
        check_env(),
        check_index(),
    ]
    if checks[0] and checks[1] and checks[2]:
        if checks[3]:
            print("\nReady to run: python -m streamlit run app.py")
        else:
            print("\nEnvironment ready. Build index next.")
        return 0
    print("\nSetup incomplete. Fix the FAILED checks above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
