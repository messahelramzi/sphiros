"""Shared by the documentation's extensions."""

from pathlib import Path


def write_if_changed(path: Path, text: str):
    """Writes text unless the file already holds it, so Sphinx (which rereads files by mtime) does not
    rebuild pages whose sources did not change."""
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
