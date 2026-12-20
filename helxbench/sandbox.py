import shutil
import tempfile
from pathlib import Path
from typing import Any


class SandboxPathError(PermissionError):
    """Raised when a requested path escapes the sandbox root or traverses a symlink."""


class WorkspaceSandbox:
    """Isolated temporary directory workspace with canonical containment and snapshot rollback."""

    def __init__(self, seed_files: dict[str, str] | None = None) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="helxbench_sbx_")
        self.root = Path(self._tmpdir.name).resolve()
        self._initial_snapshot: dict[str, bytes] = {}
        if seed_files:
            for rel_path, content in seed_files.items():
                self.write_file(rel_path, content)
        self._initial_snapshot = self.snapshot()

    def __enter__(self) -> "WorkspaceSandbox":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        self._tmpdir.cleanup()

    def _resolve_contained(self, rel_path: str) -> Path:
        if not rel_path or "\x00" in rel_path:
            raise SandboxPathError("Invalid empty or null-byte path")

        raw_path = Path(rel_path)
        if raw_path.is_absolute():
            raise SandboxPathError(f"Absolute paths are disallowed: {rel_path}")

        candidate = self.root / raw_path

        # Reject any symlink component along the path before resolving.
        probe = self.root
        for part in raw_path.parts:
            if part in ("", "."):
                continue
            probe = probe / part
            if probe.is_symlink():
                raise SandboxPathError(f"Symlink escape blocked: {rel_path}")

        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root):
            raise SandboxPathError(f"Path escapes sandbox root: {rel_path}")
        return resolved

    def read_file(self, path: str) -> str:
        target = self._resolve_contained(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in sandbox: {path}")
        return target.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = self._resolve_contained(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": path, "bytes_written": len(content.encode("utf-8"))}

    def list_files(self, subdir: str = ".") -> list[str]:
        base = self._resolve_contained(subdir)
        if not base.is_dir():
            raise NotADirectoryError(f"Directory not found in sandbox: {subdir}")
        results: list[str] = []
        for item in sorted(base.rglob("*")):
            if item.is_symlink():
                continue
            if item.is_file():
                results.append(item.relative_to(self.root).as_posix())
        return results

    def apply_patch(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        current = self.read_file(path)
        if old_text not in current:
            raise ValueError(f"Target snippet not found in {path}")
        updated = current.replace(old_text, new_text, 1)
        self.write_file(path, updated)
        return {"path": path, "patched": True}

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name == "read_file":
            return self.read_file(str(arguments.get("path", "")))
        if name == "write_file":
            return self.write_file(
                str(arguments.get("path", "")),
                str(arguments.get("content", "")),
            )
        if name == "list_files":
            return self.list_files(str(arguments.get("subdir", ".")))
        if name == "apply_patch":
            return self.apply_patch(
                str(arguments.get("path", "")),
                str(arguments.get("old_text", "")),
                str(arguments.get("new_text", "")),
            )
        raise ValueError(f"Unsupported sandbox tool: {name}")

    def snapshot(self) -> dict[str, bytes]:
        state: dict[str, bytes] = {}
        for item in sorted(self.root.rglob("*")):
            if item.is_symlink() or not item.is_file():
                continue
            rel = item.relative_to(self.root).as_posix()
            state[rel] = item.read_bytes()
        return state

    def rollback(self, target_snapshot: dict[str, bytes] | None = None) -> None:
        restore = self._initial_snapshot if target_snapshot is None else target_snapshot
        for child in list(self.root.iterdir()):
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)
        for rel_path, data in restore.items():
            dest = self._resolve_contained(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
