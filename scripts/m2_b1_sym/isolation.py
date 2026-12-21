from __future__ import annotations

import ast
import hashlib
import os
import site
import sys
import sysconfig
import threading
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import Any, NoReturn


ROOT = Path(__file__).resolve().parents[2]
USER = Path(site.getusersitepackages()).resolve()
CODE = (ROOT / "scripts/m2_core", ROOT / "scripts/m2_b1_sym")
OUT = ROOT / "sandbox_outputs/m2_b1_sym_v1"
FORBIDDEN = (
    "r3h_causal",
    "r3e_multigen",
    "r3d_minimal",
    "scripts.m2_b1",
    "scripts.m2_route_b_domains",
    "m2_hyper_rsi",
    "app",
)
PRE = {
    "_distutils_hack": USER / "_distutils_hack/__init__.py",
    "pywin32_bootstrap": USER / "win32/lib/pywin32_bootstrap.py",
}
LIBS = tuple(
    Path(sysconfig.get_path(k)).resolve() for k in ("stdlib", "platstdlib")
) + (Path(sys.base_prefix) / "DLLs",)
CAL, PIL, MAN, FRO, REP = (
    "b1_sym_v1_" + name + ".json"
    for name in (
        "calib_report",
        "pilot_report",
        "manifest",
        "phase1_frozen",
        "official_report",
    )
)


class Violation(PermissionError):
    def __init__(self, detail: str):
        super().__init__("ISOLATION_VIOLATION")
        self.detail = detail


def matches(name: str, target: str) -> bool:
    return name == target or name.startswith(target + ".")


def forbidden(name: str) -> bool:
    if name in ("scripts", "__main__") or any(matches(name, f"scripts.{p.name}") for p in CODE):
        return False
    return any(matches(name, t) for t in FORBIDDEN) or name.split(".")[0] not in sys.stdlib_module_names


def audit_source(source: str, core: bool) -> None:
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1 or any(a.name == "*" for a in node.names):
                raise Violation("import boundary")
            if not node.level:
                names = [node.module or ""]
            if core and any(a.name == "REF_CONTROL_IR" for a in node.names):
                raise Violation("reference boundary")
        for name in names:
            if (forbidden(name) or name in ("scripts", "__main__")
                    or (core and matches(name, "scripts.m2_b1_sym"))):
                raise Violation(name)
        if isinstance(node, (ast.Name, ast.Attribute)):
            symbol = node.id if isinstance(node, ast.Name) else node.attr
            if symbol in ("__import__", "import_module") or (core and symbol == "REF_CONTROL_IR"):
                raise Violation(symbol)


def audit_sources() -> None:
    for folder in CODE:
        for path in folder.glob("*.py"):
            audit_source(path.read_text(encoding="utf-8"), folder == CODE[0])


def standard(p: Path) -> bool:
    return any(p.is_relative_to(k) for k in LIBS) and not {
        "site-packages",
        "dist-packages",
    }.intersection(x.lower() for x in p.parts)


class Guard(MetaPathFinder):
    def __init__(self, mode: str, out: Path = OUT):
        self.mode = mode
        self.out = out.resolve()
        self.read = set({"calib": (), "pilot": (CAL,), "run": (CAL, PIL)}[mode])
        self.write = set(
            {"calib": (CAL,), "pilot": (PIL,), "run": (MAN, FRO, REP)}[mode]
        )
        self.violations: list[str] = []
        self.local = threading.local()
        self.hashes: dict[str, str] = {}

    def reject(self, x: object) -> NoReturn:
        self.violations.append(str(x))
        raise Violation(str(x))

    def check_name(self, name: str) -> None:
        if forbidden(name):
            self.reject(name)

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        self.check_name(fullname)
        return None

    def check_path(self, path: Any, write: bool = False, scan: bool = False) -> None:
        if isinstance(path, int):
            return
        p = Path(os.fsdecode(path)).resolve()
        if p.match("*sealed*.json"):
            self.reject(p)
        if p.parent == self.out and p.name in (self.write if write else self.read):
            return
        if not write and (
            standard(p)
            or any(p.is_relative_to(k) for k in CODE)
        ):
            return
        self.reject(p)

    def hook(self, event: str, args: tuple[Any, ...]) -> None:
        if event not in (
            "open",
            "import",
            "os.scandir",
            "os.listdir",
            "os.remove",
            "os.rename",
            "os.mkdir",
            "os.rmdir",
            "os.link",
            "os.symlink",
            "subprocess.Popen",
            "os.system",
            "sys.addaudithook",
        ):
            return
        if getattr(self.local, "checking", False):
            return
        self.local.checking = True
        try:
            if event == "import":
                self.check_name(args[0])
            elif event == "open":
                path, mode, flags = args
                if flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR) and not flags & os.O_EXCL:
                    self.reject(path)
                self.check_path(
                    path,
                    bool(
                        flags
                        & (
                            os.O_WRONLY
                            | os.O_RDWR
                            | os.O_CREAT
                            | os.O_APPEND
                            | os.O_TRUNC
                        )
                    )
                    or any(x in (mode or "") for x in "wax+"),
                )
            elif event in ("os.scandir", "os.listdir"):
                self.check_path(args[0] or ".", scan=True)
            elif event == "os.mkdir" and Path(args[0]).resolve() == self.out:
                return
            else:
                self.reject(event)
        finally:
            self.local.checking = False

    def install(self) -> None:
        if not sys.dont_write_bytecode:
            self.reject(sys.version)
        for name, m in tuple(sys.modules.items()):
            if matches(name, "scripts.m2_core"):
                self.reject(name)
            origin = getattr(m, "__file__", None)
            if not origin or origin.startswith("<"):
                continue
            p = Path(origin).resolve()
            if standard(p) or p.is_relative_to(CODE[1]) or PRE.get(name) == p:
                continue
            self.reject((name, p))
        audit_sources()
        sys.meta_path.insert(0, self)
        sys.addaudithook(self.hook)

    def verify(self) -> None:
        if self.violations:
            raise Violation(self.violations[0])
        for name, m in tuple(sys.modules.items()):
            origin = getattr(m, "__file__", None)
            if not origin or origin.startswith("<"):
                continue
            path = Path(origin).resolve()
            if not (standard(path) or any(path.is_relative_to(k) for k in CODE)
                    or PRE.get(name) == path):
                self.reject(name)

    def close_inputs(self) -> None:
        self.read.clear()

    def save(self, name: str, data: bytes) -> str:
        if name not in self.write:
            self.reject(name)
        p = self.out / name
        with p.open("xb") as f:
            f.write(data)
        self.write.remove(name)
        self.read.add(name)
        try:
            if p.read_bytes() != data:
                self.reject(name)
        finally:
            self.read.remove(name)
        return hashlib.sha256(data).hexdigest()

    def confirm(self, name: str, h: str) -> None:
        if name not in (MAN, FRO) or name in self.write:
            self.reject(name)
        self.read.add(name)
        try:
            if hashlib.sha256((self.out / name).read_bytes()).hexdigest() != h:
                self.reject(name)
        finally:
            self.read.remove(name)
