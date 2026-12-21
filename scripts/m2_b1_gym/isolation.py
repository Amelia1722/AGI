from __future__ import annotations

import hashlib
import os
import site
import sys
import sysconfig
import threading
from importlib.abc import MetaPathFinder
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_loader
from pathlib import Path
from typing import Any, NoReturn


class CheckedSource(SourceFileLoader):
    def get_code(self, fullname: str) -> Any:
        return self.source_to_code(self.get_data(self.path), self.path)


ROOT = Path(__file__).resolve().parents[2]
USER = Path(site.getusersitepackages()).resolve()
CODE = (ROOT / "scripts/m2_core", ROOT / "scripts/m2_b1_gym")
OUT = ROOT / "sandbox_outputs/m2_b1_v15"
FORBIDDEN = (
    "r3h_causal",
    "r3e_multigen",
    "r3d_minimal",
    "scripts.m2_b1",
    "scripts.m2_route_b_domains",
    "m2_hyper_rsi",
    "app",
)
PINS = {
    "setuptools-78.1.0.dist-info/METADATA": "4444a6b549a8ebb0",
    "_distutils_hack/__init__.py": "df81e6bcba34ee3e",
    "win32/lib/pywin32_bootstrap.py": "fd31f27bc85a6b9c",
    "gymnasium-1.4.0.dist-info/METADATA": "0298da13dd405e80",
    "numpy-2.4.6.dist-info/METADATA": "b082c52ccbe3b880",
    "typing_extensions-4.16.0.dist-info/METADATA": "b05084ca1d508798",
    "typing_extensions.py": "4040ca1a1ecbee00",
    "farama_notifications-0.0.6.dist-info/METADATA": "aa6a96a09328edb7",
}
PRE = {
    "_distutils_hack": USER / "_distutils_hack/__init__.py",
    "pywin32_bootstrap": USER / "win32/lib/pywin32_bootstrap.py",
}
PACKAGES = ("gymnasium", "numpy", "typing_extensions", "farama_notifications")
LIBS = tuple(
    Path(sysconfig.get_path(k)).resolve() for k in ("stdlib", "platstdlib")
) + (Path(sys.base_prefix) / "DLLs",)
THIRD = tuple(
    USER / k for k in ("gymnasium", "numpy", "numpy.libs", "farama_notifications")
) + tuple((USER / k).parent for k in list(PINS)[3:] if k.endswith("METADATA"))
FILES = {USER / "typing_extensions.py", USER / next(iter(PINS))}
CAL, PIL, MAN, FRO, REP = (
    "b1_v15_" + name + ".json"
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
    return any(matches(name, t) for t in FORBIDDEN)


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
        if any(matches(name, k) for k in PACKAGES):
            f = sys._getframe(1)
            while f:
                if matches(f.f_globals.get("__name__", ""), "scripts.m2_core"):
                    self.reject(name)
                f = f.f_back

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        self.check_name(fullname)
        if fullname == "typing_extensions":
            return spec_from_loader(
                fullname, CheckedSource(fullname, str(USER / "typing_extensions.py"))
            )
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
            or p in FILES
            or any(p.is_relative_to(k) for k in (*THIRD, *CODE))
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
        if sys.version_info[:3] != (3, 14, 5) or not sys.dont_write_bytecode:
            self.reject(sys.version)
        for name, m in tuple(sys.modules.items()):
            if forbidden(name) or any(
                matches(name, k) for k in (*PACKAGES, "scripts.m2_core")
            ):
                self.reject(name)
            origin = getattr(m, "__file__", None)
            if not origin or origin.startswith("<"):
                continue
            p = Path(origin).resolve()
            if standard(p) or p.is_relative_to(CODE[1]) or PRE.get(name) == p:
                continue
            self.reject((name, p))
        for path, prefix in PINS.items():
            p = USER / path
            if p.resolve() != p:
                self.reject(p)
            data = p.read_bytes()
            h = hashlib.sha256(data).hexdigest()
            if not h.startswith(prefix):
                self.reject(p)
            if path.endswith("METADATA"):
                version = path.split(".dist-info")[0].split("-")[-1]
                if ("Version: " + version).encode() not in data.splitlines():
                    self.reject(path)
            self.hashes[path] = h
        sys.meta_path.insert(0, self)
        sys.addaudithook(self.hook)

    def verify(self) -> None:
        if self.violations:
            raise Violation(self.violations[0])
        for name, m in tuple(sys.modules.items()):
            if forbidden(name):
                self.reject(name)
            top = name.split(".")[0]
            if top in PACKAGES:
                p = Path(m.__file__).resolve()
                if not (p.is_relative_to(USER / top) or p == USER / (top + ".py")):
                    self.reject(p)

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
