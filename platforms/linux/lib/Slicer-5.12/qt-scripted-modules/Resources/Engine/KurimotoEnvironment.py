"""Private engine environment, deliberately never imported into Slicer's GUI."""
import os
import sys
import site
from pathlib import Path

def engine_root():
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / ".local" / "share"
    else:
        local = os.environ.get("XDG_DATA_HOME")
        base = Path(local) if local and Path(local).is_absolute() else Path.home() / ".local" / "share"
        # Keep an existing installation rather than downloading its model again.
        legacy = Path.home() / ".local" / "share"
        if not (base / "KurimotoNavigator" / "motor-0.8.1").exists() and (legacy / "KurimotoNavigator" / "motor-0.8.1").is_dir():
            base = legacy
    # Engine ABI unchanged between 0.8.1 and 0.8.2: reuse the private installation.
    return base / "KurimotoNavigator" / "motor-0.8.1"

def package_dir():
    override = os.environ.get("KURIMOTO_ENGINE_SITE")
    return Path(override) if override else engine_root() / f"python{sys.version_info.major}{sys.version_info.minor}" / "site-packages"

def weights_dir():
    return engine_root() / "weights"

def activate():
    packages = str(package_dir())
    if Path(packages).is_dir():
        site.addsitedir(packages)
        if packages in sys.path:
            sys.path.remove(packages)
        sys.path.insert(0, packages)
    original = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join([packages] + [p for p in original if p and p != packages])
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(weights_dir())
    os.environ["TOTALSEG_HOME_DIR"] = str(engine_root() / "totalseg-config")
    os.environ["PYTHONNOUSERSITE"] = "1"
