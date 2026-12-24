"""Private engine environment, deliberately never imported into Slicer's GUI."""
import os
import sys
import site
from pathlib import Path

def engine_root():
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / ".local" / "share"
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
