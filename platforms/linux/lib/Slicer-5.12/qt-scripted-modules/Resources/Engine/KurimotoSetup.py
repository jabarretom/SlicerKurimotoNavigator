"""Explicit private setup/check; never receives patient data."""
import argparse, hashlib, importlib, importlib.metadata, json, os, shutil, subprocess, sys, tempfile, uuid
from pathlib import Path
from KurimotoEnvironment import activate, engine_root, package_dir, weights_dir
activate()
DATASET="Dataset117_lung_airways_arteries_veins_282subj"
TRAINER="nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres"
CHECKSUM="46330f87669b4351d966f0d963c749035d462b3e16738aba3e543fc75a01e8bb"
REQUIREMENTS={"totalsegmentator":"TotalSegmentator==2.14.0","nnunetv2":"nnunetv2==2.8.1",
              "scipy":"scipy","skimage":"scikit-image","networkx":"networkx","PIL":"Pillow","SimpleITK":"SimpleITK"}

def weights_root():
    return weights_dir()

def model_dir(root=None):
    p=(Path(root) if root is not None else weights_root())/DATASET/TRAINER
    for f in ("dataset.json","plans.json","fold_0/checkpoint_final.pth"):
        if not (p/f).is_file():raise FileNotFoundError(f"Falta el modelo oficial: {p/f}")
    if json.loads((p/"dataset.json").read_text(encoding="utf-8"))["labels"].get("lung_airways")!=1:
        raise RuntimeError("Etiquetas del modelo incompatibles")
    json.loads((p/"plans.json").read_text(encoding="utf-8"))
    with (p/"fold_0/checkpoint_final.pth").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=CHECKSUM:
            raise RuntimeError("Checkpoint distinto al modelo probado. No se cargará.")
    return p

def child(*args, env=None, check=True):
    return subprocess.run([sys.executable,*map(str,args)],env=env,check=check)

def pip_private(requirements, *, cpu=False, force=False):
    """Resolve without changing anything, then copy only resolved distributions
    into our private directory. Never let pip uninstall Slicer's packages."""
    if not requirements: return
    target=package_dir()
    target.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kurimoto-pip-") as temp:
        report=Path(temp)/"report.json"
        index="https://download.pytorch.org/whl/cpu" if cpu else "https://pypi.org/simple"
        cmd=["-m","pip","--isolated","install","--dry-run","--report",str(report),
             "--index-url",index,"--only-binary=:all:","--disable-pip-version-check"]
        if force: cmd.append("--ignore-installed")
        child(*cmd,*requirements)
        items=json.loads(report.read_text(encoding="utf-8"))["install"]
        urls=[]
        for item in items:
            info=item["download_info"]
            url=info["url"]
            digest=info.get("archive_info",{}).get("hashes",{}).get("sha256")
            if not url.startswith("https://") or not digest:
                raise RuntimeError("Distribución no verificable en el plan de instalación: "+item["metadata"]["name"])
            urls.append(url+"#sha256="+digest)
        if urls:
            child("-m","pip","--isolated","install","--no-deps","--upgrade",
                  "--target",str(target),"--only-binary=:all:","--disable-pip-version-check",*urls)

def check_dependencies():
    for mod in ("numpy","vtk","torch","torchvision",*REQUIREMENTS):
        importlib.import_module(mod)
    from totalsegmentator import nnunet
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from skimage.morphology import skeletonize
    from PIL import Image
    if not hasattr(Image,"Resampling"): raise RuntimeError("Pillow incompatible")
    for package, expected in (("TotalSegmentator","2.14.0"),("nnunetv2","2.8.1")):
        actual=importlib.metadata.version(package)
        if actual!=expected:raise RuntimeError(f"{package}: versión {actual}; se requiere {expected}")
    import torch
    print("Motor disponible:", "CUDA" if torch.cuda.is_available() else "CPU",flush=True)
    for package in ("torch","torchvision","TotalSegmentator","nnunetv2","scikit-image"):
        print(package,importlib.metadata.version(package),flush=True)
    print("Dependencias comprobadas",flush=True)

def check():
    check_dependencies()
    print("Modelo verificado:",model_dir(),flush=True)
    print("KURIMOTO_MOTOR_LISTO",flush=True)

def stage(text):
    print("KURIMOTO_ETAPA:"+text,flush=True)

def prepare_dependencies():
    # Check in a fresh process; don't keep imported DLLs open during installs.
    if child(__file__,"--check-deps",check=False).returncode==0:return
    stage("Comprobando PyTorch y torchvision")
    if child("-c","import torch, torchvision; print(torch.__version__, torchvision.__version__)",check=False).returncode!=0:
        stage("Instalando pareja PyTorch/torchvision CPU en carpeta privada")
        # The official CPU index provides a matched pair. Never replace system torch.
        pip_private(["torch","torchvision"],cpu=True,force=True)
    activate()
    stage("Resolviendo dependencias del motor en carpeta privada")
    # Pin the actual selected torch pair so the general resolver cannot switch it.
    versions=subprocess.check_output([sys.executable,"-c",
        "import torch, torchvision; print(torch.__version__); print(torchvision.__version__)"],
        text=True).strip().splitlines()
    if len(versions)<2:raise RuntimeError("No se pudo determinar PyTorch/torchvision")
    pip_private([*REQUIREMENTS.values(), "torch=="+versions[-2], "torchvision=="+versions[-1]])
    activate()
    child(__file__,"--check-deps")

def prepare_model():
    root=weights_root()
    root.mkdir(parents=True,exist_ok=True)
    try:
        model_dir(root)
        return
    except (OSError,ValueError,RuntimeError,KeyError) as e:
        print("Modelo privado todavía no verificable:",e,flush=True)
    with tempfile.TemporaryDirectory(prefix=".kurimoto-",dir=root) as temp:
        staging=Path(temp)
        old=Path.home()/".totalsegmentator"/"nnunet"/"results"
        copied=False
        try:
            model_dir(old)
            stage("Copiando modelo 0.8.0 local verificado")
            # Copy bytes, not ACLs or owner; destination inherits normal-user rights.
            shutil.copytree(old/DATASET,staging/DATASET,copy_function=shutil.copyfile)
            model_dir(staging)
            copied=True
        except (OSError,ValueError,RuntimeError,KeyError) as e:
            print("No se puede reutilizar el modelo anterior:",e,flush=True)
            if (staging/DATASET).exists():shutil.rmtree(staging/DATASET)
        if not copied:
            stage("Descargando Dataset117 oficial en carpeta privada; no se envían datos clínicos")
            env=os.environ.copy();env["TOTALSEG_WEIGHTS_PATH"]=str(staging)
            child("-c","from totalsegmentator.libs import download_pretrained_weights; download_pretrained_weights(117)",env=env)
            model_dir(staging)
        # Never delete an existing invalid model. Preserve it with a distinct name.
        if (root/DATASET).exists():
            backup=root/(DATASET+".anterior-"+uuid.uuid4().hex[:12])
            (root/DATASET).rename(backup)
            print("Modelo anterior conservado:",backup,flush=True)
        (staging/DATASET).rename(root/DATASET)

def install():
    if os.name=="nt":
        import ctypes
        if ctypes.windll.shell32.IsUserAnAdmin():
            raise RuntimeError("Cierre Slicer y ábralo sin administrador para configurar el motor privado.")
    if os.name=="posix" and hasattr(os,"geteuid") and os.geteuid()==0:
        raise RuntimeError("Cierre Slicer y ábralo con su usuario habitual, sin sudo.")
    engine_root().mkdir(parents=True,exist_ok=True)
    (engine_root()/"totalseg-config").mkdir(parents=True,exist_ok=True)
    print("Carpeta privada del motor:",engine_root(),flush=True)
    prepare_dependencies()
    prepare_model()
    child(__file__)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install",action="store_true")
    parser.add_argument("--check-deps",action="store_true")
    args=parser.parse_args()
    try:
        if args.install:install()
        elif args.check_deps:check_dependencies()
        else:check()
    except Exception as exc:
        print("KURIMOTO_ERROR:"+str(exc),flush=True)
        raise
