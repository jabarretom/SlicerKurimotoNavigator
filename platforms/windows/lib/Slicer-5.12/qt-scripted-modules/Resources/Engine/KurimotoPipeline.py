"""Research-only local orchestration for Kurimoto Navigator v0.3."""
import argparse, contextlib, json, os, sys, traceback
from pathlib import Path
from KurimotoEnvironment import activate
activate()
import numpy as np
from scipy import ndimage as ndi

def stage(text):
    print("KURIMOTO_ETAPA:"+text,flush=True)

class AutoSeedMissing(ValueError):
    pass

class ManualSeedInvalid(ValueError):
    pass

def validate_manual_seed(ct, seed):
    seed = np.asarray(seed)
    if seed.shape != (3,) or seed.dtype.kind not in "iu" or np.any(seed < 0) or np.any(seed >= ct.shape):
        raise ManualSeedInvalid("Inicio manual fuera del volumen exportado.")
    hu = float(ct[tuple(seed)])
    if not np.isfinite(hu) or hu >= -500:
        raise ManualSeedInvalid("Inicio manual no corresponde a aire de baja densidad.")
    return seed

def auto_seed(ct,spacing):
    """Provisional tracheal candidate from persistent enclosed central air.
    It is not an anatomical classifier; fail closed when no candidate is found."""
    kmax,jmax,imax=ct.shape
    candidates=[]
    step=max(1,round(3.5/spacing[0]))
    for k in range(int(kmax*.65),int(kmax*.89),step):
        z=ct[k]
        labels,n=ndi.label(z<-750)
        counts=np.bincount(labels.ravel())
        area=counts*spacing[1]*spacing[2]
        for c in np.where((area>=20)&(area<=420))[0]:
            if c==0:continue
            pts=np.argwhere(labels==c); y,x=pts.mean(0)
            if not (.37*imax<x<.63*imax and .35*jmax<y<.70*jmax):continue
            if np.any(pts.min(0)==0) or np.any(pts.max(0)==np.array(z.shape)-1):continue
            dt=ndi.distance_transform_edt(labels==c,sampling=spacing[1:])
            yy,xx=np.unravel_index(dt.argmax(),dt.shape)
            rad=float(dt[yy,xx])
            if rad<3:continue
            score=rad-.06*abs(x-.5*imax)*spacing[2]-.012*abs(y-.54*jmax)*spacing[1]
            candidates.append((float(score),np.array([k,yy,xx])))
    persistent=[]
    for score,p in candidates:
        support=[q for _,q in candidates if 0<abs(q[0]-p[0])*spacing[0]<=9 and np.linalg.norm((q[1:]-p[1:])*spacing[1:])<=12]
        if len(support)>=2:persistent.append((score,p))
    if not persistent:raise AutoSeedMissing("No se encontró una semilla traqueal provisional persistente. Marque el inicio manualmente en la TC.")
    return max(persistent,key=lambda item:item[0])[1]

def roi_from_seed(ct_shape,seed,target,spacing):
    # Conservative physical margins around target and central airway, not a whole-lung analysis.
    margin=np.ceil(np.array([45,43,47])/spacing).astype(int)
    low=np.maximum(0,np.floor(np.minimum(seed,target)).astype(int)-margin)
    high=np.minimum(ct_shape,np.ceil(np.maximum(seed,target)).astype(int)+margin+1)
    # superior and contralateral margins need not be as large as distal margin
    high[0]=min(ct_shape[0],int(max(seed[0],target[0])+np.ceil(19/spacing[0])+1))
    if target[2]<seed[2]:high[2]=min(ct_shape[2],int(seed[2]+np.ceil(33/spacing[2])+1))
    else:low[2]=max(0,int(seed[2]-np.ceil(33/spacing[2])))
    return np.column_stack((low,high)).ravel().astype(int).tolist()

def run_module(module,args):
    saved=sys.argv
    try:
        sys.argv=[module.__name__,*map(str,args)]
        module.main()
    finally:sys.argv=saved

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--seed-kji",type=int,nargs=3,help="Optional explicitly reviewed seed")
    parser.add_argument("--roi",type=int,nargs=6,help="Optional reviewed ROI bounds")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    status={"research_only":True,"validated":False,"status":"running","anatomical_labels":None}
    def save():
        temporary=args.output/"pipeline.json.tmp"
        temporary.write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding="utf-8")
        temporary.replace(args.output/"pipeline.json")
    save()
    try:
        stage("Comprobando geometría y semilla proximal provisional")
        with np.load(args.case/"volume.npz",allow_pickle=False) as d:
            ct=d["volume_kji"]; aff=d["ijk_to_ras"]
        manifest=json.loads((args.case/"target.json").read_text(encoding="utf-8"))
        diag=np.diag(aff[:3,:3])
        if not np.allclose(aff[:3,:3],np.diag(diag),atol=1e-5) or not (diag[0]<0 and diag[1]<0 and diag[2]>0):
            raise ValueError("Orientación TC aún no compatible")
        target=np.array(manifest["target_ijk"])[::-1]
        spacing=np.abs(diag)[::-1]
        seed=validate_manual_seed(ct,args.seed_kji) if args.seed_kji is not None else auto_seed(ct,spacing)
        roi=args.roi or roi_from_seed(ct.shape,seed,target,spacing)
        status.update(seed_kji=seed.tolist(),seed_reviewed=False,seed_source="manual" if args.seed_kji is not None else "automatic",roi_kji=roi,roi_partial=True)
        save()
        print("Semilla provisional KJI:",seed.tolist(),"ROI:",roi,flush=True)
        del ct
        stage("Segmentación neuronal local (puede tardar varios minutos)")
        import KurimotoAirwayAI
        run_module(KurimotoAirwayAI,[args.case,args.output/"ai","--roi",*roi,"--device",args.device])
        if args.seed_kji is not None:
            with np.load(args.output/"ai/roi_labels.npz",allow_pickle=False) as d:
                bounds=np.asarray(d["bounds"])
                local=seed-bounds[::2]
                mask=d["mask"]
                if np.any(local<0) or np.any(local>=mask.shape) or mask[tuple(local)]!=1:
                    raise ManualSeedInvalid("Inicio manual fuera de la luz predicha. No se calculará un eje.")
        stage("Extrayendo eje candidato sin puentes artificiales")
        import KurimotoCenterline
        run_module(KurimotoCenterline,[args.case,args.output/"ai/roi_labels.npz",args.output/"centerline","--seed-kji",*seed.tolist()])
        stage("Generando cortes de revisión")
        import KurimotoReview
        run_module(KurimotoReview,[args.case,args.output/"centerline/centerline.json",args.output/"review"])
        info=json.loads((args.output/"centerline/centerline.json").read_text(encoding="utf-8"))
        status.update(status="completed",length_mm=info["length_mm"],end_gap_mm=info["centerline_end_to_target_mm"],review="review/revision.html",centerline="centerline/candidate_centerline.vtp",mask="ai/airway_lumen.nrrd")
        save()
        status.update(virtual_status="running")
        save()
        try:
            stage("Generando navegación virtual y mapas tomográficos")
            import KurimotoFlythrough
            run_module(KurimotoFlythrough,[args.case,args.output,args.output/"virtual"])
            status.update(virtual_status="completed",viewer="virtual/navegacion.html",maps="virtual/mapas.html",anatomical_review="virtual/revision_anatomica.html")
        except Exception as exc:
            status.update(virtual_status="failed",virtual_error=str(exc))
            traceback.print_exc()
        save()
        stage("Análisis experimental terminado: revisar anatomía y tramo distal")
    except Exception as exc:
        status.update(status="failed",error=str(exc))
        if isinstance(exc,AutoSeedMissing):status["error_code"]="auto_seed_missing"
        if isinstance(exc,ManualSeedInvalid):status["error_code"]="manual_seed_invalid"
        save()
        traceback.print_exc()
        stage("Análisis detenido sin ruta validada: "+str(exc))
        raise
if __name__=="__main__":main()
