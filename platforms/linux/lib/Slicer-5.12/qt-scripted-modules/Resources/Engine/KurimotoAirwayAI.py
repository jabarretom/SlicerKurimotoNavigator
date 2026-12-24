"""Local research-only inference using an already installed NNUNet airway model.
Run with Slicer's PythonSlicer. No network, no route or clinical validation.
"""
import argparse
import json
import os
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", type=Path, help="Directory exported by Kurimoto Navigator")
    ap.add_argument("output", type=Path, help="New local output directory")
    ap.add_argument("--roi", type=int, nargs=6, metavar=("K0","K1","J0","J1","I0","I1"),
                    help="Optional KJI crop. Omit for entire CT.")
    ap.add_argument("--model", type=Path, help="Existing trained model directory")
    ap.add_argument("--device", default="auto", choices=["auto","cpu","cuda"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS",str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS",str(args.threads))
    os.environ.setdefault("nnUNet_compile","false")
    import numpy as np
    import torch
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    from totalsegmentator import nnunet  # registers custom trainer
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    target=json.loads((args.case/"target.json").read_text(encoding="utf-8"))
    with np.load(args.case/"volume.npz",allow_pickle=False) as data:
        a=data["volume_kji"]
        affine=data["ijk_to_ras"]
    # First prototype handles axis-aligned, conventional radiological acquisitions only.
    diagonal=np.diag(affine[:3,:3])
    if not np.allclose(affine[:3,:3],np.diag(diagonal),atol=1e-5) or not (diagonal[0]<0 and diagonal[1]<0 and diagonal[2]>0):
        raise ValueError("Unsupported IJK orientation; requires explicit reorientation before inference")
    if list(a.shape[::-1]) != target["dimensions_ijk"]:
        raise ValueError("Volume geometry does not match target manifest")
    bounds=args.roi or [0,a.shape[0],0,a.shape[1],0,a.shape[2]]
    k0,k1,j0,j1,i0,i1=bounds
    origin=np.asarray([k0,j0,i0])
    end=np.asarray([k1,j1,i1])
    t=np.asarray(target["target_ijk"])[::-1]
    if np.any(origin<0) or np.any(end>np.asarray(a.shape)) or np.any(origin>=end) or np.any(t<origin) or np.any(t>=end):
        raise ValueError("Invalid crop or target outside crop")
    shape=a.shape
    # Match nnU-Net model's canonical RAS, array order Z,Y,X.
    image=np.ascontiguousarray(a[k0:k1,j0:j1,i0:i1][:,::-1,::-1][None],dtype=np.float32)
    del a
    spacing=np.abs(diagonal)[::-1]
    from KurimotoSetup import model_dir
    model=model_dir()
    if args.model is not None and args.model.resolve()!=model.resolve():
        raise ValueError("Solo se admite el checkpoint oficial comprobado.")
    label_names=json.loads((model/"dataset.json").read_text(encoding="utf-8"))["labels"]
    if label_names.get("lung_airways")!=1:
        raise ValueError("Model label mapping does not match expected lumen label")
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    print(f"Device: {device}; ROI: {image.shape}; model: {model.name}",flush=True)
    predictor=nnUNetPredictor(tile_step_size=0.65,use_gaussian=True,use_mirroring=False,
        perform_everything_on_device=device=="cuda",device=torch.device(device),verbose=False,allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(str(model),use_folds=(0,))
    pred=predictor.predict_single_npy_array(image,{"spacing":spacing.tolist()})
    pred=np.ascontiguousarray(pred[:,::-1,::-1],dtype=np.uint8)
    del image
    np.savez_compressed(args.output/"roi_labels.npz",mask=pred,bounds=bounds)
    # Save lumen-only labelmap at the original CT geometry, outside ROI = not evaluated.
    full=np.zeros(shape,dtype=np.uint8)
    full[k0:k1,j0:j1,i0:i1]=(pred==1)
    lps=np.diag([-1,-1,1,1])@affine
    itk=sitk.GetImageFromArray(full)
    itk.SetOrigin(tuple(lps[:3,3]))
    itk.SetSpacing(tuple(np.abs(diagonal)))
    itk.SetDirection(tuple((lps[:3,:3]/np.abs(diagonal)).ravel()))
    sitk.WriteImage(itk,str(args.output/"airway_lumen.nrrd"),True)
    pts=np.argwhere(pred==1)
    nearest_dist=None
    nearest_world=None
    if len(pts):
        distances=np.linalg.norm((pts+origin-t)*spacing,axis=1)
        index=int(np.argmin(distances))
        nearest_dist=float(distances[index])
        nearest_world=(affine@np.r_[(pts[index]+origin)[::-1],1])[:3].tolist()
    cc,n=ndi.label(pred==1,structure=ndi.generate_binary_structure(3,1))
    sizes=np.bincount(cc.ravel());sizes[0]=0
    summary={"research_only":True,"model":model.parent.name,"device":device,
       "roi_kji":bounds,"full_volume":args.roi is None,"lumen_voxels":int(len(pts)),
       "components_6_neighbor":int(n),"largest_component_voxels":int(sizes.max()),
       "nearest_predicted_lumen_distance_mm":nearest_dist,"nearest_predicted_lumen_ras_mm":nearest_world,
       "route_status":"not_calculated","validated":False,
       "warning":"Distance to a predicted voxel is not proof of bronchial continuity or accessibility."}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":
    main()
