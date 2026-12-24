"""Local CT evidence viewer for research-only Kurimoto Navigator centerline.
Generates multiplanar and oblique views on native CT; never asserts a clinical route.
Run with PythonSlicer. No network or patient identifiers in generated labels.
"""
import argparse, html, json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",type=Path)
    ap.add_argument("centerline",type=Path,help="centerline.json from KurimotoCenterline")
    ap.add_argument("output",type=Path,help="New local directory")
    args=ap.parse_args()
    report=json.loads(args.centerline.read_text(encoding="utf-8"))
    target=json.loads((args.case/"target.json").read_text(encoding="utf-8"))
    with np.load(args.case/"volume.npz",allow_pickle=False) as data:
        ct=data["volume_kji"].astype(np.float32)
        affine=data["ijk_to_ras"]
    inv=np.linalg.inv(affine)
    ras=np.array(report["path_ras_mm"],dtype=float)
    if len(ras)<2:raise ValueError("Path not available")
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    target_ras=np.array(target["target_ras_mm"],dtype=float)
    # Check points are within the CT, skip any mismatched geometry.
    ijk=(inv@np.c_[ras,np.ones(len(ras))].T).T[:,:3]
    if np.any(ijk<0) or np.any(ijk>=np.array(ct.shape[::-1])):
        raise ValueError("Path outside CT geometry")
    cumulative=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ras,axis=0),axis=1))]
    args.output.mkdir(parents=True,exist_ok=False)
    bg=(15,23,42)
    def unit(v):
        n=np.linalg.norm(v)
        if n<1e-8:raise ValueError("Degenerate direction")
        return v/n
    def at(s):
        return np.array([np.interp(s,cumulative,ras[:,i]) for i in range(3)])
    def make_plane(center,right,up,fov,size=220):
        f=np.linspace(-fov/2,fov/2,size)
        xx,yy=np.meshgrid(f,-f)
        r=center[:,None,None]+right[:,None,None]*xx+up[:,None,None]*yy
        q=(inv[:3,:3]@r.reshape(3,-1)+inv[:3,3,None]).reshape(3,size,size)
        p=map_coordinates(ct,q[::-1],order=1,mode="constant",cval=-1024)
        return Image.fromarray(np.uint8(np.clip((p+1250)/1500,0,1)*255)).convert("RGB")
    sections=[]
    for k,b in enumerate(report["geometric_side_components"],1):
        i=b["path_index"]; s=cumulative[i]
        # Incoming tangent; fix frame across all five images, not a scope clock.
        forward=unit(at(s-2)-at(s-9))
        up=np.array([0.,0.,1.]);up-=forward*np.dot(up,forward)
        up_name="S proyectado"
        if np.linalg.norm(up)<0.35:
            up=np.array([0.,1.,0.])-forward*forward[1];up_name="A proyectado"
        up=unit(up); right=unit(np.cross(forward,up))
        size=220; fov=32 if s<110 else 18
        pic=Image.new("RGB",(size*5,size+29),bg);dr=ImageDraw.Draw(pic)
        for j,offset in enumerate([-4,-2,0,2,4]):
            im=make_plane(ras[i]+forward*offset,right,up,fov,size)
            q=ImageDraw.Draw(im);u=size//2;q.line((u-4,u,u+4,u),fill="yellow");q.line((u,u-4,u,u+4),fill="yellow")
            q.text((5,5),up_name,fill="white")
            pic.paste(im,(j*size,29));dr.text((j*size+5,7),f"{offset:+d} mm",fill="white")
        name=f"union_{k:02d}.png";pic.save(args.output/name)
        sections.append(f'<section><h2>Unión geométrica {k}</h2><p>Distancia acumulada: {s:.1f} mm. Identidad anatómica y orientación endoscópica: sin validar.</p><img src="{name}" alt="Cinco cortes oblicuos de TC"></section>')
    # Distal gap plane defined by straight vector only; no pathway inferred.
    endpoint=ras[-1];distance=float(np.linalg.norm(target_ras-endpoint))
    if distance>1e-6:
        x=unit(target_ras-endpoint);up=np.array([0.,0.,1.]);up-=x*np.dot(x,up)
        if np.linalg.norm(up)<0.35:up=np.array([0.,1.,0.])-x*x[1]
        up=unit(up);normal=unit(np.cross(x,up));center=(endpoint+target_ras)/2
        size=260;fov=max(40,distance*1.8)
        pic=Image.new("RGB",(size*5,size+29),bg);dr=ImageDraw.Draw(pic)
        for j,offset in enumerate([-2,-1,0,1,2]):
            im=make_plane(center+normal*offset,x,up,fov,size)
            if offset==0:
                q=ImageDraw.Draw(im)
                for p,color in [(endpoint,"yellow"),(target_ras,"red")]:
                    v=p-center;u=(np.dot(v,x)/fov+.5)*(size-1);w=(.5-np.dot(v,up)/fov)*(size-1)
                    q.ellipse((u-6,w-6,u+6,w+6),outline=color,width=2)
            pic.paste(im,(j*size,29));dr.text((j*size+5,7),f"{offset:+d} mm",fill="white")
        pic.save(args.output/"distal.png")
        sections.append(f'<section><h2>Tramo distal sin resolver</h2><p>Separación tridimensional: {distance:.1f} mm. Amarillo: extremo predicho; rojo: diana. No se ha dibujado una conexión.</p><img src="distal.png" alt="Cinco cortes oblicuos entre extremo y diana"></section>')
    content="""<!doctype html><html lang="es"><meta charset="utf-8"><title>Kurimoto | revisión local</title>
    <style>body{font:16px system-ui;color:#e5e7eb;background:#0f172a;max-width:1200px;margin:auto;padding:24px}h1{font-size:28px}h2{font-size:20px}section{background:#1e293b;margin:16px 0;padding:16px;border-radius:10px}img{display:block;max-width:100%;height:auto}p{line-height:1.5;color:#cbd5e1}.warning{border-left:4px solid #fbbf24;padding:12px;background:#1e293b}</style>
    <h1>Kurimoto Navigator — revisión tomográfica</h1><p class="warning">Investigación. Las uniones del grafo no equivalen necesariamente a bifurcaciones anatómicas. Los cortes están orientados respecto al eje local, no al reloj endoscópico. No usar como guía de biopsia.</p>"""
    content+="".join(sections)+"</html>"
    (args.output/"revision.html").write_text(content,encoding="utf-8")
    print(f"Created {len(sections)} review sections locally.")
if __name__=="__main__":
    main()
