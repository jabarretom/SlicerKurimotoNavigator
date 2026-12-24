"""Local experimental virtual bronchoscopy and CT evidence sequence.
No clinical route validation; stops at the predicted lumen endpoint.
"""
import argparse,json,math,html,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageFont
def font(size):
    import os
    from pathlib import Path
    fonts = ["DejaVuSans.ttf"]
    if os.name == "nt":
        fonts.extend([str(Path(os.environ.get("WINDIR", r"C:\Windows"))/"Fonts"/f) for f in ("segoeui.ttf", "arial.ttf")])
    for name in fonts:
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default(size=size)
def unit(v):
    n=np.linalg.norm(v)
    if n<1e-8:raise ValueError("Degenerate vector")
    return v/n
ORIENTATION_VERSION = "ras-anterior-transport-v1"
ANTERIOR = np.array([0.,1.,0.])
SUPERIOR = np.array([0.,0.,1.])
RIGHT = np.array([1.,0.,0.])

def projected(axis, forward):
    return axis - forward * float(axis @ forward)

def transport_up(prev_f, prev_u, f):
    # Minimal rotation of tangent, not repeated independent look-at frames.
    c = float(np.clip(prev_f @ f,-1,1))
    v = np.cross(prev_f,f)
    if c > -1+1e-8:
        up = prev_u + np.cross(v,prev_u) + np.cross(v,np.cross(v,prev_u))/(1+c)
    else:
        # Exact antiparallel tangent is ambiguous; keep previous up, then project.
        up = prev_u.copy()
    return unit(projected(up,f))

def camera_frames(path, cum):
    def at(s):
        return np.array([np.interp(s,cum,path[:,i]) for i in range(3)])
    result=[]
    for i,s in enumerate(cum):
        f=unit(at(min(cum[-1],s+6))-at(max(0,s-5)))
        a=projected(ANTERIOR,f)
        reliability=float(np.linalg.norm(a))
        if not result:
            u=unit(a) if reliability>=.25 else unit(projected(SUPERIOR,f))
        else:
            pf,_,pu=result[-1]
            u=transport_up(pf,pu,f)
            if reliability>.20:
                r=unit(np.cross(f,u))
                # Correct gently toward projected A, suppress roll near its singularity.
                desired=float(np.arctan2(a@r,a@u))
                confidence=float(np.clip((reliability-.20)/.35,0,1))
                max_roll=np.deg2rad(8)*float(s-cum[i-1])*confidence
                roll=float(np.clip(desired,-max_roll,max_roll))
                u=unit(np.cos(roll)*u+np.sin(roll)*r)
        r=unit(np.cross(f,u))
        result.append((f,r,u))
    return result

def orientation_info(frame):
    f,r,u=frame
    a=projected(ANTERIOR,f)
    norm=float(np.linalg.norm(a))
    angle=float(np.degrees(np.arctan2(a@r,a@u))) if norm>=.25 else None
    return {"forward_ras":f.tolist(),"right_ras":r.tolist(),"up_ras":u.tolist(),
            "anterior_projection":round(norm,4),"anterior_angle_deg":round(angle,2) if angle is not None else None}

def orientation_text(info):
    a=info["anterior_angle_deg"]
    if a is None:return "Anterior casi axial: referencia A/P no fiable; orientación transportada."
    return f"Anterior proyectado: {a:+.1f}° respecto a las 12 virtuales (0° = arriba)."

def mark_ap(image, frame):
    info=orientation_info(frame)
    a=info["anterior_angle_deg"]
    if a is None:return image
    # Image rows increase down. Positive angles turn toward the right edge.
    theta=np.deg2rad(a); d=ImageDraw.Draw(image)
    cx=(image.width-1)/2;cy=(image.height-1)/2
    radius=min(cx,cy)*.83
    for sign,label in [(1,"A"),(-1,"P")]:
        x=cx+sign*radius*np.sin(theta)
        y=cy-sign*radius*np.cos(theta)
        d.ellipse((x-9,y-9,x+9,y+9),fill="#10202b",outline="#8ce3f1",width=1)
        d.text((x,y),label,font=font(13),fill="#b9f4ff",anchor="mm")
    return image

def visible_axis_pixels(path,cum,i,frame,N,sample_sdf,spacing,return_depth=False):
    """Project only forward samples of existing polyline, using the render camera.
    Conservative visibility: each ray from camera to sample must stay in predicted
    lumen. Do not draw through walls, extrapolate or skip across hidden segments.
    Coordinates are those of render() (square, .9 tangent half-FOV).
    """
    if i>=len(path)-1: return ([],None) if return_depth else []
    f,r,u=frame
    start=path[i]; s0=cum[i]
    end=min(cum[-1],s0+55.)
    step=min(.5,float(np.min(spacing))*.4)
    # Include original vertices to preserve corners, without extending distal end.
    ss=np.unique(np.r_[np.arange(s0,end,step),cum[(cum>s0)&(cum<end)],end])
    xyz=np.column_stack([np.interp(ss,cum,path[:,j]) for j in range(3)])
    pts=[];tip_depth=None
    for q in xyz[1:]:
        delta=q-start; distance=float(np.linalg.norm(delta)); z=float(delta@f)
        if distance>55. or z<1.:
            if pts: break
            continue
        x=float(delta@r)/(.9*z); y=float(delta@u)/(.9*z)
        if abs(x)>.98 or abs(y)>.98:
            if pts: break
            continue
        ray=start[:,None]+delta[:,None]*np.linspace(0.,1.,max(2,int(np.ceil(distance/step))+1))[None,:]
        if np.any(sample_sdf(ray)<=.10):
            # A hidden portion is not resumed beyond a wall.
            break
        pts.append(((x+1)*(N-1)/2,(1-y)*(N-1)/2))
        tip_depth=z
    return (pts,tip_depth) if return_depth else pts

def simplified_visible_tip(pixels, size):
    """Return a short, straight terminal visual cue anchored to visible samples.
    Accept a chord only when its ordered samples stay within one source pixel,
    with no substantial backward motion. Never change the actual 3D axis.
    A tightly folded or straight-on projection can reduce to the tip alone.
    """
    if not pixels:return []
    pts=np.asarray(pixels,dtype=float)
    tip=pts[-1]
    tolerance=max(.6,min(1.0,min(size)/200.))
    # A modest length avoids an oversized cue near the camera.
    limit=.25*min(size)
    start=tip
    for j in range(len(pts)-2,-1,-1):
        v=tip-pts[j]
        length=float(np.linalg.norm(v))
        if length>limit:break
        if length<1e-6:continue
        u=v/length
        section=pts[j:]-pts[j]
        t=section@u
        if (np.any(t< -tolerance) or np.any(t>length+tolerance)
                or np.any(np.maximum.accumulate(t)-t>tolerance)
                or np.any(np.linalg.norm(section-t[:,None]*u,axis=1)>tolerance)):
            break
        start=pts[j]
    if np.linalg.norm(tip-start)<2.:
        return [tuple(tip)]
    # Stay within the pixel footprint of the visible samples, not a shortcut
    # across another branch. Raster check stricter than the geometric tolerance.
    footprint=Image.new("L",size,0)
    ImageDraw.Draw(footprint).line([tuple(q) for q in pts],fill=255,width=3)
    candidate=Image.new("L",size,0)
    ImageDraw.Draw(candidate).line([tuple(start),tuple(tip)],fill=255,width=1)
    if np.any((np.asarray(candidate)>0)&(np.asarray(footprint)==0)):
        return [tuple(tip)]
    return [tuple(start),tuple(tip)]

def draw_visible_axis(image,pixels):
    guided=image.copy()
    clean=simplified_visible_tip(pixels,image.size)
    if not clean:return guided
    d=ImageDraw.Draw(guided)
    if len(clean)>1:
        d.line(clean,fill="#49ff78",width=2)
    # Red endpoint is the last visible sample, not the pulmonary target.
    x,y=clean[-1]
    radius=max(2,round(min(image.size)*.015))
    d.ellipse((x-radius,y-radius,x+radius,y+radius),fill="#ff3038",outline="#65151b")
    return guided

def frame_aperture_map(path,i,frame,depth,dirs,N,sample_sdf):
    """A camera-aligned perspective cut of actually visible predicted lumen.
    Every diagram uses its own camera, with the same rays and first-wall depth
    as the virtual image. A separated projected region need not be a branch.
    """
    f,r,u=frame; center=path[i]
    forward=dirs.T@f
    axial=depth*forward
    # No rays beyond the range actually traced by render(), including misses.
    axial_path=(path[i:]-center)@f
    def candidate_at(z,ll):
        crossings=np.flatnonzero((axial_path[:-1]<z)&(axial_path[1:]>=z))
        if not len(crossings):return 0
        k=int(crossings[0])
        t=(z-axial_path[k])/(axial_path[k+1]-axial_path[k])
        q=path[i+k]*(1-t)+path[i+k+1]*t
        delta=q-center
        x=float(delta@r)/(.9*z);y=float(delta@u)/(.9*z)
        if abs(x)>1 or abs(y)>1:return 0
        # Confirm exact sightline rather than borrowing a neighboring ray.
        length=float(np.linalg.norm(delta))
        ray=center[:,None]+delta[:,None]*np.linspace(0,1,max(2,int(np.ceil(length/.2))+1))[None,:]
        if np.any(sample_sdf(ray)<=.10):return 0
        return int(ll[round((1-y)*(N-1)/2),round((x+1)*(N-1)/2)])
    planes=[]
    # Large central bifurcations are often visible farther than 22 mm.
    # Evaluate the original camera's traced rays down to (not past) 54 mm.
    def aperture_at(z):
        reach=np.flatnonzero(axial>=z+.20)
        aperture=np.zeros(N*N,bool)
        if len(reach):
            p=center[:,None]+dirs[:,reach]*(z/forward[reach])
            aperture[reach]=sample_sdf(p)>.10
        ll,count=ndi.label(aperture.reshape(N,N))
        sizes=np.bincount(ll.ravel(),minlength=count+1)
        ids=[j for j in range(1,count+1) if sizes[j]>=max(5,int(N*N*.003))]
        c=candidate_at(z,ll)
        if c not in ids:c=0
        return (float(z),ll,ids,c)
    for z in np.arange(2.,55.,2.):
        plane=aperture_at(z)
        if plane[2]:planes.append(plane)
    if not planes:
        return frame_sketch(None,[],0,frame)[0],{"depth":None,"regions":0,"candidate":False,"schematic":False,"support":"none","highlight":False}
    def persistent(a,b):
        # Count one-to-one projected openings that persist across adjacent
        # planes. A newly split connected region does not yet count twice.
        if abs(a[0]-b[0]-2.)>1e-6 and abs(b[0]-a[0]-2.)>1e-6:return False
        la,lb=a[1],b[1]
        matches=[]
        for j in a[2]:
            region=la==j
            sizes=np.bincount(lb[region],minlength=int(lb.max())+1)
            for k in b[2]:
                if sizes[k] >= .5*min(np.count_nonzero(region),np.count_nonzero(lb==k)):
                    matches.append((j,k))
        return sum(sum(x[0]==j for x in matches)==1 and sum(x[1]==k for x in matches)==1
                   for j,k in matches)>=2
    separated=[p for p in planes if len(p[2])>=2]
    stable=[]
    for a,b in zip(planes,planes[1:]):
        if len(a[2])>=2 and len(b[2])>=2 and persistent(a,b):
            stable.extend((a,b))
    if stable:
        # Do not choose a nearer, still confluent yellow lumen simply
        # because it intersects the path. Favor the first resolved split.
        near=min(p[0] for p in stable)
        pool=[p for p in stable if p[0]<=near+6.]
        z,ll,ids,c=max(pool,key=lambda p:(bool(p[3]),len(p[2]),-p[0]))
        support="persistent"
    elif separated:
        near=min(p[0] for p in separated)
        pool=[p for p in separated if p[0]<=near+4.]
        z,ll,ids,c=max(pool,key=lambda p:(bool(p[3]),len(p[2]),-p[0]))
        support="single_plane"
    else:
        z,ll,ids,c=max(planes,key=lambda p:(bool(p[3]),-abs(p[0]-8.)))
        support="single_lumen"
    # A single source of truth for E and its color: the directly observed
    # intersection of the candidate axis with this predicted region.
    # The independent support field still reports unresolved divisions.
    groups=[]
    if len(ids)>=3:
        # Refine only hierarchy evidence between camera and chosen distal
        # plane. The chosen plane and original camera never change.
        proximal={p[0]:p for p in planes if p[0]<z}
        for zz in np.arange(1.,z,1.):
            if zz not in proximal:proximal[zz]=aperture_at(zz)
        groups=visible_parent_groups(ll,ids,[proximal[k] for k in sorted(proximal)])
    im,ok,drawn=frame_sketch(ll,ids,c,frame,groups,return_groups=True)
    return im,{"depth":z,"regions":len(ids),"candidate":bool(c),"schematic":ok,"support":support,"highlight":bool(c and ok),"groups":drawn,"group_evidence":len(groups)}


def visible_parent_groups(ll,ids,proximal):
    """Proper subsets of distal apertures sharing a visible proximal region.
    At least two consecutive 1-mm depth planes must support the same subset.
    Require all distal components to map unambiguously to a proximal region.
    No nearest-neighbor guesses, cross-frame tracking or anatomical names.
    """
    observations=[]
    for z,labels,valid,_ in proximal:
        clusters={}
        for ident in ids:
            vals=labels[ll==ident]
            hits=np.bincount(vals,minlength=int(labels.max())+1)
            matches=[j for j in valid if hits[j]>=.90*len(vals)]
            if len(matches)!=1:break
            clusters.setdefault(matches[0],[]).append(ident)
        else:
            found={frozenset(v):(labels==j) for j,v in clusters.items() if 1<len(v)<len(ids)}
            observations.append((z,found))
            continue
        observations.append((z,{}))
    supported={}
    for (a,ga),(b,gb) in zip(observations,observations[1:]):
        if abs(b-a-1.)>1e-6:continue
        for members in ga.keys() & gb.keys():
            # Keep the deepest proximal evidence, nearest the split.
            supported[members]=(b,gb[members])
    # A tree cannot have overlapping non-nested groups. Ambiguous sets
    # are dropped, never resolved by choosing the nearest centroid.
    clean=[]
    for members,(z,mask) in supported.items():
        if any(members & q and not(members<=q or q<=members) for q in supported):continue
        clean.append((members,z,mask))
    return sorted(clean,key=lambda v:(len(v[0]),v[1],tuple(sorted(v[0]))))

def projection_items(ll,ids):
    """Leaf ellipses in raw camera pixel coordinates (x right, y down).
    The 2nd moment ellipse retains its projected principal-axis orientation.
    """
    out=[]
    for ident in ids:
        yy,xx=np.nonzero(ll==ident)
        if not len(xx):continue
        points=np.column_stack((xx,yy)).astype(float);center=points.mean(axis=0)
        cov=np.cov(points.T) if len(points)>2 else np.eye(2)*.25
        vals,vecs=np.linalg.eigh(cov)
        axes=np.maximum(.65,2*np.sqrt(np.maximum(vals,0.)))[::-1]
        basis=vecs[:,::-1]
        out.append({"id":ident,"center":center,"axes":axes,"basis":basis})
    return sorted(out,key=lambda q:(q["center"][1],q["center"][0]))

def ellipse_points(center,axes,basis):
    t=np.linspace(0,2*np.pi,160,endpoint=False)
    return center+np.column_stack((axes[0]*np.cos(t),axes[1]*np.sin(t)))@basis.T

def frame_sketch(ll,ids,candidate,frame,groups=(),return_groups=False):
    """Schematic projection with a single isotropic camera-centred transform.
    Positions and angles derive from the same rays as the image. Ellipses
    approximate shapes; grouping is geometric, not proof of named branches.
    """
    W=880; cx=cy=W/2; R=375
    im=Image.new("RGB",(W,W),"white");d=ImageDraw.Draw(im)
    ink=(35,38,42);amber=(255,239,177);muted=(75,85,99)
    def result(ok,n):
        image=im.resize((440,440),Image.Resampling.LANCZOS)
        return (image,ok,n) if return_groups else (image,ok)
    if ll is None:
        d.text((cx,cy),"Sin luz visible en los planos evaluados",font=font(30),fill=muted,anchor="mm")
        return result(False,0)
    items=projection_items(ll,ids)
    if not items:
        d.text((cx,cy),"Distribución no resoluble",font=font(34),fill=muted,anchor="mm")
        return result(False,0)
    h,w=ll.shape;origin=np.array([(w-1)/2,(h-1)/2])
    # All fitted outlines are convex. Separating-axis test avoids
    # allocating large per-opening masks at clinical viewport sizes.
    def overlap(a,b):
        if np.any(a.max(0)<b.min(0)) or np.any(b.max(0)<a.min(0)):return False
        edges=np.vstack((np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b))
        normals=np.column_stack((-edges[:,1],edges[:,0]))
        normals=normals[np.linalg.norm(normals,axis=1)>1e-9]
        pa=a[:,0,None]*normals[:,0]+a[:,1,None]*normals[:,1]
        pb=b[:,0,None]*normals[:,0]+b[:,1,None]*normals[:,1]
        return not np.any((pa.max(0)<pb.min(0))|(pb.max(0)<pa.min(0)))
    polys={q["id"]:ellipse_points(q["center"],q["axes"],q["basis"]) for q in items}
    # If approximating ellipses overlap despite separate observed components,
    # shrink the radii but never translate, re-centre or rotate the apertures.
    for i,a in enumerate(items):
        for b in items[i+1:]:
            if overlap(polys[a["id"]],polys[b["id"]]):
                distance=float(np.linalg.norm(a["center"]-b["center"]))
                for q in (a,b):
                    q["axes"]*=min(1.,.44*distance/max(q["axes"]))
                    polys[q["id"]]=ellipse_points(q["center"],q["axes"],q["basis"])
    outlines=[]
    from scipy.spatial import ConvexHull
    for members,z,parent_mask in groups:
        yy,xx=np.nonzero(parent_mask)
        if not len(xx):continue
        base=np.column_stack((xx,yy)).astype(float)
        child=[polys[j] for j in members]
        inner=[poly for subset,poly in outlines if subset<members]
        points=np.vstack([base,*child,*inner])
        # Draw a rounded enclosing outline oriented with the actual proximal
        # projected region. Use its convex hull if the oval crowds a neighbor.
        center=base.mean(axis=0)
        vals,basis=np.linalg.eigh(np.cov(base.T) if len(base)>2 else np.eye(2))
        axes=np.maximum(.65,2*np.sqrt(np.maximum(vals,0.)))
        required=np.max(np.linalg.norm(((points-center)@basis)/axes,axis=1))
        poly=ellipse_points(center,axes*max(1.,required)*1.025,basis)
        outsiders=[p for j,p in polys.items() if j not in members]+[p for subset,p in outlines if not subset<=members]
        def acceptable(poly):
            return not any(overlap(poly,p) for p in outsiders)
        if not acceptable(poly):
            try:
                hull=points[ConvexHull(points).vertices]
                hc=hull.mean(axis=0);poly=hc+(hull-hc)*1.025
            except Exception:continue
            if not acceptable(poly):continue
        outlines.append((members,poly))
    extent=max(float(np.linalg.norm(poly-origin,axis=1).max()) for poly in [*polys.values(),*(p for _,p in outlines)])
    # Fit the whole projected grouping to the symbolic outer ring. Use a
    # single isotropic zoom (capped at 1.8x the previous viewport scale);
    # relative projected diameters, centers, angles and nesting are retained.
    # Never inflate individual apertures or force a small lumen to fill a ring.
    viewport_scale=(W-100)/max(1,w-1,h-1)
    scale=min(1.8*viewport_scale,(R-10)/max(1.,extent))
    def transform(poly):return (poly-origin)*scale+np.array([cx,cy])
    d.ellipse((cx-R,cy-R,cx+R,cy+R),outline=ink,width=4)
    # Larger/outer parent outlines first. They are neutral white containers,
    # never yellow, even if they contain E.
    for members,poly in sorted(outlines,key=lambda q:-len(q[0])):
        p=list(map(tuple,transform(poly)));d.line(p+[p[0]],fill=ink,width=4,joint="curve")
    for item in items:
        ident=item["id"];poly=transform(polys[ident]);p=list(map(tuple,poly))
        d.polygon(p,fill=amber if ident==candidate else "white")
        d.line(p+[p[0]],fill=ink,width=4,joint="curve")
        # The component identities remain in the geometry, but the only
        # visible lumen label is E, and only on the intersected candidate.
        if ident==candidate:
            center=transform(item["center"])
            b=float(min(item["axes"])*scale)
            if b>=9:
                d.text(tuple(center),"E",font=font(int(min(42,max(14,b*.70)))),fill=ink,anchor="mm")
    info=orientation_info(frame);angle=info["anterior_angle_deg"]
    if angle is not None:
        theta=np.deg2rad(angle)
        for sign,label in [(1,"A"),(-1,"P")]:
            d.text((cx+sign*410*np.sin(theta),cy-sign*410*np.cos(theta)),label,
                   font=font(29),fill=muted,anchor="mm")
    return result(True,len(outlines))


def schematic(best, r, u, fov, station):
    """Original schematic from the same segmented plane. No atlas substitution."""
    W,H=600,742
    im=Image.new("RGB",(W,H),"white"); d=ImageDraw.Draw(im)
    ink=(30,41,59); muted=(85,100,115)
    d.text((24,17),f"Estación {station} · esquema de luces",font=font(22),fill=ink)
    d.text((24,48),"Geometría predicha · no validada anatómicamente",font=font(14),fill=muted)
    x0,y0,S=60,76,480
    d.rectangle((x0,y0,x0+S,y0+S),outline=(205,212,221),width=1)
    # Reference circle only, never a wall; full square field remains visible.
    d.ellipse((x0+4,y0+4,x0+S-4,y0+S-4),outline=(223,229,235),width=1)
    if best is None:
        d.text((105,300),"Sin intersección comprobable",font=font(22),fill=muted)
        d.text((24,572),"No se genera un esquema anatómico sustitutivo.",font=font(15),fill=muted)
    else:
        _,ll,candidate,others,offset,point,significant,gray=best
        ids=sorted(set(significant)|{candidate})
        # Upsample the mask, apply gentle contour interpolation only within
        # a small physical distance; keep each component and guard area/topology.
        canvas=np.full((S,S,3),255,np.uint8)
        guide=np.asarray(Image.fromarray(ll.astype(np.int32)).resize((S,S),Image.Resampling.NEAREST))
        selected=[(ident,((252,219,158),(158,96,10)) if ident==candidate else
                   ((166,226,228),(20,108,119)) if ident in others else
                   ((229,233,238),(126,140,154))) for ident in ids]
        for ident,(fill,edge) in selected:
            raw=guide==ident
            sigma=min(.35*S/fov,max(1,.16*np.sqrt(np.count_nonzero(raw)/np.pi)))
            soft=ndi.gaussian_filter(raw.astype(np.float32),sigma=sigma)>=.5
            # Refuse any topology change or spread into another component.
            soft &= (guide==0)|raw
            if (not soft.any() or ndi.label(soft)[1]!=ndi.label(raw)[1]
                or np.count_nonzero(soft ^ raw)>max(2,.15*np.count_nonzero(raw))
                or np.any(soft & (ndi.distance_transform_edt(~raw)>.5*S/fov))
                or np.any(raw & (ndi.distance_transform_edt(~soft)>.5*S/fov))):
                soft=raw
            canvas[soft]=fill
            rim=soft & ~ndi.binary_erosion(soft,iterations=2)
            canvas[rim]=edge
        # Preserve reference circle behind white regions when possible; no clipping.
        layer=Image.fromarray(canvas); mask=Image.fromarray(np.uint8(np.any(canvas!=255,axis=2))*255)
        im.paste(layer,(x0,y0),mask)
        d=ImageDraw.Draw(im)
        d.text((24,572),f"Plano {offset:+d} mm · campo {fov:g} mm · círculo de referencia",font=font(15),fill=muted)
        if any(np.any(ll[edge,:]==ident) or np.any(ll[:,edge]==ident) for ident in ids for edge in [0,-1]):
            d.text((24,595),"Al menos una luz alcanza el borde del campo.",font=font(14),fill=(158,96,10))
        else:
            d.text((24,595),"No representa tabiques ni orificios endoscópicos reales.",font=font(14),fill=muted)
    # Separate orientation glyphs avoid conflicting perimeter labels. RAS
    # projected into the exact same oblique plane / camera-aligned basis.
    d.text((24,627),"Proyección de ejes del paciente (RAS):",font=font(14),fill=ink)
    for j,(axis,label) in enumerate(zip(np.eye(3),["R · derecha","A · anterior","S · superior"])):
        cx=95+200*j;cy=660; v=np.array([axis@r,-axis@u]); n=np.linalg.norm(v)
        d.ellipse((cx-13,cy-13,cx+13,cy+13),outline=(205,212,221))
        if n>=.25:
            end=np.array([cx,cy])+12*v; start=np.array([cx,cy]); a=v/n; perp=np.array([-a[1],a[0]])
            d.line([tuple(start),tuple(end)],fill=ink,width=2)
            d.polygon([tuple(end),tuple(end-4*a+3*perp),tuple(end-4*a-3*perp)],fill=ink)
        else:
            d.ellipse((cx-2,cy-2,cx+2,cy+2),fill=muted)
        d.text((cx,683),label,font=font(12),fill=muted,anchor="ms")
    for x,txt,col in [(24,"Eje candidato",(158,96,10)),(210,"Lateral con apoyo",(20,108,119)),(418,"Otra luz",(126,140,154))]:
        d.rounded_rectangle((x,704,x+14,718),radius=3,fill=col)
        d.text((x+20,702),txt,font=font(14),fill=ink)
    return im

def hierarchy_evidence(best, groups, correspondence, cross_index):
    """One-to-one local matches only. This is not an anatomical tree."""
    if best is None:return None
    _,ll,candidate,others,offset,point,significant,gray=best
    matches=[set(v) for v in correspondence]
    # If multiple plane regions intersect one off-axis component, or two
    # components intersect the same region, do not assign distinct branches.
    # A component contacting remote path points can be a loop, not a daughter.
    unique=[a for a,g in zip([next(iter(v)) if len(v)==1 and
            sum(bool(v & w) for w in matches)==1 else None for v in matches],groups)
            if a is not None and max(g["contacts"])-min(g["contacts"])<=2]
    ids=[candidate]+sorted(set(unique))
    centers=[]; shapes=[]
    for ident in ids:
        y,x=np.nonzero(ll==ident)
        if not len(x):return None
        centers.append([float(x.mean()),float(y.mean())])
        # Direction and bounded eccentricity of the actual region; the
        # normalized maximum diameter is not a physical measurement.
        if len(x)>2:
            vals,vecs=np.linalg.eigh(np.cov(np.stack([x,y])))
            ratio=float(np.clip(np.sqrt(max(0,vals[0])/max(vals[1],1e-9)),.78,1))
            axis=vecs[:,1]; angle=float(np.arctan2(axis[1],axis[0]))
        else:ratio,angle=1.,0.
        shapes.append([ratio,angle])
    return {"centroids":centers,"shapes":shapes,"regions":len(ids),"excluded":len(set(significant)-set(ids)),
            "ambiguous":len(set(others)-set(unique)),"cross_index":float(cross_index),
            "offset":int(offset)}

def schematic_layout(centroids):
    """Schematic relative angles/ordering, not physical size or wall geometry."""
    points=np.asarray(centroids,float); n=len(points)
    if n==1:return [(0.,0.,.48)]
    mean=points.mean(axis=0);p=points-mean
    m=np.linalg.norm(p,axis=1).max()
    if m<=1e-8:return []
    p=p/m*.50
    out=[]
    for i,c in enumerate(p):
        distances=np.linalg.norm(p-c,axis=1);distances[i]=np.inf
        rad=min(.44,.46*float(distances.min()),.94-float(np.linalg.norm(c)))
        if rad<.015:return []
        out.append((float(c[0]),float(c[1]),rad))
    return out

def hierarchy_diagram(ev, next_ev, station, next_station):
    """Original manual-style hierarchy: outer ring is a symbolic grouping.
    Nested panel is the *next station on the same calculated axis*, not a
    claim of a visible shared carina or an anatomical generation.
    """
    W,H=680,760; im=Image.new("RGB",(W,H),"white");d=ImageDraw.Draw(im)
    ink=(30,32,36); amber=(255,210,77); pale=(255,239,177); muted=(79,87,94)
    d.text((28,18),f"Estación {station} · dibujo jerárquico",font=font(25),fill=ink)
    d.text((28,54),"Esquema de investigación · sin escala anatómica",font=font(17),fill=muted)
    cx,cy,R=340,338,256
    def circle(x,y,r,fill="white",width=3):
        d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=ink,width=width)
    def aperture(x,y,r,shape,fill,width=3):
        ratio,angle=shape
        if ratio>.98:circle(x,y,r,fill,width);return
        t=np.linspace(0,2*np.pi,160,endpoint=False)
        X=r*np.cos(t);Y=r*ratio*np.sin(t);c=np.cos(angle);a=np.sin(angle)
        poly=list(zip(x+c*X-a*Y,y+a*X+c*Y))
        d.polygon(poly,fill=fill);d.line(poly+[poly[0]],fill=ink,width=width,joint="curve")
    layout=schematic_layout(ev["centroids"]) if ev else []
    nested=False
    if not layout:
        d.text((340,338),"Sin evidencia suficiente",font=font(24),fill=muted,anchor="mm")
    elif len(layout)==1:
        aperture(cx,cy,R*.53,ev["shapes"][0],amber)
        d.text((cx,cy),"E",font=font(30),fill=ink,anchor="mm")
        d.text((cx,cy+R*.72),"Sin división demostrada",font=font(19),fill=muted,anchor="mm")
    else:
        # The outer circle is a conceptual grouping, not a segmented parent.
        circle(cx,cy,R,width=3)
        for idx,(x,y,r) in enumerate(layout):
            X,Y,rad=cx+x*R,cy+y*R,r*R
            aperture(X,Y,rad,ev["shapes"][idx],pale if idx==0 else "white")
            # Only immediate next supported station; never skip ambiguous stations.
            if idx==0 and next_ev is not None and rad>=65:
                child=schematic_layout(next_ev["centroids"])
                if len(child)>1 and min(c[2]*rad*.70 for c in child)>=8:
                    nested=True
                    for j,(a,b,rr) in enumerate(child):
                        aperture(X+a*rad*.72,Y+b*rad*.72,rr*rad*.72,next_ev["shapes"][j],amber if j==0 else "white",2)
                    d.text((X,Y-rad*.76),"E",font=font(16),fill=ink,anchor="mm")
                    d.text((X,Y+rad*.77),f"Est. {next_station}",font=font(14),fill=ink,anchor="mm")
            if idx==0 and not nested:
                if rad>=14:d.text((X,Y),"E",font=font(min(25,max(12,int(rad*.55)))),fill=ink,anchor="mm")
    d.text((28,610),"E: eje candidato  ·  Blanco: otras regiones",font=font(16),fill=ink)
    d.text((28,635),"Círculo exterior: agrupación gráfica, no pared bronquial.",font=font(15),fill=muted)
    if nested:
        d.text((28,658),f"Detalle interior: estación {next_station}, en su orientación propia.",font=font(15),fill=muted)
    else:
        d.text((28,658),"No se dibujan subdivisiones sin evidencia local suficiente.",font=font(15),fill=muted)
    if ev:
        d.text((28,682),f"Plano {ev['offset']:+d} mm · regiones adicionales en mapa original: {ev['excluded']}.",font=font(15),fill=muted)
    d.text((28,710),"No asigna nombres, carinas ni reloj endoscópico.",font=font(16),fill=muted)
    return im,nested

def camera_opening_tree(depth,dirs,frame,N):
    """Nested visible depth regions in the exact rendering pixel grid.
    A depth contour is a geometric recess, not necessarily an anatomical ostium.
    No ray is extended beyond its recorded trace.
    """
    axial=(np.asarray(depth)*(dirs.T@frame[0])).reshape(N,N)
    # Each threshold is a subset of the preceding one, so parent membership
    # cannot be inferred from proximity or manufactured by arranging ellipses.
    minimum=max(5,int(N*N*.003))
    planes=[]
    for z in range(2,55):
        labels,count=ndi.label(axial>=z+.20)
        sizes=np.bincount(labels.ravel(),minlength=count+1)
        planes.append((z,labels,[j for j in range(1,count+1) if sizes[j]>=minimum]))
    def components(k,mask):
        z,ll,ids=planes[k]
        v=ll[mask]
        count=np.bincount(v,minlength=int(ll.max())+1)
        return [ll==j for j in ids if count[j]>=minimum and count[j]==np.count_nonzero(ll==j)]
    def persists(k,part):
        if k+1>=len(planes):return False
        return bool(components(k+1,part))
    nodes=[]
    def descend(mask,k,parent):
        ident=len(nodes)
        node={"mask":mask,"depth":planes[k][0],"parent":parent,"children":[]}
        nodes.append(node)
        # A parent starting at the camera may cover nearly the entire screen.
        # For an initial single tube use the first actual narrower contour,
        # never resize its pixels or squeeze its children.
        current=mask
        split=None
        for j in range(k+1,len(planes)-1):
            parts=components(j,current)
            if not parts:break
            stable=[p for p in parts if persists(j,p)]
            if len(stable)>=2:
                split=(j,stable)
                break
            if len(parts)==1:
                current=parts[0]
                if parent is None and np.count_nonzero(node["mask"])>.68*N*N:
                    node["mask"]=current
                    node["depth"]=planes[j][0]
            else:
                # A transient split does not define a hierarchy; keep the
                # union so subsequent sustained descendants can be assessed.
                current=np.logical_or.reduce(parts)
        if split:
            j,parts=split
            for child in parts:
                if np.all(~child|node["mask"]):
                    node["children"].append(descend(child,j,ident))
        return ident
    if planes:
        z,ll,ids=planes[0]
        for j in ids:descend(ll==j,0,None)
    return nodes

def camera_frame_diagram(depth,dirs,frame,N,projected_axis,tip_depth=None):
    """Draw the same camera pixels, no recentering, scaling or invented outlines.
    E is the deepest evidenced region containing the exact visible tip.
    The guide is derived once from the same visible samples as the virtual image.
    """
    nodes=camera_opening_tree(depth,dirs,frame,N)
    tip=projected_axis[-1] if projected_axis else None
    selected=None
    if tip is not None:
        x,y=map(lambda a:int(round(a)),tip)
        if 0<=x<N and 0<=y<N:
            matching=[j for j,q in enumerate(nodes) if q["mask"][y,x]
                      and not np.all(q["mask"]) and (tip_depth is None or q["depth"]<=tip_depth)]
            if matching:
                deepest=max(matching,key=lambda j:nodes[j]["depth"])
                if not any(nodes[k]["mask"][y,x] for k in nodes[deepest]["children"]):
                    selected=deepest
    # Exact uniform raster mapping to the displayed square; the source
    # camera image is shown at 440 px as well. No extra fit/zoom.
    W=880
    im=Image.new("RGB",(W,W),"white")
    ink=(35,38,42);amber=(255,239,177)
    def to_display(x,y):return ((x+.5)*W/N-.5,(y+.5)*W/N-.5)
    for j,node in enumerate(nodes):
        raw=node["mask"]
        large=np.asarray(Image.fromarray(np.uint8(raw)*255).resize((W,W),Image.Resampling.NEAREST))>0
        # Subpixel smoothing only; no topology changes, or movement of the
        # selected guide endpoint into a different projected opening.
        soft=ndi.gaussian_filter(large.astype(np.float32),sigma=max(.7,.48*W/N))>=.5
        if ndi.label(soft)[1]!=ndi.label(large)[1]:soft=large
        if j==selected and tip is not None:
            X,Y=map(lambda a:int(round(a)),to_display(*tip))
            if not soft[Y,X]:soft=large
        # Keep the contours of parent regions; children overwrite their
        # interior, not the neighboring branch. Thin black stroke.
        rim=soft & ~ndi.binary_erosion(soft,iterations=3,border_value=1)
        im.paste(amber if j==selected else "white",mask=Image.fromarray(np.uint8(soft)*255))
        im.paste(ink,mask=Image.fromarray(np.uint8(rim)*255))
    d=ImageDraw.Draw(im)
    if selected is not None:
        # Place E in the selected visible area, away from the red dot,
        # and not inside a more distal region.
        region=nodes[selected]["mask"].copy()
        for k in nodes[selected]["children"]:region &= ~nodes[k]["mask"]
        distance=ndi.distance_transform_edt(region)
        if tip is not None:
            yy,xx=np.indices(region.shape)
            away=np.hypot(xx-tip[0],yy-tip[1])>=max(3,N*.035)
            if np.any(region&away):distance=np.where(away,distance,0)
        Y,X=np.unravel_index(np.argmax(distance),distance.shape)
        if distance[Y,X]>0:
            d.text(to_display(X,Y),"E",font=font(int(np.clip(distance[Y,X]*W/N*1.15,15,40))),fill=ink,anchor="mm")
    info=orientation_info(frame);angle=info["anterior_angle_deg"]
    if angle is not None:
        theta=np.deg2rad(angle)
        for sign,label in [(1,"A"),(-1,"P")]:
            radius=(N-1)/2*.83
            x,y=to_display((N-1)/2+sign*radius*np.sin(theta),(N-1)/2-sign*radius*np.cos(theta))
            d.text((x,y),label,font=font(29),fill=ink,anchor="mm",stroke_width=2,stroke_fill="white")
    # Diagram overlay is exactly the same terminal chord and red endpoint.
    guided=im.copy()
    clean=simplified_visible_tip(projected_axis,(N,N))
    if clean:
        gd=ImageDraw.Draw(guided)
        xy=[to_display(*q) for q in clean]
        if len(xy)>1:gd.line(xy,fill="#49ff78",width=max(2,round(2*W/N)))
        x,y=xy[-1];radius=max(2,round(N*.015))*W/N
        gd.ellipse((x-radius,y-radius,x+radius,y+radius),fill="#ff3038",outline="#65151b",width=max(1,round(W/N)))
    return (im.resize((440,440),Image.Resampling.LANCZOS),
            guided.resize((440,440),Image.Resampling.LANCZOS),
            {"depth":nodes[selected]["depth"] if selected is not None else None,
             "regions":len(nodes),"candidate":selected is not None,"schematic":bool(nodes),
             "groups":sum(bool(n["children"]) for n in nodes),
             "tip":list(map(float,tip)) if tip is not None else None,"tip_depth":float(tip_depth) if tip_depth is not None else None,
             "support":"persistent" if any(n["children"] for n in nodes) else "single_lumen",
             "highlight":selected is not None})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",type=Path)
    ap.add_argument("analysis",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--step-mm",type=float,default=3.)
    ap.add_argument("--size",type=int,default=200)
    args=ap.parse_args()
    status=json.loads((args.analysis/"pipeline.json").read_text(encoding="utf-8"))
    if status.get("status")!="completed":raise ValueError("Analysis not complete")
    report=json.loads((args.analysis/"centerline/centerline.json").read_text(encoding="utf-8"))
    with np.load(args.case/"volume.npz",allow_pickle=False) as d:
        affine=d["ijk_to_ras"];ct=d["volume_kji"].astype(np.float32)
    with np.load(args.analysis/"ai/roi_labels.npz",allow_pickle=False) as d:
        bounds=d["bounds"]; labels=d["mask"]
    k0,k1,j0,j1,i0,i1=map(int,bounds); origin=np.array([k0,j0,i0])
    inv=np.linalg.inv(affine); spacing=np.linalg.norm(affine[:3,:3],axis=0)[::-1]
    path=np.array(report["path_ras_mm"],float)
    if len(path)<2:raise ValueError("Empty path")
    kji=(inv@np.c_[path,np.ones(len(path))].T).T[:,:3][:,::-1]-origin
    voxel=np.rint(kji).astype(int)
    if np.any(voxel<0) or np.any(voxel>=np.array(labels.shape)):raise ValueError("Path outside mask ROI")
    cc,_=ndi.label(labels==1,structure=ndi.generate_binary_structure(3,1))
    c=cc[tuple(voxel[0])]
    if c==0 or np.any(cc[tuple(voxel.T)]!=c):raise ValueError("Path not inside one connected predicted lumen")
    mask=cc==c
    sdf=(ndi.distance_transform_edt(mask,sampling=spacing)-ndi.distance_transform_edt(~mask,sampling=spacing)).astype(np.float32)
    grads=np.array(np.gradient(sdf,*spacing),dtype=np.float32)
    cum=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    def at(s):return np.array([np.interp(s,cum,path[:,i]) for i in range(3)])
    def local_coords(r):return (inv[:3,:3]@r+inv[:3,3,None])[::-1]-origin[:,None]
    def sample(arr,r,order=1,cval=-1):return ndi.map_coordinates(arr,local_coords(r),order=order,mode="constant",cval=cval,prefilter=False)
    orientations=camera_frames(path,cum)
    def render(i):
        center=path[i]; f,r,u=orientations[i];N=args.size
        axis=np.linspace(-1,1,N);xx,yy=np.meshgrid(axis,-axis)
        dirs=f[:,None]+.9*r[:,None]*xx.ravel()+.9*u[:,None]*yy.ravel()
        dirs/=np.linalg.norm(dirs,axis=0)
        depth=np.zeros(N*N,np.float32); hit=np.zeros(N*N,bool);active=np.arange(N*N)
        for _ in range(200):
            if not len(active):break
            pos=center[:,None]+dirs[:,active]*depth[active]
            val=sample(sdf,pos)
            found=val<=0.03
            hit[active[found]]=True
            active=active[~found];val=val[~found]
            depth[active]+=np.clip(val*.55,.12,3.0)
            active=active[depth[active]<55]
        rgb=np.zeros((N*N,3),np.float32)+[13,17,22]
        ids=np.where(hit)[0];pts=center[:,None]+dirs[:,ids]*depth[ids]
        if len(ids):
            # gradient components are physical K,J,I; convert to RAS directions
            grad=np.stack([sample(g,pts,cval=0) for g in grads])
            basis=affine[:3,:3]/spacing[::-1]
            normal=basis@grad[::-1];normal/=np.maximum(np.linalg.norm(normal,axis=0),1e-6)
            cosine=np.maximum(0,np.sum(normal*(-dirs[:,ids]),axis=0))
            light=(.15+.85*cosine**.7)*np.exp(-depth[ids]/35.)
            rgb[ids]=np.array([231,177,153])*light[:,None]+np.array([18,10,10])
        return mark_ap(Image.fromarray(np.uint8(np.clip(rgb,0,255)).reshape(N,N,3)), orientations[i]),depth,dirs
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"frames").mkdir();(args.output/"maps").mkdir();(args.output/"guided").mkdir();(args.output/"frame_maps").mkdir();(args.output/"frame_maps_guided").mkdir()
    groups={}
    for b in report["geometric_side_components"]:
        groups.setdefault(int(b["path_index"]),[]).append(b)
    joints=sorted(groups)
    # Station camera intentionally looks from the upstream side, using the
    # same transported orientation as the CT plane. This is not endoscopic clock validation.
    camera_index={j:int(np.argmin(abs(cum-max(0,cum[j]-4)))) for j in joints}
    inds=set(np.argmin(abs(cum[:,None]-np.arange(0,cum[-1],args.step_mm)[None,:]),axis=0).tolist())
    inds.update(joints);inds.update([0,len(path)-1])
    # Include nearby upstream frames for each candidate union.
    for j in joints:inds.add(camera_index[j])
    inds=sorted(inds)
    frames=[]
    for ix,i in enumerate(inds):
        im,depth,dirs=render(i); name=f"frames/{ix:03d}.jpg";im.save(args.output/name,quality=88)
        projected_axis,tip_depth=visible_axis_pixels(path,cum,i,orientations[i],args.size,lambda r:sample(sdf,r),spacing,return_depth=True)
        guided_name=f"guided/{ix:03d}.png"
        draw_visible_axis(im,projected_axis).save(args.output/guided_name)
        map_im,map_guided,map_info=camera_frame_diagram(depth,dirs,orientations[i],args.size,projected_axis,tip_depth)
        live_name=f"frame_maps/{ix:03d}.png";live_guided=f"frame_maps_guided/{ix:03d}.png"
        map_im.save(args.output/live_name);map_guided.save(args.output/live_guided)
        frames.append({"live_map":live_name,"live_guided":live_guided,"live_info":map_info,"src":name,"guided":guided_name,"axis_visible":bool(projected_axis),"mm":round(float(cum[i]),1),"point":i,"orientation":orientation_info(orientations[i])})
        if ix%20==0:print(f"Vista virtual {ix+1}/{len(inds)}",flush=True)
    # Oblique CT + lumen mask contours in a consistent virtual orientation.
    def plane(center,right,up,N,fov):
        f=np.linspace(-fov/2,fov/2,N);xx,yy=np.meshgrid(f,-f)
        rays=center[:,None]+right[:,None]*xx.ravel()+up[:,None]*yy.ravel()
        q=(inv[:3,:3]@rays+inv[:3,3,None])[::-1]
        v=ndi.map_coordinates(ct,q,order=1,mode="constant",cval=-1024,prefilter=False).reshape(N,N)
        mk=sample(mask.astype(np.uint8),rays,order=0,cval=0).reshape(N,N)>0
        return v,mk
    def anatomy_sheet(center,name,fov=100):
        N=300
        sheet=Image.new("RGB",(3*N,N+30),(15,23,42))
        dr=ImageDraw.Draw(sheet)
        for j,(label,r,u,left,right,top,bottom) in enumerate([
            ("Axial",[-1,0,0],[0,1,0],"R","L","A","P"),
            ("Coronal",[-1,0,0],[0,0,1],"R","L","S","I"),
            ("Sagital",[0,-1,0],[0,0,1],"A","P","S","I")]):
            v,_=plane(center,np.array(r),np.array(u),N,fov)
            patch=Image.fromarray(np.uint8(np.clip((v+1250)/1500,0,1)*255)).convert("RGB")
            q=ImageDraw.Draw(patch); x=(N-1)//2
            for x1,y1,x2,y2 in [(x-16,x,x-5,x),(x+5,x,x+16,x),(x,x-16,x,x-5),(x,x+5,x,x+16)]:
                q.line((x1,y1,x2,y2),fill=(255,210,65),width=2)
            for a,xy in [(left,(6,x-7)),(right,(N-18,x-7)),(top,(x-6,6)),(bottom,(x-6,N-21))]:
                q.text(xy,a,font=font(14),fill="yellow",stroke_width=1,stroke_fill="black")
            # 20 mm physical scale, not a measurement of lumen diameter.
            scale=round(20*(N-1)/fov)
            q.line((8,N-15,8+scale,N-15),fill="white",width=2)
            q.text((8,N-32),"20 mm",font=font(11),fill="white",stroke_width=1,stroke_fill="black")
            sheet.paste(patch,(j*N,30));dr.text((j*N+8,6),label,font=font(14),fill="white")
        sheet.save(args.output/name)
        return name
    root_sheet=anatomy_sheet(path[0],"maps/inicio_mpr.png",120)
    end_sheet=anatomy_sheet(path[-1],"maps/extremo_mpr.png",80)
    target=np.asarray(json.loads((args.case/"target.json").read_text(encoding="utf-8"))["target_ras_mm"],float)
    target_sheet=anatomy_sheet(target,"maps/diana_mpr.png",80)
    maps=[]; hierarchy=[]
    for j,i in enumerate(joints,1):
        s=cum[i]; ci=camera_index[i]; f,r,u=orientations[ci];N=220;fov=32 if s<100 else 20
        side_points=[np.asarray(b.get("side_points_ras_mm",[]),float).reshape(-1,3) for b in groups[i]]
        sheet=Image.new("RGB",(N*5,N+32),(15,23,42));dr=ImageDraw.Draw(sheet)
        # Orientation identical to the upstream camera frame; planes translated
        # around the geometric station without rotating the reference frame.
        best=None; support_planes=0; best_matches=[]; best_cross=0
        for k,delta in enumerate([-4,-2,0,2,4]):
            center=path[i]+f*delta
            v,m=plane(center,r,u,N,fov)
            gray=np.uint8(np.clip((v+1250)/1500,0,1)*255)
            rgb=np.repeat(gray[:,:,None],3,axis=2)
            boundary=m & ~ndi.binary_erosion(m)
            rgb[boundary]=[145,160,178]
            # Mark intersection of centreline with the plane only if it is close to plane and inside.
            local=np.arange(max(0,i-18),min(len(path),i+19))
            diff=(path[local]-center)@f
            cross=np.flatnonzero(diff[:-1]*diff[1:]<=0)
            cand=None
            if len(cross):
                n=cross[np.argmin(abs(local[cross]-i))];w=diff[n]/(diff[n]-diff[n+1]) if diff[n]!=diff[n+1] else 0
                cand=path[local[n]]*(1-w)+path[local[n+1]]*w
            if cand is not None:
                q=cand-center;px=int(round((q@r/fov+.5)*(N-1)));py=int(round((.5-q@u/fov)*(N-1)))
            else:px=py=-1
            ll,nn=ndi.label(m);counts=np.bincount(ll.ravel());counts[0]=0
            # Distinct projected lumen regions are not automatically anatomical branches.
            significant=[c for c in np.where(counts>=max(10,int(.6/(fov/(N-1))**2)))[0] if c>0]
            if 0<=px<N and 0<=py<N and ll[py,px]>0:
                candidate=int(ll[py,px])
                lm=ll==candidate;rgb[lm & ~ndi.binary_erosion(lm)]=[255,173,50]
                # Correlate separated contours with the corresponding off-path
                # graph component, not simply whichever unrelated lumen is nearest.
                supported=set(); matches=[]
                for points in side_points:
                    hits=set(); matches.append(hits)
                    if len(points)==0:continue
                    q=points-center
                    near=q[np.abs(q@f)<=max(1.3,float(max(spacing)))]
                    for v3 in near:
                        x=int(round((v3@r/fov+.5)*(N-1)))
                        y=int(round((.5-v3@u/fov)*(N-1)))
                        if 0<=x<N and 0<=y<N:
                            ident=int(ll[y,x])
                            if ident in significant and ident!=candidate:supported.add(ident);hits.add(ident)
                for ident in supported:
                    part=ll==ident;rgb[part & ~ndi.binary_erosion(part)]=[40,220,220]
                support_planes+=bool(supported)
                score=(bool(supported),len(supported),-abs(delta))
                if best is None or score>best[0]:
                    best=(score,ll.copy(),candidate,sorted(supported),delta,(px,py),significant,gray.copy())
                    best_matches=matches;best_cross=local[n]+w
            im=Image.fromarray(rgb);q=ImageDraw.Draw(im)
            if 0<=px<N and 0<=py<N:q.ellipse((px-4,py-4,px+4,py+4),outline="yellow",width=2)
            sheet.paste(im,(k*N,32));dr.text((k*N+6,7),f"{delta:+d} mm",fill="white")
        name=f"maps/union_{j:02d}.png";sheet.save(args.output/name)
        drawing=Image.new("RGB",(440,476),(15,23,42));dd=ImageDraw.Draw(drawing)
        # An actual contour diagram of the selected lumen sections, not idealized apertures.
        separated=False; offset=None
        if best is not None:
            _,ll,candidate,others,offset,(px,py),significant,gray=best
            jaw=np.zeros((N,N,3),np.uint8);jaw[:]=[15,23,42]
            palette=[(c,[145,160,178]) for c in significant if c!=candidate and c not in others]
            palette += [(c,[40,220,220]) for c in others]+[(candidate,[255,173,50])]
            for ident,color in palette:
                part=ll==ident
                jaw[part]=(np.array(color)*.26+np.array([15,23,42])*.74).astype(np.uint8)
                jaw[part & ~ndi.binary_erosion(part)]=color
            shape=Image.fromarray(jaw).resize((360,360),Image.Resampling.NEAREST)
            drawing.paste(shape,(40,56)); dd=ImageDraw.Draw(drawing)
            xx=40+(px+.5)*360/N;yy=56+(py+.5)*360/N
            dd.ellipse((xx-4,yy-4,xx+4,yy+4),outline="yellow",width=2)
            separated=bool(others)
            dd.text((12,452),f"Plano seleccionado: {offset:+d} mm | no validado",fill="white",font=font(12))
        else:
            dd.text((65,210),"Sin intersección comprobable",fill="white")
        dd.text((12,7),"Mapa geométrico — orientación virtual",fill="white",font=font(13))
        dd.ellipse((24,40,416,432),outline=(100,116,139),width=2)
        for label,xy in [("12",(212,23)),("3",(421,230)),("6",(216,437)),("9",(6,230))]:
            dd.text(xy,label,fill=(148,163,184),font=font(12))
        draw_name=f"maps/mapa_{j:02d}.png";drawing.save(args.output/draw_name)
        scheme_name=f"maps/esquema_{j:02d}.png";schematic(best,r,u,fov,j).save(args.output/scheme_name)
        ct_name=None
        if best is not None:
            ct_name=f"maps/tc_plano_{j:02d}.png"
            mark_ap(Image.fromarray(best[-1]),orientations[ci]).save(args.output/ct_name)
        hierarchy.append(hierarchy_evidence(best,groups[i],best_matches,best_cross))
        maps.append({"schematic":scheme_name,"selected_ct":ct_name,"key":f"station_{i}","mpr":anatomy_sheet(path[i],f"maps/estacion_{j:02d}_mpr.png",100),"name":f"Estación candidata {j}","src":name,"drawing":draw_name,"frame":inds.index(ci),"camera_mm":round(float(cum[ci]),1),"orientation":orientation_info(orientations[ci]),"mm":round(float(s),1),"separation":separated,"support_planes":support_planes,"offset":offset,"graph_components":len(groups[i])})
    # The station drawing is literally the drawing of its associated camera,
    # never an inset from the next station or a recentered oblique CT plane.
    for m in maps:
        fr=frames[m["frame"]]
        m.update(hierarchy=fr["live_guided"],hierarchy_plain=fr["live_map"],
                 hierarchy_regions=fr["live_info"]["regions"],nested_station=None)
    # Store all output as local-only HTML, frame links relative; no external services.
    data={"orientation_version":ORIENTATION_VERSION,"frames":frames,"maps":maps,"distance":round(float(report["centerline_end_to_target_mm"]),1),"length":round(float(cum[-1]),1),
          "path_ras":path.tolist(),"target_ras":target.tolist()}
    (args.output/"viewer_data.json").write_text(json.dumps(data),encoding="utf-8")
    viewer_html=HTML.replace("__DATA__",json.dumps(data,ensure_ascii=False))
    (args.output/"navegacion.html").write_text(viewer_html,encoding="utf-8")
    sections=[]; uncertain=[]; ordered=[]
    for j,m in enumerate(maps):
        notes=(f"Correspondencia geométrica con componente lateral en {m['support_planes']} de 5 planos. No demuestra bifurcación anatómica." if m["separation"] else "No se pudo correlacionar una luz lateral con el componente del grafo. No asumir bifurcación.")
        frame=frames[m["frame"]]
        ct_tag=f'<img src="{m["selected_ct"]}" alt="TC oblicua seleccionada">' if m["selected_ct"] else '<p>Sin plano seleccionable</p>'
        section=f'<section><h2>{html.escape(m["name"])} · {m["mm"]} mm</h2><p>Cámara virtual: {m["camera_mm"]} mm · plano: {m["offset"]} mm respecto a la estación</p><p>{html.escape(orientation_text(m["orientation"]))}</p><div class="triplet"><div><h3>TC seleccionada</h3>{ct_tag}</div><div><h3>Dibujo jerárquico</h3><img src="{m["hierarchy"]}" alt="Dibujo esquemático de regiones correlacionadas"></div><div><h3>Cámara virtual</h3><img src="{frame["guided"]}" alt="Vista virtual de referencia"></div></div><p>{notes}</p><details><summary>Ver esquemas anteriores y cinco cortes oblicuos</summary><img class="drawing" src="{m["schematic"]}" alt="Esquema suavizado"><img class="drawing" src="{m["drawing"]}" alt="Contornos geométricos"><img src="{m["src"]}" alt="Cinco cortes oblicuos"></details><p><a href="navegacion.html#station={j}">Ver estación en navegación virtual</a></p></section>'
        (sections if m["separation"] else uncertain).append(section)
        ordered.append(section)
    page="""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kurimoto Navigator — mapas</title><style>body{background:#0f172a;color:#e2e8f0;font:16px system-ui;margin:0}main{max-width:1160px;margin:auto;padding:24px}section{background:#1e293b;padding:18px;border-radius:10px;margin:18px 0;break-inside:avoid}h2{font-size:20px}h3{font-size:16px}.triplet{display:grid;grid-template-columns:1fr 1.2fr 1fr;gap:14px;align-items:start}.drawing{max-width:300px;display:block;margin:12px auto}.row{display:grid;grid-template-columns:minmax(160px,1fr) 2fr;gap:18px;align-items:center}img{width:100%;height:auto}.warn{border-left:4px solid #fbbf24;padding:12px;background:#292a25;color:#fde68a}a{color:#67e8f9}@media(max-width:700px){.row,.triplet{grid-template-columns:1fr}}@media print{body{background:white;color:black}section{background:white}}</style><main><h1>Secuencia de mapas tomográficos</h1><p class="warn">Investigación. Estaciones geométricas candidatas, no bifurcaciones anatómicas validadas. Ejes anatómicos proyectados, no reloj del broncoscopio. No usar como guía de biopsia.</p>"""
    page+=f'<p>{len(maps)} estaciones · eje {data["length"]} mm · separación distal hasta la diana {data["distance"]} mm.</p>'
    page+=f'<p>{len(sections)} estaciones con apoyo geométrico; {len(uncertain)} no concluyentes. Ninguna validada anatómicamente.</p>'
    page+='<h2>Estaciones en orden del eje</h2><p>E amarillo: región que contiene el extremo visible del eje candidato; blanco: otras regiones. Contornos geométricos proyectados, no orificios anatómicos validados. Los contornos internos pertenecen al mismo fotograma de la cámara virtual. Las otras regiones quedan en los mapas originales.</p>'+("".join(ordered) or "<p>Ninguna estación.</p>")
    page+='<p><a href="revision_anatomica.html">Abrir registro de revisión anatómica</a></p></main></html>' 
    (args.output/"mapas.html").write_text(page,encoding="utf-8")
    # Bind annotations to this exact analysis; a different case cannot import them.
    review_id=hashlib.sha256((ORIENTATION_VERSION+"|"+args.case.name+"|"+args.analysis.name+"|"+str(path.tolist())+"|"+str(target.tolist())).encode()).hexdigest()
    entries=[{"key":"inicio","name":"Inicio calculado (semilla proximal sin clasificar)","mpr":root_sheet,"frame":frames[0]["src"],"description":"Confirme la localización del inicio en la TC original. No se presupone que sea la carina. "+orientation_text(frames[0]["orientation"])}]
    for m in maps:
        entries.append({"key":m["key"],"name":m["name"],"mpr":m["mpr"],"frame":frames[m["frame"]]["guided"],"drawing":m["hierarchy"],"schematic":m["schematic"],"geometric":m["drawing"],"selected_ct":m["selected_ct"],"cuts":m["src"],"description":f"Estación {m['mm']} mm · cámara {m['camera_mm']} mm · apoyo geométrico {m['support_planes']}/5 planos; no equivale a identidad anatómica. {orientation_text(m['orientation'])}"})
    entries.append({"key":"extremo","name":"Extremo calculado","mpr":end_sheet,"frame":frames[-1]["src"],"description":"No se extiende el eje fuera de la segmentación."})
    entries.append({"key":"diana","name":"Diana seleccionada","mpr":target_sheet,"description":f"Separación espacial del extremo calculado: {data['distance']} mm; no demuestra continuidad."})
    review_data={"schema":"kurimoto-review-v1","review_id":review_id,"entries":entries}
    (args.output/"revision_anatomica.html").write_text(REVIEW_HTML.replace("__REVIEW_DATA__",json.dumps(review_data,ensure_ascii=False)),encoding="utf-8")
    print(f"Listo: {len(frames)} vistas, {len(maps)} estaciones candidatas y revisión anatómica",flush=True)

HTML=r"""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kurimoto Navigator | navegación virtual</title><style>
body{font:16px system-ui;background:#0f172a;color:#e5e7eb;margin:0}main{max-width:1200px;margin:auto;padding:24px}h1{font-size:28px;margin:0 0 12px}.warn{background:#292a25;border-left:4px solid #fbbf24;padding:12px;color:#fde68a}.grid{display:grid;grid-template-columns: minmax(280px,1fr) minmax(340px,1fr);gap:18px;margin-top:20px}.panel{background:#1e293b;padding:16px;border-radius:12px;min-width:0}h2{font-size:20px;margin:0 0 10px}img{display:block;max-width:100%;height:auto}[hidden]{display:none!important}#view,#liveMap{width:min(100%,440px);margin:auto;border-radius:10px;background:#101820;image-rendering:auto}#routeProgress{width:100%;max-width:440px;display:block;margin:8px auto;background:#101820;border-radius:8px}#guideStatus{font-size:14px;color:#a7f3c0}#guideCheck{accent-color:#49ff78}.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:14px}button,select{font:inherit;padding:10px 14px;border:1px solid #52637c;background:#26364d;color:white;border-radius:7px;cursor:pointer}input[type=range]{width:100%;accent-color:#f5b942}small,p{color:#cbd5e1}#map{margin:12px 0;width:100%}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:14px}.dot{display:inline-block;width:10px;height:10px;border-radius:99px;margin-right:5px}.status{font-size:15px;margin-top:12px}#station{width:100%}@media(max-width:800px){.grid{grid-template-columns:1fr}}
 #liveInfo{font-size:14px;min-height:2.7em} .stationTitle{font-size:18px;margin:20px 0 10px} </style><main><h1>Kurimoto Navigator — navegación virtual</h1><p style="margin:0 0 12px">Navegación endoluminal con fines académicos. No validado para uso clínico.<br>Desarrollado por Jaime Barreto, neumólogo intervencionista, Hospital Universitario de Santander.</p><div class="warn">Investigación. Superficie sintética de la luz segmentada, no broncoscopia real. El eje termina antes de la diana. Las estaciones son uniones geométricas, sin nombres anatómicos ni reloj endoscópico validado.</div><div class="grid"><section class="panel"><h2>Vista endoluminal virtual</h2><img id="view" alt="Vista sintética de la luz bronquial"><input id="slider" type="range" min="0" value="0"><div class="controls"><button id="prev">Anterior</button><button id="play">Reproducir</button><button id="next">Siguiente</button></div><p><label><input type="checkbox" id="guideCheck" checked> Mostrar línea verde y punta roja del eje candidato</label></p><p id="guideStatus"></p><p id="position"></p><p id="orientation"></p><h3 style="font-size:16px;margin:12px 0 4px">Progreso del eje · proyección coronal RAS</h3><canvas id="routeProgress" width="440" height="200" aria-label="Proyección del eje recorrido y de la diana"></canvas><small>Verde: recorrido · gris: eje restante · rojo: diana independiente. Esquema proyectado, no TC ni ruta clínica.</small><small>A/P: anterior/posterior proyectado desde la TC. Referencia virtual, no reloj del broncoscopio real.</small></section><section class="panel"><h2>Esquema de la vista actual</h2><img id="liveMap" alt="Esquema de luces visibles, orientado como la cámara"><p id="liveInfo" role="status"></p><small>E (amarillo): región que contiene la punta roja visible del eje candidato. Blanco: otras regiones. Mismos píxeles de la cámara, sin zoom independiente; contornos de profundidad anidados cuando hay evidencia. Sin escala anatómica ni validación de identidad bronquial.</small><h3 class="stationTitle">Mapas de estaciones candidatas</h3><select id="station"></select><div class="controls"><button id="prevStation">Estación anterior</button><button id="nextStation">Estación siguiente</button></div><label><input type="checkbox" id="pauseStations" checked> Pausar en estaciones con apoyo geométrico</label><p id="alignment"></p><label id="modeLabel">Tipo de mapa <select id="mapMode"><option value="hierarchy">Dibujo jerárquico</option><option value="schematic">Esquema suavizado 0.6.0</option><option value="drawing">Mapa geométrico original</option></select></label><div style="display:grid;grid-template-columns:1fr 1.25fr;gap:12px;align-items:start"><div id="ctBox"><small>TC del plano seleccionado</small><img id="selectedCT" alt="TC oblicua seleccionada"></div><img id="drawing" style="max-height:390px;margin:0 auto" alt="Esquema de luces de la estación"></div><img id="map" alt="Cinco cortes oblicuos de la unión candidata"><small>Colores de los cortes oblicuos y mapas previos:</small><div class="legend" aria-label="Leyenda de los cortes oblicuos"><span><i class="dot" style="background:#28dcdc"></i>Luz lateral con apoyo del grafo</span><span><i class="dot" style="background:#91a0b2"></i>Otra luz predicha</span><span><i class="dot" style="background:#ffad32"></i>Luz del eje candidato</span></div><p id="stationinfo" class="status"></p><small>Dibujo de la misma cámara de la estación; las divisiones internas proceden de ese fotograma. No representa carinas ni reloj real. Cada estación debe comprobarse en TC original.</small></section></div><p id="gap" class="warn"></p></main><script>
const data=__DATA__;const $=id=>document.getElementById(id);let i=0,timer=null,selected=-1;const slider=$('slider');slider.max=data.frames.length-1;
const station=$('station');let prompt=document.createElement('option');prompt.value="-1";prompt.textContent="Sin estación en esta vista";station.appendChild(prompt);
data.maps.forEach((m,j)=>{let o=document.createElement('option');o.value=j;o.textContent=m.name+' · '+m.mm+' mm'+(m.separation?' · apoyo geométrico':' · no concluyente');station.appendChild(o)});
function stop(){if(timer){clearInterval(timer);timer=null;}$('play').textContent='Reproducir';}
function showMap(j){
 selected=j;station.value=j;const m=data.maps[j];
 $('drawing').hidden=!m;$('map').hidden=!m;$('modeLabel').hidden=!m;$('ctBox').hidden=!m||!m.selected_ct;
 if(!m){$('alignment').textContent='Selecciona una estación para revisar sus imágenes correlacionadas.';$('stationinfo').textContent='';return;}
 $('map').src=m.src;$('drawing').src=$('mapMode').value==='hierarchy'&&!$('guideCheck').checked?m.hierarchy_plain:(m[$('mapMode').value]||m.hierarchy);if(m.selected_ct)$('selectedCT').src=m.selected_ct;else $('selectedCT').removeAttribute('src');
 $('alignment').textContent='Cámara: '+m.camera_mm+' mm · estación: '+m.mm+' mm · plano seleccionado: '+(m.offset===null?'sin intersección':m.offset+' mm respecto a la estación');
 $('stationinfo').textContent=m.separation?'Apoyo geométrico del componente lateral en '+m.support_planes+' de 5 planos. Requiere validación anatómica.':'Sin correlación geométrica suficiente de la luz lateral; no asumir bifurcación.';
}
$('mapMode').onchange=()=>showMap(selected);
function drawProgress(frame){
 const c=$('routeProgress'),ctx=c.getContext('2d'),w=c.width,h=c.height,p=data.path_ras,t=data.target_ras;
 // Coronal display: patient right on screen left, superior at top.
 const all=p.concat([t]),xs=all.map(q=>-q[0]),ys=all.map(q=>-q[2]);
 const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
 const scale=Math.min((w-48)/Math.max(1,maxX-minX),(h-40)/Math.max(1,maxY-minY));
 const xy=q=>[w/2+(-q[0]-(minX+maxX)/2)*scale,h/2+(-q[2]-(minY+maxY)/2)*scale];
 ctx.clearRect(0,0,w,h);
 function line(points,color,width){if(!points.length)return;ctx.beginPath();points.forEach((q,k)=>{const [x,y]=xy(q);if(k)ctx.lineTo(x,y);else ctx.moveTo(x,y)});ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin='round';ctx.lineCap='round';ctx.stroke()}
 function dot(q,color,r){const [x,y]=xy(q);ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill()}
 ctx.font='12px system-ui';ctx.fillStyle='#cbd5e1';ctx.fillText('R',8,h/2);ctx.fillText('L',w-15,h/2);ctx.fillText('S',w/2,13);ctx.fillText('I',w/2,h-5);
 line(p,'#64748b',2);line(p.slice(0,frame.point+1),'#49ff78',3);dot(p[frame.point],'#49ff78',4);dot(t,'#ff5555',4);
}
function showGuide(f){
 const enabled=$('guideCheck').checked;
 $('view').src=enabled&&f.guided?f.guided:f.src;
 $('liveMap').src=enabled&&f.live_guided?f.live_guided:f.live_map;
 $('guideStatus').textContent=!enabled?'Indicador endoluminal oculto.':i===data.frames.length-1?'Extremo del eje calculado. No se prolonga hasta la diana.':f.axis_visible?'Verde: indicación simplificada del eje candidato. Rojo: extremo visible, no diana. No validado.':'Sin tramo visible del eje en esta vista; no se dibuja detrás de la pared.';
}
$('guideCheck').onchange=()=>{showGuide(data.frames[i]);showMap(selected);};
function show(n,forced=-1){i=Math.max(0,Math.min(data.frames.length-1,n));slider.value=i;const f=data.frames[i];showGuide(f);drawProgress(f);
 const info=f.live_info;
 $('liveInfo').textContent='Vista '+(i+1)+' de '+data.frames.length+' · '+(info.regions?info.regions+' contorno(s) de profundidad visible.':'Sin contorno resoluble.')+(info.groups?' · '+info.groups+' agrupación(es) con subdivisiones persistentes.':'')+(info.candidate?' E corresponde a la punta roja visible.': ' E no identificable en esta vista; no se fuerza una asignación.');

 $('position').textContent='Vista '+(i+1)+' de '+data.frames.length+' · '+f.mm+' mm desde el inicio del eje.';
 const a=f.orientation.anterior_angle_deg;$('orientation').textContent=a===null?'Anterior casi axial: orientación transportada.':'Anterior proyectado: '+a.toFixed(1)+'° respecto a las 12 virtuales (0° = arriba).';
 let j=forced>=0&&data.maps[forced]?.frame===i?forced:data.maps.findIndex(m=>m.frame===i);
 showMap(j);if(i===data.frames.length-1)stop();
}
function jump(j){if(j>=0&&j<data.maps.length){stop();show(data.maps[j].frame,j);}}
function stepStation(direction){if(!data.maps.length)return;let j=selected>=0?selected+direction:(direction>0?data.maps.findIndex(m=>m.frame>=i):data.maps.findLastIndex(m=>m.frame<=i));if(j>=0&&j<data.maps.length)jump(j);}
$('prevStation').onclick=()=>stepStation(-1);$('nextStation').onclick=()=>stepStation(1);
$('prev').onclick=()=>{stop();show(i-1)};$('next').onclick=()=>{stop();show(i+1)};slider.oninput=()=>{stop();show(+slider.value)};
$('play').onclick=()=>{if(timer){stop();return;}if(i===data.frames.length-1)show(0);$('play').textContent='Pausar';timer=setInterval(()=>{show(i+1);if($('pauseStations').checked&&data.maps.some(m=>m.frame===i&&m.separation))stop()},240)};
station.onchange=()=>jump(+station.value);station.disabled=!data.maps.length;$('prevStation').disabled=$('nextStation').disabled=!data.maps.length;
function applyHash(){const r=/^#station=(\d+)$/.exec(location.hash);if(r&&+r[1]<data.maps.length)jump(+r[1]);}
window.addEventListener('hashchange',applyHash);show(0);applyHash();
$('gap').textContent='Fin del eje calculado: '+data.length+' mm. Separación tridimensional restante hasta la diana: '+data.distance+' mm. No se representa un conducto no demostrado.';
</script></html>"""
REVIEW_HTML=r"""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kurimoto Navigator — revisión anatómica</title>
<style>body{background:#0f172a;color:#e2e8f0;font:16px system-ui;margin:0}main{max-width:1100px;margin:auto;padding:24px}section{background:#1e293b;padding:18px;border-radius:10px;margin:18px 0}h1{font-size:28px}h2{font-size:20px}.warn{border-left:4px solid #fbbf24;padding:12px;background:#292a25;color:#fde68a}.row{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:14px 0}img{max-width:100%;height:auto;display:block;margin:auto}label{display:block;margin:12px 0 5px}button,select,input,textarea{box-sizing:border-box;background:#26364d;color:white;border:1px solid #728096;border-radius:6px;padding:10px;font:inherit}input,textarea,select{width:100%}button{cursor:pointer}textarea{min-height:70px}.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.toolbar select{flex:1;min-width:180px}a{color:#67e8f9}.note{color:#cbd5e1;font-size:14px}#file{display:none}@media(max-width:700px){.row{grid-template-columns:1fr}}</style>
<main><h1>Kurimoto Navigator — revisión anatómica</h1><p class="warn">Investigación. Anotaciones del revisor, no identificación automática ni validación clínica. Compruebe la continuidad en la TC original. No usar como guía de biopsia.</p>
<div class="toolbar"><button id="prev">Anterior</button><select id="station" aria-label="Estación"></select><button id="next">Siguiente</button></div>
<section><h2 id="title"></h2><p id="description"></p><img id="mpr" alt="Cortes axial, coronal y sagital centrados en el punto"><div id="pair" class="row"><img id="view" alt="Vista endoluminal"><img id="drawing" alt="Dibujo jerárquico"></div><img id="selectedCT" alt="TC del plano seleccionado" style="max-width:260px"><details id="rawDetails"><summary>Mapas anteriores</summary><img id="schematic" alt="Esquema suavizado" style="max-width:320px"><img id="geometric" alt="Contornos sin simplificar" style="max-width:320px"></details><img id="cuts" alt="Cinco cortes oblicuos">
<label for="decision">Resultado de la revisión</label><select id="decision"><option value="pending">Pendiente</option><option value="uncertain">No concluyente</option><option value="observed">Identidad propuesta por el revisor</option><option value="rejected">Estación rechazada</option></select>
<label for="name">Nombre anatómico propuesto (opcional)</label><input id="name" placeholder="Escribir después de revisar la TC" maxlength="160">
<label for="notes">Notas de revisión (opcional)</label><textarea id="notes" maxlength="2000" placeholder="Continuidad, variantes, dudas. Evite identificadores del paciente."></textarea></section>
<p id="progress"></p><div class="toolbar"><button id="export">Guardar anotaciones (JSON)</button><button id="import">Cargar anotaciones guardadas</button><input id="file" type="file" accept=".json,application/json"></div><p id="message" class="note">Las anotaciones quedan en memoria hasta que exporte el JSON. Guárdelo junto con este análisis.</p><p><a href="mapas.html">Volver a todos los mapas</a> · <a href="navegacion.html">Navegación virtual</a></p></main>
<script>
const data=__REVIEW_DATA__, $=id=>document.getElementById(id);
const allowed=new Set(['pending','uncertain','observed','rejected']);let index=0,dirty=false;
let records=Object.fromEntries(data.entries.map(e=>[e.key,{decision:'pending',name:'',notes:''}]));
const station=$('station');data.entries.forEach((e,i)=>{let o=document.createElement('option');o.value=i;o.textContent=e.name;station.appendChild(o)});
function summary(){$('progress').textContent=Object.values(records).filter(r=>r.decision!=='pending').length+' de '+data.entries.length+' puntos revisados por el usuario (no validación clínica)';}
function remember(){let e=data.entries[index];records[e.key]={decision:$('decision').value,name:$('name').value,notes:$('notes').value};dirty=true;summary();}
function show(i){index=Math.max(0,Math.min(data.entries.length-1,i));let e=data.entries[index], r=records[e.key];station.value=index;$('title').textContent=e.name;$('description').textContent=e.description;$('mpr').src=e.mpr;for(const [id,k] of [['view','frame'],['drawing','drawing'],['selectedCT','selected_ct'],['geometric','geometric'],['schematic','schematic'],['cuts','cuts']]){let el=$(id);el.style.display=e[k]?'block':'none';if(e[k])el.src=e[k];else el.removeAttribute('src');}$('rawDetails').style.display=e.geometric?'block':'none';$('pair').style.display=e.frame||e.drawing?'grid':'none';$('decision').value=r.decision;$('name').value=r.name;$('notes').value=r.notes;$('prev').disabled=index===0;$('next').disabled=index===data.entries.length-1;summary();}
station.onchange=()=>show(+station.value);$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);
for(const id of ['decision','name','notes']){$(id).oninput=remember;$(id).onchange=remember;}
$('export').onclick=()=>{const payload={schema:data.schema,review_id:data.review_id,records,exported_at:new Date().toISOString(),research_only:true,validated:false};let blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'});let url=URL.createObjectURL(blob);let a=document.createElement('a');a.href=url;a.download='revision_'+data.review_id.slice(0,12)+'.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);dirty=false;$('message').textContent='Descarga solicitada. Verifique que el JSON quede guardado en la carpeta de este análisis.';};
$('import').onclick=()=>{$('file').click();};$('file').onchange=async()=>{try{const f=$('file').files[0];if(!f)return;if(f.size>1000000)throw Error('Archivo demasiado grande');const v=JSON.parse(await f.text());if(v.schema!==data.schema||v.review_id!==data.review_id||!v.records)throw Error('El archivo pertenece a otro análisis o no es compatible');let temp={};for(const e of data.entries){let r=v.records[e.key];if(!r||!allowed.has(r.decision)||typeof r.name!=='string'||typeof r.notes!=='string'||r.name.length>160||r.notes.length>2000)throw Error('Anotaciones inválidas');temp[e.key]={decision:r.decision,name:r.name,notes:r.notes};}if(dirty&&!confirm('¿Reemplazar las anotaciones sin exportar?'))return;records=temp;dirty=false;show(index);$('message').textContent='Anotaciones del mismo análisis cargadas.';}catch(e){$('message').textContent='No se cargó el archivo: '+e.message;}finally{$('file').value='';}};
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});show(0);
</script></html>"""
if __name__=="__main__":main()
