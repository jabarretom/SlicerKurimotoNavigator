"""Research-only centreline from an existing predicted airway mask.
Requires PythonSlicer with numpy, scipy, scikit-image and networkx.
Does not name anatomical branches or connect to the target artificially.
"""
import argparse, itertools, json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path,help="Exported Kurimoto Navigator case directory")
    parser.add_argument("labels",type=Path,help="ROI labels NPZ from KurimotoAirwayAI")
    parser.add_argument("output",type=Path,help="New local output directory")
    parser.add_argument("--seed-kji",type=int,nargs=3,required=True,help="Reviewed proximal tracheal seed in original KJI index order")
    args=parser.parse_args()
    import numpy as np
    import networkx as nx
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    import vtk
    manifest=json.loads((args.case/"target.json").read_text(encoding="utf-8"))
    with np.load(args.case/"volume.npz",allow_pickle=False) as d:
        affine=d["ijk_to_ras"]
        ct=d["volume_kji"]
    sp=np.linalg.norm(affine[:3,:3],axis=0)[::-1]
    if not np.allclose(affine[:3,:3].T@affine[:3,:3],np.diag(sp[::-1]**2),atol=1e-5):
        raise ValueError("Nonorthogonal voxel geometry is not supported")
    with np.load(args.labels,allow_pickle=False) as d:
        bounds=d["bounds"]; lab=d["mask"]
    k0,k1,j0,j1,i0,i1=map(int,bounds)
    origin=np.array([k0,j0,i0]); ends=np.array([k1,j1,i1])
    if np.any(origin<0) or np.any(ends>ct.shape) or not np.array_equal(ends-origin,lab.shape):
        raise ValueError("Mask ROI geometry does not match CT")
    seed=np.array(args.seed_kji)-origin
    target=np.array(manifest["target_ijk"])[::-1]-origin
    if np.any(seed<0) or np.any(seed>=lab.shape) or np.any(target<0) or np.any(target>=lab.shape):
        raise ValueError("Seed or target outside the predicted ROI")
    components,_=ndi.label(lab==1,structure=ndi.generate_binary_structure(3,1))
    if components[tuple(seed)]==0:
        raise ValueError("Reviewed seed not in predicted lumen; stop")
    mask=components==components[tuple(seed)]
    skeleton=skeletonize(mask)
    pts=np.argwhere(skeleton); nodes=set(map(tuple,pts))
    if not len(nodes):raise ValueError("Empty skeleton")
    radius=ndi.distance_transform_edt(mask,sampling=sp)
    graph=nx.Graph();graph.add_nodes_from(sorted(nodes))
    offsets=[v for v in itertools.product([-1,0,1],repeat=3) if v>(0,0,0)]
    for u in sorted(nodes):
        for v in offsets:
            q=tuple(np.array(u)+v)
            if q not in nodes:continue
            # Check a face-connected passage inside the mask, not merely a corner contact.
            axes=[i for i,x in enumerate(v) if x]
            valid=False
            for order in itertools.permutations(axes):
                w=list(u);ok=True
                for axis in order:
                    w[axis]+=v[axis]
                    if not mask[tuple(w)]:ok=False;break
                if ok:valid=True;break
            if not valid:continue
            length=float(np.linalg.norm(np.array(v)*sp))
            graph.add_edge(u,q,length=length,cost=length/(0.25+min(radius[u],radius[q]))**.5)
    root=tuple(pts[np.argmin(np.linalg.norm((pts-seed)*sp,axis=1))])
    g=graph.subgraph(nx.node_connected_component(graph,root)).copy()
    q=np.array(sorted(g.nodes))
    end=tuple(q[np.argmin(np.linalg.norm((q-target)*sp,axis=1))])
    path=nx.shortest_path(g,root,end,weight="cost")
    if len(path)<2:raise ValueError("No nontrivial connected path")
    cumulative=np.r_[0,np.cumsum([g[u][v]["length"] for u,v in zip(path[:-1],path[1:])])]
    index={u:i for i,u in enumerate(path)}
    off=g.copy();off.remove_nodes_from(path)
    side=[]
    for component in nx.connected_components(off):
        contacts=sorted({index[v] for u in component for v in g[u] if v in index})
        if not contacts:continue
        # Reject tiny spurs; this is a geometric heuristic, not anatomical labeling.
        pc=np.array([path[i] for i in contacts]); p=np.array(sorted(component))
        extension=float(np.max(np.min(np.linalg.norm((p[:,None,:]-pc[None,:,:])*sp,axis=2),axis=1)))
        if extension>=5:
            i=contacts[len(contacts)//2]
            if i!=0 and i!=len(path)-1:
                # Retain component geometry so the map can distinguish the off-path
                # skeleton from unrelated nearby lumen contours.
                side_ras=(affine@np.c_[(p+origin)[:,::-1],np.ones(len(p))].T).T[:,:3]
                side.append({"path_index":i,"cumulative_mm":float(cumulative[i]),"extension_lower_bound_mm":extension,"contacts":contacts,"side_points_ras_mm":side_ras.tolist()})
    side.sort(key=lambda b:b["path_index"])
    pkji=np.array(path)+origin
    ras=(affine@np.c_[pkji[:,::-1],np.ones(len(pkji))].T).T[:,:3]
    hu=ct[tuple(pkji.T)]
    nearest=np.min(np.linalg.norm((np.argwhere(mask)-target)*sp,axis=1))
    summary={"research_only":True,"validated":False,"anatomical_labels":None,
      "skeleton_voxels":len(nodes),"root_connected_skeleton_voxels":len(g),
      "cycle_rank":g.number_of_edges()-g.number_of_nodes()+1,
      "path_voxels":len(path),"length_mm":float(cumulative[-1]),
      "closest_lumen_to_target_mm":float(nearest),"centerline_end_to_target_mm":float(np.linalg.norm((np.array(end)-target)*sp)),
      "end_is_graph_terminal":g.degree(end)==1,"path_hu_min":float(hu.min()),"path_hu_max":float(hu.max()),
      "geometric_side_components":side,"path_ras_mm":ras.tolist(),
      "limitations":"Nearest skeleton endpoint is only a candidate. No anatomical branch labels, no extension to target, no clinical navigation validation."}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"centerline.json").write_text(json.dumps(summary,indent=2))
    # Model exported in LPS (Slicer's usual file coordinate convention), with explicit SPACE metadata.
    lps=ras*np.array([-1,-1,1]);points=vtk.vtkPoints()
    for xyz in lps:points.InsertNextPoint(*xyz)
    line=vtk.vtkPolyLine();line.GetPointIds().SetNumberOfIds(len(lps))
    for i in range(len(lps)):line.GetPointIds().SetId(i,i)
    cells=vtk.vtkCellArray();cells.InsertNextCell(line)
    poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetLines(cells)
    space=vtk.vtkStringArray();space.SetName("SPACE");space.InsertNextValue("LPS");poly.GetFieldData().AddArray(space)
    writer=vtk.vtkXMLPolyDataWriter();writer.SetFileName(str(args.output/"candidate_centerline.vtp"));writer.SetInputData(poly)
    if not writer.Write():raise IOError("Unable to save centreline")
    reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(args.output/"candidate_centerline.vtp"));reader.Update()
    assert reader.GetOutput().GetNumberOfPoints()==len(lps)
    print({k:v for k,v in summary.items() if k not in ("path_ras_mm","geometric_side_components")})
if __name__=="__main__":
    main()
