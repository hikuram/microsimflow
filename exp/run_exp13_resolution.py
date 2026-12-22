"""Exp13: revoxelize a single sphere geometry at fixed physical dimensions."""
import argparse
import json
import subprocess
import time
import traceback
import numpy as np
from verification_utils import (new_result_dir,save_config,append_csv,metric_row,
    sphere_at,local_offsets,paste_stamp,phase_plot,phase_legend)


def puma_solve(grid,h,properties,method,tol,maxiter):
    import pumapy as puma
    ws=puma.Workspace.from_array(np.ascontiguousarray(grid.transpose(2,1,0)))
    ws.voxel_length=h
    mapping=puma.IsotropicConductivityMap()
    for k in np.unique(grid):
        mapping.add_material((int(k),int(k)),float(properties[int(k)]))
    tensor,_,_=puma.compute_thermal_conductivity(ws,mapping,direction='all',side_bc='p',
        solver_type='cg',tolerance=tol,maxiter=maxiter,method=method,matrix_free=True,output_fields=False)
    return np.asarray(tensor).diagonal()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes',nargs='+',type=int,default=[64,128,256])
    parser.add_argument('--reference-size',type=int,default=128)
    parser.add_argument('--reference-voxel-size',type=float,default=1e-8)
    parser.add_argument('--reference-radius',type=int,default=8)
    parser.add_argument('--reference-thin',type=int,default=2)
    parser.add_argument('--reference-thick',type=int,default=4)
    parser.add_argument('--reference-contact',type=int,default=2)
    parser.add_argument('--vf',type=float,default=.25)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--profiles',nargs='+',choices=['all_filler','primary_filler_secondary_bg','all_bg'],
                        default=['all_filler','all_bg'])
    parser.add_argument('--solvers',nargs='+',choices=['chfem','puma-fv','puma-fe','skip'],default=['chfem','puma-fv','puma-fe'])
    parser.add_argument('--puma-tolerance',type=float,default=1e-5)
    parser.add_argument('--puma-maxiter',type=int,default=20000)
    parser.add_argument('--background-property',type=float,default=1e-4)
    parser.add_argument('--filler-property',type=float,default=1e4)
    parser.add_argument('--output-dir')
    args=parser.parse_args()
    if 'skip' in args.solvers and len(args.solvers)!=1: parser.error('Use skip alone')
    # Discrete radii must represent the same physical distance at each resolution.
    for n in args.sizes:
        for r in [args.reference_thin,args.reference_thick,args.reference_contact]:
            value=r*n/args.reference_size
            if value<1 or not np.isclose(value,round(value)):
                parser.error('Choose sizes giving positive integer scaled shell/contact radii')
    from micro_builder import (set_random_seed,place_fillers_hybrid,get_sphere_mask,
        finalize_microstructure,export_chfem_inputs,export_visualization_vti)
    from pipeline.io_csv import parse_chfem_log
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=new_result_dir(13,args.output_dir)
    save_config(out,args,geometry='Same sphere centers and continuous physical radius at every size',
        shell_rule='Explicit physical radii (not production thin=thick-1)',
        coordinate_order='ZYX',puma='v3.3 API; both methods explicitly selected; periodic; CG')
    nref=args.reference_size
    set_random_seed(args.seed)
    comp=np.zeros((nref,)*3,dtype=np.uint8); bg=np.zeros_like(comp); shell=np.zeros_like(comp)
    registry=[]
    place_fillers_hybrid(comp,bg,get_sphere_mask,dict(radius=args.reference_radius),args.vf,
        physics_mode='electrical',shell_count_grid=shell,filler_id=4,
        tunnel_radius=args.reference_thick,placement_registry=registry,
        log_file=str(out/'reference_build.log'),desc='Reference sphere placement')
    centers=np.array([p['center'] for p in registry],dtype=float)
    # Use voxel-center convention: physical location = (index + 0.5)*h.
    center_frac=(centers+.5)/nref
    np.save(out/'reference_centers_fractional_zyx.npy',center_frac)
    for i,c in enumerate(center_frac):
        append_csv(out/'reference_centers.csv',dict(Particle=i,Z_m=c[0]*nref*args.reference_voxel_size,
            Y_m=c[1]*nref*args.reference_voxel_size,X_m=c[2]*nref*args.reference_voxel_size))
    ref_overlap=int(np.count_nonzero(shell&128)); ref_actual=float(np.mean(comp>=4))
    del comp,bg,shell,registry
    plots=[]; results=[]; structs=[]
    for n in args.sizes:
        scale=n/nref; h=args.reference_voxel_size/scale; radius=args.reference_radius*scale
        thin,thick,contact=[int(round(r*scale)) for r in (args.reference_thin,args.reference_thick,args.reference_contact)]
        print(f'Rendering {n}^3, voxel={h:g}, r={radius:g}',flush=True)
        t=time.perf_counter()
        comp=np.zeros((n,)*3,dtype=np.uint8); shell=np.zeros_like(comp); bg=np.zeros_like(comp)
        # Reuse identical local masks for equal fractional centers (common at integer scales).
        cache={}
        for c in center_frac*n-.5:
            anchor=np.floor(c).astype(int)
            key=tuple(np.round(c-anchor,12))
            if key not in cache:
                _,mask=sphere_at(np.asarray(key),radius)
                cache[key]=local_offsets(mask,thin,thick)
            paste_stamp(comp,shell,anchor,cache[key])
        grid=finalize_microstructure(comp,bg,shell,physics_mode='electrical',contact_radius=contact)
        struct={'Size':n,'Voxel_Size_m':h,'Domain_Length_m':n*h,'Sphere_Radius_m':radius*h,
                'Radius_vox':radius,'Thin_vox':thin,'Thick_vox':thick,'Contact_vox':contact,
                'N_spheres':len(centers),'Reference_actual_Vf':ref_actual,
                'Reference_overlap_voxels':ref_overlap,'Overlap_voxels':int(np.count_nonzero(shell&128)),
                'Render_wall_s':time.perf_counter()-t,**metric_row(grid)}
        append_csv(out/'exp13_resolution_structure.csv',struct); structs.append(struct)
        del comp,shell,bg,cache
        export_visualization_vti(grid,str(out/f'N{n}.vti'),voxel_size=h)
        plots.append((n,grid[n//2].copy()))
        for profile in args.profiles:
            a,b=args.background_property,args.filler_property
            props={0:a,1:a,2:b if profile=='all_filler' else a,
                   3:a if profile=='all_bg' else b,4:b}
            base=str(out/f'N{n}_{profile}')
            export_chfem_inputs(grid,base,voxel_size=h,physics_mode='electrical',prop_map=props)
            for solver in args.solvers:
                if solver=='skip': continue
                tag=f'N{n}_{profile}_{solver}'
                print(tag,flush=True)
                t=time.perf_counter(); diag=['','','']; status='OK'; reported_time=''; err=''
                try:
                    if solver=='chfem':
                        log=base+'_metrics.txt'
                        with open(base+'_stdout.log','w') as f:
                            subprocess.run(['chfem_exec',base+'.nf',base+'.raw','-m',log],
                                stdout=f,stderr=subprocess.STDOUT,check=True)
                        values,reported_time=parse_chfem_log(log)
                        diag=[float(x) for x in values[:3]]
                    else:
                        # Keep PuMA logs and errors per case; solver settings are explicit.
                        from contextlib import redirect_stdout,redirect_stderr
                        with open(out/f'{tag}.log','w') as f,redirect_stdout(f),redirect_stderr(f):
                            diag=puma_solve(grid,h,props,solver.split('-')[1],args.puma_tolerance,args.puma_maxiter)
                    if not np.all(np.isfinite(diag)) or np.any(np.asarray(diag)<=0): status='CHECK_NONPOSITIVE_OR_NONFINITE'
                except Exception as e:
                    status='ERROR'; err=str(e); diag=['','','']
                    (out/f'{tag}_error.log').write_text(traceback.format_exc(),encoding='utf-8')
                row={'Size':n,'Voxel_Size_m':h,'Profile':profile,'Solver':solver,
                    'Txx':diag[0],'Tyy':diag[1],'Tzz':diag[2],
                    'Mean_T':float(np.mean(diag)) if status=='OK' else '',
                    'Wall_s':time.perf_counter()-t,'Solver_reported_s':reported_time,'Status':status,'Error':err}
                append_csv(out/'exp13_resolution_conductivity.csv',row); results.append(row)
        del grid
    fig,axs=plt.subplots(1,len(plots),figsize=(3.2*len(plots),3.7),squeeze=False)
    for ax,(n,slice2d) in zip(axs[0],plots):
        phase_plot(ax,slice2d[None,:,:],axis=0,index=0); ax.set_title(f'{n} cubed')
    phase_legend(fig); fig.tight_layout(rect=(0,.08,1,1)); fig.savefig(out/'exp13_resolution_montage.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    ns=[r['Size'] for r in structs]
    for key in ['Filler_Frac','Primary_Inter_Frac','Secondary_Inter_Frac']:
        axs[0].plot(ns,[r[key] for r in structs],marker='o',label=key)
    for key in ['contact_ratio','tunneling_ratio','connectivity_ratio']:
        axs[1].plot(ns,[r[key] for r in structs],marker='o',label=key)
    for ax in axs: ax.set_xlabel('Grid size per axis'); ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/'exp13_structure_plot.png',dpi=180); plt.close(fig)
    if results:
        fig,ax=plt.subplots(figsize=(7,5))
        for profile in args.profiles:
            for solver in args.solvers:
                rr=sorted([r for r in results if r['Profile']==profile and r['Solver']==solver and r['Status']=='OK'],key=lambda r:r['Size'])
                if rr: ax.semilogy([r['Size'] for r in rr],[r['Mean_T'] for r in rr],marker='o',label=f'{profile}: {solver}')
        ax.set(xlabel='Grid size per axis',ylabel='Mean conductivity (S/m)'); ax.grid(alpha=.25); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out/'exp13_conductivity_plot.png',dpi=180); plt.close(fig)
    print(f'Exp13 finished: {out}')

if __name__=='__main__':
    main()
