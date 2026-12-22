"""Exp12: quantify sampled and accepted fiber orientation tensors."""
import argparse
import time
import numpy as np
from scipy.integrate import quad
from verification_utils import new_result_dir, save_config, append_csv, phase_plot


def tensor_fields(prefix, vectors_xyz, axis):
    u = np.asarray(vectors_xyz, dtype=float)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    a = u.T @ u / len(u)
    ev = np.linalg.eigvalsh(a)[::-1]
    p = a[axis,axis]
    return {**{f"{prefix}_{key}":float(a[i,j]) for key,i,j in
        [('Axx',0,0),('Ayy',1,1),('Azz',2,2),('Axy',0,1),('Axz',0,2),('Ayz',1,2)]},
        **{f"{prefix}_eig{i+1}":float(v) for i,v in enumerate(ev)},
        f"{prefix}_Aparallel":float(p), f"{prefix}_P2":float((3*p-1)/2)}


def expected_moment(kappa):
    # The actual sampler uses vMF for positive and a truncated normal for negative kappa.
    def density(w):
        return np.exp(kappa*(w-1)) if kappa > 0 else np.exp(kappa*w*w)
    return quad(lambda w: w*w*density(w), -1, 1)[0]/quad(density,-1,1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',type=int,default=160)
    parser.add_argument('--vfs',nargs='+',type=float,default=[.09,.12])
    parser.add_argument('--kappas',nargs='+',type=float,default=[-200,-80,-40,0,40,80,200])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--fiber-length',type=int,default=32)
    parser.add_argument('--fiber-radius',type=int,default=2)
    parser.add_argument('--tunnel-radius',type=int,default=3)
    parser.add_argument('--sample-count',type=int,default=4096)
    parser.add_argument('--no-axis-check',action='store_true')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    from micro_builder import (set_random_seed, place_fillers_hybrid, get_rigid_cylinder_mask,
                               finalize_microstructure)
    from micro_builder.fill_deform import get_oriented_rotation_matrix
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = new_result_dir(12,args.output_dir)
    save_config(out,args, mean_dir_order='ZYX', tensor_order='XYZ',
                note='X sweep reproduces Exp10 mean_dir=0,0,1; Y/Z checks at maximum Vf and extreme kappa.')
    cases = [(0,k,vf) for vf in args.vfs for k in args.kappas]
    if not args.no_axis_check:
        cases += [(ax,k,max(args.vfs)) for ax in (1,2) for k in sorted(set([min(args.kappas),max(args.kappas)]))]
    samples = {}
    rows = []
    for axis,k,vf in cases:
        axis_name = 'XYZ'[axis]
        xyz = np.eye(3)[axis]
        native = tuple(xyz[::-1])
        if (axis,k) not in samples:
            set_random_seed(1729)
            sample = np.array([get_oriented_rotation_matrix(mean_dir=native,kappa=k)[:,2][::-1]
                               for _ in range(args.sample_count)])
            samples[axis,k] = tensor_fields('sample',sample,axis)
        target = expected_moment(k)
        for seed in args.seeds:
            tag = f'{axis_name}_K{k:g}_vf{vf:g}_seed{seed}'
            print(tag, flush=True)
            set_random_seed(seed)
            comp = np.zeros((args.size,)*3,dtype=np.uint8)
            shell = np.zeros_like(comp)
            bg = np.zeros_like(comp)
            registry = []
            t = time.perf_counter()
            place_fillers_hybrid(comp,bg,get_rigid_cylinder_mask,
                dict(length=args.fiber_length,radius=args.fiber_radius,mean_dir=native,kappa=k),vf,
                physics_mode='electrical',shell_count_grid=shell,filler_id=4,
                tunnel_radius=args.tunnel_radius,placement_registry=registry,
                log_file=str(out/f'{tag}_build.log'),desc=tag)
            elapsed = time.perf_counter()-t
            # The registry is recorded only for accepted placements. Extract exact
            # centerline direction and independent raster principal axis (signless).
            directions, raster_dirs = [], []
            for i,p in enumerate(registry):
                bb = np.asarray(p['geom']['local_kinematics'],dtype=float)
                u = (bb[-1]-bb[0])[::-1]
                u /= np.linalg.norm(u)
                pts = np.asarray(p['raw_offsets'],dtype=float)[:,::-1]
                pts -= pts.mean(axis=0)
                _, eigenvectors = np.linalg.eigh(pts.T@pts)
                v = eigenvectors[:,-1]
                if v@u < 0: v = -v
                directions.append(u); raster_dirs.append(v)
                append_csv(out/'exp12_accepted_fibers.csv',{'Case':tag,'Particle':i,'ux':u[0],'uy':u[1],'uz':u[2],
                    'raster_ux':v[0],'raster_uy':v[1],'raster_uz':v[2],
                    'Raw_voxels':p['raw_voxel_count'],'Added_voxels':p['added_voxel_count']})
            if not directions:
                raise RuntimeError(f'No accepted fibers: {tag}')
            row = {'Case':tag,'Physical_axis':axis_name,'mean_dir_ZYX':','.join(map(str,map(int,native))),
                'Kappa':k,'Target_Vf':vf,'Seed':seed,'N_accepted':len(registry),
                'Actual_Vf':float(np.mean(comp>=4)), 'Placement_wall_s':elapsed,
                'theory_Aparallel':target,'theory_Atransverse':(1-target)/2,
                'theory_P2':(3*target-1)/2,**samples[axis,k],
                **tensor_fields('accepted',directions,axis),**tensor_fields('raster',raster_dirs,axis)}
            append_csv(out/'exp12_orientation_tensor_results.csv',row)
            rows.append(row)
            # Save structure slices for first seed (no solver, no large field output).
            if seed == args.seeds[0]:
                grid = finalize_microstructure(comp,bg,shell,physics_mode='electrical')
                fig,axs = plt.subplots(1,3,figsize=(8,3))
                for ax,arr_axis,name in zip(axs,[2,1,0],'XYZ'):
                    phase_plot(ax,grid,axis=arr_axis); ax.set_title(f'Normal {name}')
                fig.suptitle(tag); fig.tight_layout(); fig.savefig(out/f'{tag}_slices.png',dpi=140); plt.close(fig)
    fig,ax = plt.subplots(figsize=(7.5,4.8))
    for vf in args.vfs:
        series = [r for r in rows if r['Physical_axis']=='X' and r['Target_Vf']==vf]
        ks = sorted(set(r['Kappa'] for r in series))
        means = [np.mean([r['accepted_Aparallel'] for r in series if r['Kappa']==k]) for k in ks]
        stds = [np.std([r['accepted_Aparallel'] for r in series if r['Kappa']==k]) for k in ks]
        ax.errorbar(ks,means,yerr=stds,marker='o',label=f'Accepted, Vf={vf:g}')
    ks = sorted(set(args.kappas))
    ax.plot(ks,[expected_moment(k) for k in ks],'k--',label='Sampler expectation')
    ax.plot(ks,[samples[0,k]['sample_Aparallel'] for k in ks],'kx',label='Sampler draws')
    ax.set(xlabel='Kappa',ylabel='A_parallel',ylim=(-.03,1.03)); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out/'exp12_orientation_tensor_plot.png',dpi=180); plt.close(fig)
    print(f'Exp12 finished: {out}')

if __name__=='__main__':
    main()
