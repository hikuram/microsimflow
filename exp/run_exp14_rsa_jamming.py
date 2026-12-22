"""Exp14: characterize the Hard-Core to Soft-Core fallback at high loading."""
import argparse
import re
import time
import numpy as np
from verification_utils import new_result_dir, save_config, append_csv, phase_plot


def place(size,radius,vf,seed,tunnel_radius,max_attempts,log=None,count_soft=True):
    from micro_builder import set_random_seed,get_sphere_mask,place_fillers_hybrid
    import micro_builder.fill_deform as fd
    set_random_seed(seed)
    comp=np.zeros((size,)*3,dtype=np.uint8)
    bg=np.zeros_like(comp); shell=np.zeros_like(comp)
    registry=[]; soft_accepted=0
    original=fd._write_candidate_fast
    def counted_write(*args,**kwargs):
        nonlocal soft_accepted
        result=original(*args,**kwargs)
        soft_accepted+=1
        return result
    # In place_fillers_hybrid, _write_candidate_fast is called for Soft-Core
    # placements or attraction-biased Hard-Core placements. Set attraction=0
    # so the wrapper counts Soft-Core accepted calls only. No RNG is consumed.
    t=time.perf_counter()
    if count_soft: fd._write_candidate_fast=counted_write
    try:
        place_fillers_hybrid(comp,bg,get_sphere_mask,dict(radius=radius),vf,
            max_attempts=max_attempts,attraction_retries=0,physics_mode='electrical',
            shell_count_grid=shell,filler_id=4,tunnel_radius=tunnel_radius,
            placement_registry=registry,log_file=str(log) if log is not None else None,
            desc=f'Vf={vf:g}, seed={seed}')
    finally:
        fd._write_candidate_fast=original
    return comp,shell,registry,soft_accepted,time.perf_counter()-t


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',type=int,default=64)
    parser.add_argument('--radius',type=int,default=4)
    parser.add_argument('--vfs',nargs='+',type=float,default=[.10,.20,.25,.30,.35,.40,.45,.50,.55,.60])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--tunnel-radius',type=int,default=3)
    parser.add_argument('--max-attempts',type=int,default=1000000)
    parser.add_argument('--no-warmup',action='store_true')
    parser.add_argument('--output-dir')
    args=parser.parse_args()
    if args.size<=2*(args.radius+args.tunnel_radius)+1: parser.error('Stamp and shells must fit in the periodic cell')
    if any(not 0<vf<1 for vf in args.vfs): parser.error('Vf must be between 0 and 1')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=new_result_dir(14,args.output_dir)
    save_config(out,args,physics_mode='electrical',attraction_retries=0,
        soft_count='Accepted calls to the production soft-core writer, including zero-added placements',
        timing='Wall time of placement (includes logging and instrumentation; warmup excluded)')
    if not args.no_warmup:
        print('Warming up RSA kernels (not included in results)',flush=True)
        place(24,3,.55,1729,3,min(100000,args.max_attempts),count_soft=False)
    rows=[]
    fig,axs=plt.subplots(1,len(args.vfs),figsize=(max(6,len(args.vfs)*1.6),2.8),squeeze=False)
    for col,vf in enumerate(args.vfs):
        for seed in args.seeds:
            tag=f'vf{vf:g}_seed{seed}'
            log=out/f'{tag}_build.log'
            comp,shell,registry,nsoft,elapsed=place(args.size,args.radius,vf,seed,args.tunnel_radius,
                args.max_attempts,log=log)
            text=log.read_text(encoding='utf-8')
            attempts=int(re.search(r'^\s*attempts:\s*(\d+)',text,re.M).group(1))
            switched=int(re.search(r'^\s*overlap_mode_switches:\s*(\d+)',text,re.M).group(1))
            raw=sum(p['raw_voxel_count'] for p in registry)
            added=sum(p['added_voxel_count'] for p in registry)
            # Sum counts multiplicity across placements; overlap flags count unique sites.
            overlap_events=raw-added
            unique_overlap=int(np.count_nonzero(shell&128))
            n=len(registry); actual=int(np.count_nonzero(comp>=4)); target=int(comp.size*vf)
            nonzero=sum(p['added_voxel_count']>0 for p in registry)
            n_overlap=sum(p['added_voxel_count']<p['raw_voxel_count'] for p in registry)
            row={'Target_Vf':vf,'Actual_Vf':actual/comp.size,'Vf_error':actual/comp.size-vf,
                'Seed':seed,'Size':args.size,'Radius_vox':args.radius,'Target_voxels':target,
                'Actual_voxels':actual,'Target_reached':actual>=target,'Attempts':attempts,
                'Accepted_placements':n,'Nonzero_added_placements':nonzero,
                'Zero_added_placements':n-nonzero,'Acceptance_ratio':n/attempts if attempts else 0,
                'Soft_core_switched':switched,'Soft_core_placements':nsoft,
                'Soft_core_ratio':nsoft/n if n else 0,'Placements_with_overlap':n_overlap,
                'Placement_overlap_ratio':n_overlap/n if n else 0,
                'Raw_voxel_sum':raw,'Added_voxel_sum':added,'Overlap_voxel_events':overlap_events,
                'Overlap_event_ratio':overlap_events/raw if raw else 0,
                'Unique_overlap_voxels':unique_overlap,'Unique_overlap_fraction_of_filler':unique_overlap/actual if actual else 0,
                'Placement_wall_s':elapsed}
            append_csv(out/'exp14_rsa_jamming_results.csv',row); rows.append(row)
            if seed==args.seeds[0]:
                # Mark overlap sites as primary ID purely for visual diagnostics;
                # this is not a finalized interface model.
                view=comp.copy(); view[(shell&128)>0]=3
                phase_plot(axs[0,col],view); axs[0,col].set_title(f'Vf={vf:g}',fontsize=9)
    fig.suptitle('Core voxels (blue); overlap flags (orange), first seed')
    fig.tight_layout(); fig.savefig(out/'exp14_overlap_montage.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(9,7))
    keys=[('Attempts','Placement attempts'),('Placement_wall_s','Placement wall time (s)'),
          ('Soft_core_ratio','Soft-Core placement fraction'),('Overlap_event_ratio','Overlap voxel event fraction')]
    vfs=sorted(set(args.vfs))
    for ax,(key,label) in zip(axs.ravel(),keys):
        for seed in args.seeds:
            rr=sorted([r for r in rows if r['Seed']==seed],key=lambda r:r['Target_Vf'])
            ax.plot([r['Target_Vf'] for r in rr],[r[key] for r in rr],marker='.',alpha=.45,label=f'Seed {seed}')
        ax.plot(vfs,[np.mean([r[key] for r in rows if r['Target_Vf']==vf]) for vf in vfs],
                marker='o',color='black',linewidth=1.8,label='Mean')
        ax.set(xlabel='Target filler volume fraction',ylabel=label); ax.grid(alpha=.25)
        if key in ('Attempts','Placement_wall_s'): ax.set_yscale('log')
    axs[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'exp14_jamming_plot.png',dpi=180); plt.close(fig)
    print(f'Exp14 finished: {out}')

if __name__=='__main__':
    main()
