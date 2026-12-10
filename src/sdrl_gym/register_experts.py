"""Bind completed shared-reward experts and normalizers by their actual SHA256."""
from pathlib import Path
import argparse,hashlib,json,os

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain',choices=['3d','aero'],required=True)
    parser.add_argument('--pure-run',type=Path,required=True)
    parser.add_argument('--residual-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('assets/experts.json'))
    parser.add_argument('--allow-smoke',action='store_true',help='Register integration-only models for SDRL --preflight')
    args=parser.parse_args();output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a new manifest path; frozen inputs must not be overwritten')
    roles={};smoke=False
    for role,path in [('pure',args.pure_run),('pn_residual',args.residual_run)]:
        path=path.resolve();state=json.loads((path/'state.json').read_text(encoding='utf-8'))
        cfg=state['config']
        if state['status']!='training_complete':raise ValueError('Expert run is not complete: '+str(path))
        if (cfg['domain'],cfg['variant'],cfg['reward_variant'])!=(args.domain,role,'pure'):
            raise ValueError('Expert domain, role, or training reward does not match')
        if not state.get('save_load_verified') or not state.get('counters_verified'):
            raise ValueError('Expert save/load and physical-step accounting must have passed')
        if cfg.get('smoke_only',False):
            if not args.allow_smoke:raise ValueError('Smoke models require --allow-smoke')
            smoke=True
        spec={'training_reward':'pure','training_support':cfg['train_band'],'physical_steps':state['physical_steps'],
              'training_state':os.path.relpath(path/'state.json',output.parent).replace('\\','/'),
              'training_state_sha256':sha(path/'state.json'),'integration_smoke_only':cfg.get('smoke_only',False)}
        for kind,filename in [('model','final.zip'),('normalizer','final_vecnorm.pkl')]:
            p=path/filename;actual=sha(p)
            if actual!=state[kind+'_sha256']:raise ValueError('Expert output hash differs from completed state')
            spec[kind]=os.path.relpath(p,output.parent).replace('\\','/')
            spec[kind+'_sha256']=actual
        spec['action_contract']='full_normalized_action' if role=='pure' else 'external_pn_plus_residual_complete_action'
        roles[role]=spec
    manifest={'schema':1,'training_reward':'pure','integration_smoke_only':smoke,'domains':{args.domain:roles},
              'selection':'User-specified completed fixed-final runs; no test-set selection.'}
    output.parent.mkdir(exist_ok=True,parents=True);output.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS_EXPERT_PAIR_REGISTERED','manifest':str(output),'domain':args.domain,'integration_smoke_only':smoke}))

if __name__=='__main__':main()
