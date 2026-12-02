"""Run genuine short PPO updates for both expert roles and their frozen SDRL gate."""
from pathlib import Path
import argparse,json,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]

def run(args,log):
    with log.open('wb') as stream:
        p=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError('Integration command failed: '+str(log)+'\n'+log.read_text(errors='replace')[-5000:])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gate-workers',type=int,choices=[1,4],default=1)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(exist_ok=False,parents=True)
    results=[]
    for domain in ['3d','aero']:
        for role in ['pure','pn_residual']:
            run(['-m','sdrl_gym.train_lowlevel','--config',str(ROOT/f'configs/lowlevel/{domain}_{role}_s0.json'),
                 '--smoke','--output',str(output/f'{domain}_{role}')],output/f'{domain}_{role}.log')
            state=json.loads((output/f'{domain}_{role}/state.json').read_text(encoding='utf-8'))
            assert state['status']=='training_complete' and state['save_load_verified'] and state['counters_verified']
            assert state['config']['reward_variant']=='pure' and state['physical_steps']==256
        manifest=output/f'{domain}_experts.json'
        run(['-m','sdrl_gym.register_experts','--domain',domain,'--pure-run',str(output/f'{domain}_pure'),
             '--residual-run',str(output/f'{domain}_pn_residual'),'--output',str(manifest),'--allow-smoke'],output/f'{domain}_registration.log')
        cfg=json.loads((ROOT/f'configs/sdrl/{domain}_s0.json').read_text(encoding='utf-8'))
        cfg['experts_manifest']=str(manifest)
        config_path=output/f'{domain}_gate_config.json';config_path.write_text(json.dumps(cfg),encoding='utf-8')
        run(['-m','sdrl_gym.train_sdrl','--config',str(config_path),'--preflight','--preflight-n-envs',str(args.gate_workers),
             '--output',str(output/f'{domain}_sdrl')],output/f'{domain}_sdrl.log')
        state=json.loads((output/f'{domain}_sdrl/state.json').read_text(encoding='utf-8'))
        assert state['status']=='complete' and state['episode_accounting']=='PASS'
        assert state['frozen_experts_and_rms']=='PASS'
        assert state['physical_steps']>=512 and state['optimizer_steps']>0
        results.append({'domain':domain,'lowlevel_runs':2,'lowlevel_steps_each':256,'lowlevel_reward':'pure',
            'sdrl_physical_steps':state['physical_steps'],'sdrl_controller_decisions':state['controller_decisions'],
            'sdrl_input_dimensions':34 if domain=='3d' else 44,'gate_workers':args.gate_workers,
            'sdrl_optimizer_steps':state['optimizer_steps'],'frozen_experts_and_normalizers':'PASS',
            'physical_step_accounting':'PASS','save_load_verification':'PASS'})
    result={'status':'PASS_TWO_STAGE_INTEGRATION','scope':'Short actual training checks; not formal weights or paper results.',
            'runs':results}
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
