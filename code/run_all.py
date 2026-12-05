# Kaggle driver: runs the models of one dataset on 2 GPUs in parallel, then times all models on an idle GPU.
import subprocess, sys, os, json, glob, time
ds = sys.argv[1]; seeds = sys.argv[2] if len(sys.argv) > 2 else '0,1,2'; epochs = sys.argv[3] if len(sys.argv) > 3 else '30'
out = '/kaggle/working/res'; os.makedirs(out, exist_ok=True)
sys.path.insert(0, '/kaggle/working'); import exp
root = exp.get_root(ds)                       # download once
A = 'manet_r50,unet_r50,fpn_r50,pspnet_r50,segformer_b0'
B = 'dlv3p_r101,unetpp_r34,segformer_b2,dlv3p_r50,unet_r34'
import torch; ng = torch.cuda.device_count(); print('GPUs', ng, flush=True)
cmd = lambda m, g: [sys.executable, '-W', 'ignore', '/kaggle/working/exp.py', '--dataset', ds, '--models', m, '--seeds', seeds, '--epochs', epochs, '--gpu', str(g), '--out', out, '--no_cost', '--data_dir', root]
if ng >= 2:
    ps = [subprocess.Popen(cmd(A, 0)), subprocess.Popen(cmd(B, 1))]; [p.wait() for p in ps]
else:
    subprocess.run(cmd(A + ',' + B, 0))
subprocess.run([sys.executable, '-W', 'ignore', '/kaggle/working/exp.py', '--dataset', ds, '--models', A + ',' + B, '--gpu', '0', '--out', out, '--cost_only', '--data_dir', root])
# compact summary for download
S = {'runs': [json.load(open(f)) for f in sorted(glob.glob(f'{out}/{ds}__*.json'))],
     'cost': {os.path.basename(f)[len(f'cost_{ds}_'):-5]: json.load(open(f)) for f in glob.glob(f'{out}/cost_{ds}_*.json')}}
json.dump(S, open(f'/kaggle/working/summary_{ds}.json', 'w'))
import shutil; shutil.make_archive(f'/kaggle/working/results_{ds}', 'zip', out)
print('ALL DONE', ds, len(S['runs']), 'runs', flush=True)
