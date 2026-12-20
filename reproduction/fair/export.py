import numpy as np,torch,zipfile,io,hashlib
torch.set_num_threads(1)
assert hashlib.sha256(open('ppo_planner.zip','rb').read()).hexdigest()=='050aa1a78ad9b50c355bc27b32a1960b1f98abd069da0683df12978f7f743cb5'
p=torch.load(io.BytesIO(zipfile.ZipFile('ppo_planner.zip').read('policy.pth')),weights_only=True,map_location='cpu')
x=np.random.default_rng(0).random((500,259)).astype('f')
a=torch.from_numpy(x);b=x;d={}
for i,k in enumerate(['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net']):
 w,t=p[k+'.weight'],p[k+'.bias']
 d['w'+str(i)]=w.numpy();d['b'+str(i)]=t.numpy()
 a=torch.nn.functional.linear(a,w,t);b=b@w.numpy().T+t.numpy()
 if i<2:a=torch.tanh(a);b=np.tanh(b)
print(abs(a.numpy()-b).max())
assert np.allclose(a.numpy(),b,atol=1e-5)
np.savez('actor.npz',**d)
