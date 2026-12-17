"""Single-core CPU readouts from frozen Stage 1A development checkpoints."""
import hashlib
import json
import math
import os
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

from .dev_runtime import DEV, ROOT, isolate_io

OUT = DEV / 'flow_probe'
LOCK = DEV / 'flowdagger_fair_lock.json'
CHECKPOINT = ROOT / 'outputs/libero_m0_m1_probe/assets/pi05_libero_pytorch'
OLD = DEV.parent / 'phase2b_baselines/cells/b2/camera_view311/seed-0'
# The bank is intersected with SealV3-admitted real development instructions at runtime.
PARAPHRASES = {
    'pick up the book and place it in the back compartment of the caddy':
        'lift the book and set it inside the rear compartment of the caddy',
    'put both moka pots on the stove': 'place the two moka pots on top of the stove',
    'put both the alphabet soup and the tomato sauce in the basket':
        'place the tomato sauce and the alphabet soup inside the basket',
    'put both the cream cheese box and the butter in the basket':
        'place the butter and the box of cream cheese inside the basket',
    'put the black bowl in the bottom drawer of the cabinet and close it':
        'place the black bowl inside the lowest cabinet drawer then shut that drawer',
    'put the white mug on the plate and put the chocolate pudding to the right of the plate':
        'place the white mug on the plate then set the chocolate pudding on the right side of the plate',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cpu_runtime():
    os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      BLIS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                      TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1', RAYON_NUM_THREADS='1')
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.nice(10)
    isolate_io()
    OUT.mkdir(exist_ok=True)
    from guard_adapt import runtime
    original = runtime.configure_runtime
    def private():
        runtime.OUTPUT, runtime.RUNTIME = OUT, OUT/'runtime'
        return original()
    runtime.configure_runtime = private
    private()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 0 and len(os.sched_getaffinity(0)) == 1
    from guard_adapt.v3 import seal_v3
    seal_v3.OUT = DEV
    guard = seal_v3.install()
    assert guard.sealed_hits == 0
    return guard


def frozen_tower_and_transform():
    import torch
    from safetensors import safe_open
    from transformers import PaliGemmaConfig, SiglipVisionModel
    from openpi import transforms
    from openpi.training import checkpoints, config
    cfg = PaliGemmaConfig().vision_config
    cfg.intermediate_size, cfg.projection_dim, cfg.projector_hidden_act = 4304, 2048, 'gelu_fast'
    assert (cfg.num_hidden_layers, cfg.image_size, cfg.patch_size) == (27,224,14)
    with torch.device('meta'):
        tower = SiglipVisionModel(cfg)
    prefix = 'paligemma_with_expert.paligemma.model.vision_tower.'
    path = CHECKPOINT / 'model.safetensors'
    with safe_open(path, framework='pt', device='cpu') as fp:
        state = {k[len(prefix):]: fp.get_tensor(k) for k in fp.keys() if k.startswith(prefix)}
        tower.load_state_dict(state, strict=True, assign=True)
        alias = 'paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight'
        token_key = fp.metadata()[alias]
    # Meta construction leaves this non-persistent buffer without data.
    tower.vision_model.embeddings.position_ids = torch.arange(256).reshape(1,-1)
    tower.eval().requires_grad_(False)
    train = config.get_config('pi05_libero')
    data = train.data.create(train.assets_dirs, train.model)
    norm = checkpoints.load_norm_stats(CHECKPOINT/'assets', data.asset_id)
    transform = transforms.compose([transforms.InjectDefaultPrompt(None), *data.data_transforms.inputs,
                                    transforms.Normalize(norm,use_quantiles=data.use_quantile_norm),
                                    *data.model_transforms.inputs])
    return tower, transform, token_key


def tensors(transform, obs, fixed, prompt):
    import jax
    import numpy as np
    import torch
    from openpi.models.model import Observation
    from openpi.models_pytorch.preprocessing_pytorch import preprocess_observation_pytorch
    data = transform(dict(obs, prompt=prompt, **{'observation/state':fixed.copy()}))
    batch = jax.tree.map(lambda a: torch.from_numpy(np.array(a))[None],data)
    return preprocess_observation_pytorch(Observation.from_dict(batch),train=False)


def prompt_states(transform, token_key, observation, fixed, strings):
    import torch
    from safetensors import safe_open
    with safe_open(CHECKPOINT/'model.safetensors',framework='pt',device='cpu') as fp:
        table = fp.get_slice(token_key)
        result = {}
        for prompt in strings:
            obs = tensors(transform,observation,fixed,prompt)
            ids = obs.tokenized_prompt[0]
            rows = torch.stack([table[int(i):int(i)+1][0] for i in ids.unique()])
            _, ix = ids.unique(return_inverse=True)
            language = rows[ix].to(torch.bfloat16)[None] * math.sqrt(rows.shape[-1])
            result[prompt] = (language, obs.tokenized_prompt_mask, obs.state)
    return result


def controlled_quadrants(tokens):
    import torch
    # Transplant the frame's top-left 8x8 SigLIP tile among four positions.
    # All other positions contain the same bottom-right tile from this frame.
    grid = tokens.reshape(1,16,16,-1)
    tile, background = grid[:,:8,:8], grid[:,8:,8:]
    for label in range(4):
        blocks = [tile if i == label else background for i in range(4)]
        synthetic = torch.cat([torch.cat(blocks[:2],2),torch.cat(blocks[2:],2)],1)
        yield synthetic.reshape_as(tokens)


def trace_frame(tower, transform, heads, obs, fixed, language, bank):
    import torch
    from guard_adapt.v3.baselines.flowdagger_noise import FlowPolicy
    from .flowdagger_fair import FairFlowPolicy
    neutral = 'perform the task'
    inputs = tensors(transform,obs,fixed,neutral)
    # A shared CPU encoder is used for both archived heads. Keep its source
    # checkpoint in FP32 so this portable diagnostic needs no GPU kernels.
    views = tuple(tower(inputs.images[k]).last_hidden_state for k in ('base_0_rgb','left_wrist_0_rgb'))
    holder = SimpleNamespace()
    def head_out(first, prompt):
        words, text_mask, state = language[prompt]
        assert torch.equal(inputs.state, state)
        mask = torch.cat([torch.ones(1,512,dtype=torch.bool),text_mask],1)
        shared = SimpleNamespace(images=(first,views[1]), language=words, mask=mask, state=state)
        return [head(feature(holder,shared)).float().flatten().tolist() for head,feature in
                zip(heads,(FlowPolicy.features,FairFlowPolicy.features),strict=True)]
    return dict(xy=obs['observation/state'][:2].tolist(), natural=head_out(views[0],neutral),
                quadrant=[head_out(tile,neutral) for tile in controlled_quadrants(views[0])],
                canonical=[head_out(views[0],p) for p in bank],
                paraphrase=[head_out(views[0],PARAPHRASES[p]) for p in bank])


def ridge(x,y,xt):
    import numpy as np
    center=x.mean(0); scale=np.maximum(x.std(0),1e-4)
    a,b=(x-center)/scale,(xt-center)/scale
    # Fixed regularization. All centering, scaling and fitting use deployments 1–3.
    lam=.01*len(a)
    return y.mean(0)+b@np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@(y-y.mean(0)))


def readouts(groups,bank):
    import numpy as np
    results={}
    for head_id,name in enumerate(('original','fair')):
        train = [f for g in groups[:3] for f in g['frames']]
        test = [f for g in groups[3:] for f in g['frames']]
        output={}
        coord=lambda frames: np.array([f['xy'] for f in frames])
        latent=lambda frames: np.array([f['natural'][head_id] for f in frames])
        xy=coord(test); pred=ridge(latent(train),coord(train),latent(test))
        def gripper(p):
            return dict(euclidean_mae_cm=float(100*np.linalg.norm(p-xy,axis=1).mean()),
                        mae_per_axis_cm=(100*np.abs(p-xy).mean(0)).tolist())
        output['real_gripper_xy']=dict(readout=gripper(pred),training_mean=gripper(coord(train).mean(0)))
        for test_field in ('quadrant','canonical','paraphrase'):
            tr_field='canonical' if test_field=='paraphrase' else test_field
            classes=4 if test_field=='quadrant' else len(bank)
            for centered in (False,True):
                def design(frames,field):
                    x=np.array([[example[head_id] for example in frame[field]] for frame in frames])
                    if centered:
                        x=x-x.mean(1,keepdims=True)
                    return x.reshape(-1,x.shape[-1]), np.tile(np.arange(classes),len(frames))
                x,y=design(train,tr_field);xt,yt=design(test,test_field)
                scores=ridge(x,np.eye(classes)[y],xt)
                # Treat negligible score differences as a tie with deterministic first-class choice.
                predicted=(scores >= scores.max(1,keepdims=True)-1e-8).argmax(1)
                confusion=np.zeros((classes,classes),dtype=int);np.add.at(confusion,(yt,predicted),1)
                hits=(yt==predicted).reshape(-1,classes)
                label=test_field+('_within_frame' if centered else '_raw')
                output[label]=dict(correct=int(hits.sum()), n=int(hits.size), accuracy=float(hits.mean()),
                                   chance=1/classes, confusion=confusion.tolist(),
                                   accuracy_by_deployment=[float(v.mean()) for v in np.split(hits,[len(groups[3]['frames'])])])
        results[name]=output
    return results


def main():
    guard=cpu_runtime()
    import numpy as np
    import torch
    from guard_adapt.v3.inventory_v3 import atomic, write
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.clean_pools import roster
    from guard_adapt.v3.baselines.flowdagger_noise import LatentHead
    from .flowdagger_fair import SpatialNoiseHead, load_lock
    from .dev_flow import sha as source_sha
    assert shutil.disk_usage(OUT).free > 150e9
    before=sha(LOCK); locked=load_lock(LOCK); lock=json.loads(LOCK.read_bytes())
    fair_path=DEV/lock['evidence_root']/'online/camera_view311/seed-0/head-5.pkl'
    old_path=OLD/'head-5.pkl'
    bank=sorted(set(PARAPHRASES)&{p for _,p,_ in roster()}); assert len(bank)>=3,bank
    assert set(bank).isdisjoint(PARAPHRASES.values())
    heads=(LatentHead(1152),SpatialNoiseHead(1152,2048,locked['dimensions']))
    for head,path in zip(heads,(old_path,fair_path),strict=True):
        with path.open('rb') as f:
            state=pickle.load(f)
        assert all(t.device.type=='cpu' for t in state.values())
        head.load_state_dict(state); head.eval().requires_grad_(False)
    folder,records=pv._prefix('camera_view311','C',5)
    records=[r for r in records if r['effective_update']]
    assert [r['instance_id'] for r in records] == lock['training']+lock['validation']
    input_hashes=json.loads((DEV/lock['evidence_root']/'inputs.json').read_bytes())['deployments']
    fingerprint=dict(program=source_sha(Path(__file__)), lock=before, heads=[sha(old_path),sha(fair_path)],
                     bank=bank, paraphrases=[PARAPHRASES[p] for p in bank], ridge_alpha_per_example=.01,
                     group_inputs=[r['sha256'] for r in input_hashes], max_evenly_spaced_frames_per_deployment=12)
    where=OUT/hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()[:16]
    write(where/'protocol.json',fingerprint)
    tower,transform,token_key=frozen_tower_and_transform(); language=None; fixed=None; groups=[]
    with torch.inference_mode():
        for episode,(rec,inp) in enumerate(zip(records,input_hashes,strict=True),1):
            pv.check(rec['instance']); assert guard.sealed_hits==0 and rec['instance']==inp['instance']
            assert source_sha(folder/rec['data'])==inp['sha256'] and shutil.disk_usage(OUT).free>150e9
            human,_=pv._load_data(folder,rec)
            if episode==1:
                fixed=human[0][0]['observation/state'].copy()
                language=prompt_states(transform,token_key,human[0][0],fixed,['perform the task',*bank,*[PARAPHRASES[p] for p in bank]])
            path=where/f'deployment-{episode}.json'
            if not path.exists():
                frames=[]
                ix=np.linspace(0,len(human)-1,min(12,len(human)),dtype=int).tolist()
                for offset in ix:
                    saved=where/f'frames-{episode}'/f'{offset:03d}.json'
                    if not saved.exists():
                        write(saved,trace_frame(tower,transform,heads,human[offset][0],fixed,language,bank))
                    frames.append(json.loads(saved.read_bytes()))
                    atomic(OUT/'PROGRESS.md',f'开发集 CPU 探针 · 部署 {episode}/5 · 已提交 {len(frames)}/{len(ix)} 帧。\n'.encode())
                write(path,dict(deployment=episode,instance_id=rec['instance_id'],offsets=ix,frames=frames))
            groups.append(json.loads(path.read_bytes())); print('cached dev deployment',episode,'frames',len(groups[-1]['frames']),flush=True)
    assert sha(LOCK)==before and guard.sealed_hits==0
    results=readouts(groups,bank)
    inv={k:dict(pooled=v['pooled_physical_mae'],per_sample=v['per_sample_mae'],above_or_equal_005=sum(x>=.05 for x in v['per_sample_mae'])) for k,v in lock['inversion']['rules'].items()}
    old_n=json.loads((OLD/'k5/cell.json').read_bytes())['n_stream']
    duplicates={}
    for method,directory,n in [('original',OLD,old_n),('fair',fair_path.parent,lock['online']['n_stream'])]:
        used={json.loads((directory/f'deployed-{i:03d}.json').read_bytes())['instance_id'] for i in range(n)}
        duplicates[method]=sorted(set(r['instance_id'] for r in records[3:]) & used)
    output=dict(locked_sha256=before,config_unchanged=True,sealed_hits=guard.sealed_hits,probe_source_sha256=fingerprint['program'],
                python_cpu_affinity=list(os.sched_getaffinity(0)),torch_threads=torch.get_num_threads(),cuda_visible_device_count=torch.cuda.device_count(),
                arithmetic='FP32 CPU SigLIP and CPU FP32 readout of archived heads; BF16 checkpoint token lookup, FP32 accumulation; no ODE or policy rollout',
                probe_protocol=fingerprint, groups=[{k:v for k,v in g.items() if k!='frames'} for g in groups],
                train_groups=[1,2,3],evaluation_groups=[4,5],prompt_bank=bank,heldout_paraphrases=[PARAPHRASES[p] for p in bank],
                validation_init_overlap_with_archived_head_streams=duplicates,
                readout_input='70 final predicted latent coordinates only; both explicit state and state in the tokenizer are fixed to the first training frame. Within-frame scores subtract the unlabeled intervention-bank mean at each image.',
                readout_labels='XY is end-effector world position in meters from simulator sensors. Quadrant is the destination of a transplanted real top-left SigLIP tile among three bottom-right distractors. Prompt labels identify crossed admitted task instructions. Held-out paraphrases are manually defined and never fit.',
                units='Frames from one trajectory are correlated. Accuracy is descriptive across two validation deployments. Synthetic tile and task-ID decoding do not measure object-localization accuracy or execution success.',
                readouts=results,inversion_physical_mae=inv,evidence=str(where.relative_to(DEV)))
    write(OUT/'flow_probe_report.json',output)
    lines=['# FlowDAgger 开发集探针', '',
           f"部署 1–3 拟合，部署 4–5 评估。验证含 {sum(len(g['frames']) for g in groups[3:])} 个真实救场帧和 {len(bank)} 个均衡指令类别。输入仅为已锁噪声头最终 70 维输出。",'',
           '| 诊断 | 原版 | 公平版 |','|---|---:|---:|']
    for metric in results['original']:
        pair=[results[m][metric] for m in ('original','fair')]
        if metric=='real_gripper_xy':
            lines.append('| 真实夹爪 XY 欧氏平均误差（cm） | '+ ' | '.join(f"{v['readout']['euclidean_mae_cm']:.3f}" for v in pair)+' |')
            lines.append('| 训练均值预测误差（cm） | '+ ' | '.join(f"{v['training_mean']['euclidean_mae_cm']:.3f}" for v in pair)+' |')
        else:
            lines.append(f'| {metric} | '+ ' | '.join(f"{v['correct']}/{v['n']} ({v['accuracy']:.1%})" for v in pair)+' |')
    lines.extend(['', 'quadrant 使用真实 SigLIP 特征块构造已知象限。canonical 检验真实开发集任务指令辨别，paraphrase 使用拟合时未见的同义改写。raw 使用帧中各自的头输出，within_frame 在每帧扣除全部干预输出的无标签均值。', '',
                  '真实夹爪坐标只用于回归标签。显式状态和分词器中的状态均固定。多帧来自同一轨迹，因此结果按描述性探针解读。合成格块定位、指令身份读出和实际执行成功率各自衡量不同能力。', '',
                  f"反演的 8 样本合并门槛沿用 Phase 2B。7 维规则有 {inv['7']['above_or_equal_005']}/8 个单例 MAE ≥ 0.05，32 维规则有 {inv['32']['above_or_equal_005']}/8 个。完整逐例数值与分部署结果见 flow_probe_report.json。"])
    atomic(OUT/'FLOW_PROBE_REPORT.md',('\n'.join(lines)+'\n').encode())
    atomic(OUT/'PROGRESS.md',b'CPU diagnostic complete. All five development deployments committed.\n')
    print(json.dumps({m:{k:(v['accuracy'] if 'accuracy' in v else v) for k,v in d.items()} for m,d in results.items()},indent=1),flush=True)


if __name__=='__main__':
    main()
