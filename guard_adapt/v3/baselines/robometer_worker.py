"""Length-framed IPC. Only this process imports the official LeRobot checkpoint stack."""
import json
import os
import socket
import struct
import sys

def send_json(stream,obj):
    data=json.dumps(obj,allow_nan=False).encode()
    stream.write(struct.pack("!I",len(data))+data)
    stream.flush()

def read_json(stream):
    header=stream.read(4)
    if not header:
        raise EOFError
    size=struct.unpack("!I",header)[0]
    if size>1_000_000:
        raise ValueError("oversize IPC header")
    return json.loads(stream.read(size))

def main():
    import importlib.metadata as md
    import numpy as np
    import torch
    from lerobot.configs.rewards import RewardModelConfig
    from lerobot.rewards.robometer import RobometerConfig, RobometerRewardModel
    from lerobot.rewards.robometer.modeling_robometer import ROBOMETER_FEATURE_PREFIX
    from lerobot.rewards.robometer.processor_robometer import RobometerEncoderProcessorStep
    import hashlib
    from huggingface_hub import hf_hub_download, model_info
    checkpoint="lerobot/Robometer-4B"
    revision="d909dc9caf341cfbe72c77d65acb6c13cd932d1a"
    info=model_info(checkpoint,revision=revision,files_metadata=True)
    assert info.sha==revision
    expected=next(f.lfs.sha256 for f in info.siblings if f.rfilename=="model.safetensors")
    weights=hf_hub_download(checkpoint,"model.safetensors",revision=revision)
    with open(weights,"rb") as src:
        weights_sha=hashlib.file_digest(src,"sha256").hexdigest()
    assert weights_sha==expected
    cfg=RewardModelConfig.from_pretrained(checkpoint,revision=revision)
    assert isinstance(cfg,RobometerConfig) and cfg.base_model_id=="Qwen/Qwen3-VL-4B-Instruct"
    cfg.device="cuda"
    assert cfg.reward_output=="progress"
    assert cfg.pretrained_path==checkpoint
    model=RobometerRewardModel.from_pretrained(checkpoint,config=cfg,revision=revision,strict=True).to("cuda").eval()
    encoder=RobometerEncoderProcessorStep(base_model_id=cfg.base_model_id,use_multi_image=cfg.use_multi_image,
              use_per_frame_progress_token=cfg.use_per_frame_progress_token,max_frames=cfg.max_frames)
    sock=socket.socket(fileno=int(sys.argv[1]))
    with sock,sock.makefile("rwb") as stream:
        send_json(stream,dict(pid=os.getpid(),revision=revision,model=checkpoint,max_frames=cfg.max_frames,
                              base_model_id=cfg.base_model_id,reward_output=cfg.reward_output,weights_sha256=weights_sha,
                              packages={k:md.version(k) for k in ("lerobot","torch","transformers","huggingface-hub")},
                              allocated_GiB=torch.cuda.memory_allocated()/2**30))
        while True:
            try:
                header=read_json(stream)
            except EOFError:
                break
            dims=header["shape"]
            if len(dims)!=4 or dims[-1]!=3 or not 1<=dims[0]<=cfg.max_frames or not all(0<n<=1024 for n in dims[1:]):
                raise ValueError(dims)
            size=int(np.prod(dims))
            frames=np.frombuffer(stream.read(size),np.uint8).reshape(dims).copy()
            features=encoder.encode_samples([(frames,header["prompt"])])
            batch={ROBOMETER_FEATURE_PREFIX+k:v for k,v in features.items()}
            with torch.inference_mode():
                value=float(model.compute_reward(batch).item())
            assert 0<=value<=1 and np.isfinite(value)
            send_json(stream,dict(progress=value,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
if __name__=="__main__":
    main()
