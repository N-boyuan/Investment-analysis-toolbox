"""固定官方 Kronos-mini 和 tokenizer 的版本及校验值，只使用 safetensors。"""
import hashlib
import json
import sys
from urllib.request import urlopen
import numpy as np
import torch
from safetensors.torch import load_file
from _shared.data import HOME, CACHE

BASE = HOME/'pretrained'
REV = '369bc0a70ed81565011ad95f331e5a3947b7c85f'
MODELS = {
    'Kronos-mini': ('f4e68697d9d5aed55cef5c96aabc3376bcad9f81',
                    '70daca2cb11e3a979dd6b8ac12ee08e2aace877acf28f5b8dfb4fe5609736201',
                    'a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c'),
    'Kronos-Tokenizer-2k': ('26966d0035065a0cae0ebad7af8ece35bc1fb51c',
                            '0b30a443affb03e05a876a083857de9164f899feb7b4d261da02c485c9a3e3b6',
                            'b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717')
}


def ensure(file, url, expected):
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        with urlopen(url, timeout=100) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'下载校验失败 {file}')
        file.write_bytes(data)
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f'本地文件校验失败 {file}')


def official(device):
    source = BASE/'kronos_src'
    for name, sha in [('model/kronos.py','1a10bf337117794297cf05bd32563f62f49e981b3f64846d5ba329424de209dc'),
                      ('model/module.py','a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f'),
                      ('LICENSE','acb2d194d378204e5f2be4dcd24d39ecac437903620c790c3315a96dab388fdc')]:
        ensure(source/name, f'https://raw.githubusercontent.com/shiyu-coder/Kronos/{REV}/{name}',sha)
    sys.path.insert(0,str(source))
    from model.kronos import Kronos, KronosTokenizer
    models = []
    for cls,(name,(revision,cfg,sha)) in zip((Kronos,KronosTokenizer),MODELS.items()):
        folder = BASE/name
        url = f'https://huggingface.co/NeoQuasar/{name}/resolve/{revision}/'
        ensure(folder/'config.json',url+'config.json',cfg)
        ensure(folder/'model.safetensors',url+'model.safetensors',sha)
        obj = cls(**json.loads((folder/'config.json').read_bytes()))
        obj.load_state_dict(load_file(folder/'model.safetensors'),strict=True)
        models.append(obj.to(device).eval())
    return models


@torch.inference_mode()
def encode(candle, stamp, device):
    """每个样本只标准化自己的历史窗口，提取最后一根 K 线的因果隐向量。"""
    d,n,l,_ = candle.shape
    key = hashlib.sha256(str((MODELS,REV,candle.shape,'v1')).encode())
    for x in (candle,stamp):
        key.update(np.ascontiguousarray(x))
    path = CACHE/f'kronos-{key.hexdigest()[:20]}.npy'
    if path.exists():
        return np.load(path)
    model,tok = official(device)
    flat = candle.reshape(d*n,l,6)
    out = np.empty((d*n,256),dtype='f')
    for k in range(0,len(flat),256):
        q = flat[k:k+256]
        t = stamp[np.arange(k,k+len(q))//n]
        q = ((q-q.mean(1,keepdims=True))/(q.std(1,keepdims=True)+1e-5)).clip(-5,5)
        ids = tok.encode(torch.from_numpy(q).to(device),half=True)
        _, context = model.decode_s1(*ids, stamp=torch.from_numpy(t).long().to(device))
        out[k:k+len(q)] = context[:,-1].cpu().numpy()
        if k%12800==0:
            print(f'Kronos 编码 {k+len(q)}/{len(flat)}',flush=True)
    if not np.isfinite(out).all():
        raise ValueError('Kronos 编码含异常值')
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp,out.reshape(d,n,-1))
    tmp.replace(path)
    return out.reshape(d,n,-1)
