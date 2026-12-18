"""Selected pinned encoder adapter functions, retained without legacy experiments."""
from pathlib import Path
from types import SimpleNamespace
import ast, collections, hashlib, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2 as transforms
ROOT=Path(__file__).parent
SOURCE_SHA="34c5d1689afd7e0002990a300565e0278ac87a64634e631b60ceb9f30adfe99e"
def _sdpa(module,query,key,value,attention_mask,scaling=None,dropout=0.0,**kwargs):
    if module.training or dropout!=0:raise ValueError('Encoder attention shim is inference-only')
    out=F.scaled_dot_product_attention(query,key,value,attn_mask=attention_mask,dropout_p=0.0,is_causal=False,scale=scaling)
    return out.transpose(1,2).contiguous(),None

def reviewed_classes():
    source=ROOT/'encoder_sources/hf_vit_5_3.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Reviewed encoder source changed')
    names={'ViTEmbeddings','ViTPatchEmbeddings','ViTSelfAttention','ViTSelfOutput','ViTAttention','ViTIntermediate','ViTOutput','ViTLayer','ViTEncoder'}
    tree=ast.parse(source.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    if {n.name for n in nodes}!=names:raise ValueError('Missing reviewed encoder class')
    # Selected classes are copied verbatim from reviewed pinned source. Framework
    # decorators/model hub loading are excluded; only the declared shims exist.
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+nodes,type_ignores=[])
    namespace={'torch':torch,'nn':nn,'collections':collections,'math':math,'torch_int':int,
               'ViTConfig':SimpleNamespace,'GradientCheckpointingLayer':nn.Module,
               'ACT2FN':{'gelu':nn.GELU()},'BaseModelOutput':SimpleNamespace,
               'ALL_ATTENTION_FUNCTIONS':SimpleNamespace(get_interface=lambda name,default:_sdpa if name=='sdpa' else default),
               'eager_attention_forward':None}
    exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
    return namespace

class Encoder(nn.Module):
    def __init__(self,cfg):
        super().__init__();classes=reviewed_classes()
        config=SimpleNamespace(**cfg,_attn_implementation='sdpa')
        if (config.image_size,config.patch_size,config.hidden_size,config.num_hidden_layers)!=(224,14,192,12):
            raise ValueError('Adapter only supports audited fixed224 encoder')
        self.embeddings=classes['ViTEmbeddings'](config,use_mask_token=False)
        self.encoder=classes['ViTEncoder'](config)
        self.layernorm=nn.LayerNorm(192,eps=config.layer_norm_eps)

    def forward(self,pixels):
        if pixels.ndim!=4 or pixels.shape[1:]!=(3,224,224):raise ValueError('Expected normalized [B,3,224,224]')
        if pixels.dtype!=torch.float32:raise ValueError('Audited encoder input contract is FP32')
        x=self.embeddings(pixels,interpolate_pos_encoding=True)
        return self.layernorm(self.encoder(x).last_hidden_state)[:,0]

def preprocess(image_arrays):
    for a in image_arrays:
        if not isinstance(a,np.ndarray) or a.dtype!=np.uint8 or a.ndim!=3 or a.shape[-1]!=3:
            raise ValueError('Expected uint8 HWC RGB images, not float0..255 or CHW')
    transform=transforms.Compose([transforms.ToImage(),transforms.ToDtype(torch.float32,scale=True),
                                 transforms.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225)),transforms.Resize(224,antialias=True)])
    return torch.stack([transform(a) for a in image_arrays])
