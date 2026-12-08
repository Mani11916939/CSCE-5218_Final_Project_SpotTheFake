import torch
from torch import nn
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
import io

def degrade(im,kind='clean',level=0):
    from PIL import ImageFilter
    if kind=='blur': return im.filter(ImageFilter.GaussianBlur(level))
    if kind in ('resize','screenshot'):
        w,h=im.size; scale=level if kind=='resize' else .5
        im=im.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.BILINEAR).resize((w,h),Image.Resampling.BILINEAR)
    if kind in ('jpeg','screenshot'):
        b=io.BytesIO(); im.save(b,format='JPEG',quality=int(level)); b.seek(0)
        with Image.open(b) as decoded: return decoded.convert('RGB')
    return im

def features(im,size):
    a=np.asarray(im.resize((size,size)).convert('L'),dtype=np.float32)/255
    f=np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a-a.mean()))))
    yy,xx=np.indices(a.shape); r=np.sqrt((yy-size//2)**2+(xx-size//2)**2); bins=np.minimum((r/r.max()*16).astype(int),15)
    radial=np.bincount(bins.ravel(),weights=f.ravel(),minlength=16)/np.maximum(1,np.bincount(bins.ravel(),minlength=16))
    residual=a-gaussian_filter(a,1); z=np.abs(residual)
    return np.r_[radial,residual.std(),z.mean(),np.quantile(z,[.5,.9,.99])].astype('float32')

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__(); layers=[]; c=3
        for k in [32,64,128,128]:
            layers.extend([nn.Conv2d(c,k,3,padding=1),nn.BatchNorm2d(k),nn.ReLU(),nn.MaxPool2d(2)]); c=k
        self.features=nn.Sequential(*layers); self.head=nn.Linear(c,1)
    def forward(self,x): return self.head(self.features(x).mean((2,3))).flatten()

class FrozenProbe(nn.Module):
    def __init__(self,encoder,dim,clip=False):
        super().__init__(); self.encoder=encoder.requires_grad_(False); self.head=nn.Linear(dim,1); self.clip=clip
    def train(self,mode=True):
        super().train(mode); self.encoder.eval(); return self
    def forward(self,x):
        with torch.no_grad():
            z=self.encoder.encode_image(x) if self.clip else self.encoder(x)
            if self.clip: z=torch.nn.functional.normalize(z.float(),dim=-1)
        return self.head(z.float()).flatten()

def build(name,size):
    from torchvision import models,transforms as T
    norm=T.Normalize([.485,.456,.406],[.229,.224,.225]); resolution=size
    if name=='cnn': model=SmallCNN()
    elif name.startswith('resnet'):
        resolution=224; model=models.resnet50(weights=None if name=='resnet_random' else models.ResNet50_Weights.IMAGENET1K_V2)
        if name=='resnet_frozen': model.fc=nn.Identity(); model=FrozenProbe(model,2048)
        else: model.fc=nn.Linear(2048,1)
    elif name=='clip':
        import open_clip
        encoder,_,preprocess=open_clip.create_model_and_transforms('ViT-B-16',pretrained='openai'); model=FrozenProbe(encoder,512,True)
        resolution=224; norm=T.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
    else: raise ValueError(name)
    train=T.Compose([T.Resize((resolution,resolution)),T.RandomCrop(resolution,padding=max(1,resolution//16),padding_mode='reflect'),T.RandomHorizontalFlip(),T.ToTensor(),norm])
    test=T.Compose([T.Resize((resolution,resolution)),T.ToTensor(),norm])
    return model,train,test
