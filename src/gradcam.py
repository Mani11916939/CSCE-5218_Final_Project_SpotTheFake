"""Grad-CAM for misclassified CNN/ResNet images from clean predictions."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from PIL import Image
from models import build
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
class Target:
    def __init__(self,label): self.sign=1 if label else -1
    def __call__(self,output): return self.sign*output.reshape(-1)[0]
class Wrapper(torch.nn.Module):
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,x): return self.model(x).reshape(-1,1)
p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--model',choices=['cnn','resnet','resnet_random'],required=True); p.add_argument('--size',type=int,default=224); p.add_argument('--limit',type=int,default=8); a=p.parse_args(); root=Path(a.run)
model,_,transform=build(a.model,a.size); model.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True)); model.eval(); wrapper=Wrapper(model)
layer=model.features[-4] if a.model=='cnn' else model.layer4[-1]
out=root/'gradcam'; out.mkdir(exist_ok=True)
with GradCAM(model=wrapper,target_layers=[layer]) as cam:
    for file in root.glob('pred_*_clean_0.csv'):
        df=pd.read_csv(file); errors=df[df.label!=df.prediction].head(a.limit)
        for i,r in errors.iterrows():
            with Image.open(r.path) as im: im=im.convert('RGB')
            x=transform(im).unsqueeze(0); h,w=x.shape[-2:]; rgb=np.asarray(im.resize((w,h)),dtype=np.float32)/255
            mask=cam(input_tensor=x,targets=[Target(r.prediction)])[0]; Image.fromarray(show_cam_on_image(rgb,mask,use_rgb=True)).save(out/f'{file.stem}_{i}_true{r.label}_pred{r.prediction}.png')
