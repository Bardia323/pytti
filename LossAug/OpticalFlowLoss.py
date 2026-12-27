from pytti.LossAug import MSELoss, LatentLoss
import sys, os, gc
import argparse
import os
import cv2
import glob
import math, copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import imageio
import matplotlib.pyplot as plt
from pytti.Notebook import Rotoscoper
from torchvision.transforms import functional as TF

os.chdir('GMA')
try:
  sys.path.append('core')
  from network import RAFTGMA
  from utilus import flow_viz
  from utilus.utils import InputPadder
finally:
  os.chdir('..')

from pytti.Transforms import apply_flow
from pytti import fetch, to_pil, DEVICE, vram_usage_mode
from pytti.Image.RGBImage import RGBImage

GMA = None
def init_GMA(checkpoint_path):
  global GMA
  if GMA is None:
    with vram_usage_mode('GMA'):
      parser = argparse.ArgumentParser()
      parser.add_argument('--model', help="restore checkpoint", default=checkpoint_path)
      parser.add_argument('--model_name', help="define model name", default="GMA")
      parser.add_argument('--path', help="dataset for evaluation")
      parser.add_argument('--num_heads', default=1, type=int,
                          help='number of heads in attention and aggregation')
      parser.add_argument('--position_only', default=False, action='store_true',
                          help='only use position-wise attention')
      parser.add_argument('--position_and_content', default=False, action='store_true',
                          help='use position and content-wise attention')
      parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
      args = parser.parse_args([])
      GMA = torch.nn.DataParallel(RAFTGMA(args))
      GMA.load_state_dict(torch.load(checkpoint_path))
      GMA.to(DEVICE)
      GMA.eval()

def sample(tensor, uv, device=DEVICE):
  height, width = tensor.shape[-2:]
  max_pos = torch.tensor([width-1,height-1], device=device).view(2,1,1)
  grid = uv.div(max_pos/2).sub(1).movedim(0,-1).unsqueeze(0)
  return F.grid_sample(tensor.unsqueeze(0), grid, align_corners = True).squeeze(0)

class TargetFlowLoss(MSELoss):
  def __init__(self, comp, weight = 0.5, stop = -math.inf, name = "direct target loss", image_shape = None):
    super().__init__(comp, weight, stop, name, image_shape)
    with torch.no_grad():
      self.register_buffer('last_step', comp.clone())
      self.mag = 1

  @torch.no_grad()
  def set_target_flow(self, flow, device=DEVICE):
    self.comp.set_(flow.movedim(-1,1).to(device, memory_format = torch.channels_last))
    self.mag = float(torch.linalg.norm(self.comp, dim = 1).square().mean())
  
  @torch.no_grad()
  def set_last_step(self, last_step_pil, device = DEVICE):
    last_step = TF.to_tensor(last_step_pil).unsqueeze(0).to(device, memory_format = torch.channels_last)
    self.last_step.set_(last_step)

  def get_loss(self, input, img, device=DEVICE):
    os.chdir('GMA')
    try:
      init_GMA('checkpoints/gma-sintel.pth')
      image1 = self.last_step
      image2 = input
      padder = InputPadder(image1.shape)
      image1, image2 = padder.pad(image1, image2)
      _, flow = GMA(image1, image2, iters=3, test_mode=True)
      flow = flow.to(device, memory_format = torch.channels_last)
    finally:
      os.chdir('..')
    return super().get_loss(TF.resize(flow, self.comp.shape[-2:]), img)/self.mag


class OpticalFlowLoss(MSELoss):
  @staticmethod
  @torch.no_grad()
  def motion_edge_map(flow_forward, flow_backward, img, border_mode = 'smear', sampling_mode = 'bilinear',device=DEVICE):
    # algorithm based on https://github.com/manuelruder/artistic-videos/blob/master/consistencyChecker/consistencyChecker.cpp
    # reimplemented in pytorch by Henry Rachootin
    # // consistencyChecker
    # // Check consistency of forward flow via backward flow.
    # //
    # // (c) Manuel Ruder, Alexey Dosovitskiy, Thomas Brox 2016
    dx_ker = torch.tensor([[[[0,0,0],[1,0,-1],[0, 0,0]]]], device = device).float().div(2).repeat(2,2,1,1)
    dy_ker = torch.tensor([[[[0,1,0],[0,0, 0],[0,-1,0]]]], device = device).float().div(2).repeat(2,2,1,1)
    f_x = nn.functional.conv2d(flow_backward, dx_ker,  padding='same')
    f_y = nn.functional.conv2d(flow_backward, dy_ker,  padding='same')
    motionedge = torch.cat([f_x,f_y]).square().sum(dim=(0,1))

    height, width = flow_forward.shape[-2:]
    y,x = torch.meshgrid([torch.arange(0,height), torch.arange(0,width)])
    x = x.to(device)
    y = y.to(device)

    p1 = torch.stack([x,y])
    v1 = flow_forward.squeeze(0)
    p0 = p1 + flow_backward.squeeze()
    v0 = sample(v1, p0)
    p1_back = p0 + v0
    v1_back = flow_backward.squeeze(0)
  
    r1 = torch.floor(p0)
    r2 = r1 + 1
    max_pos = torch.tensor([width-1,height-1], device=device).view(2,1,1)
    min_pos = torch.tensor([0, 0], device=device).view(2,1,1)
    overshoot = torch.logical_or(r1.lt(min_pos),r2.gt(max_pos))
    overshoot = torch.logical_or(overshoot[0],overshoot[1])

    missed = (p1_back - p1).square().sum(dim=0).ge(torch.stack([v1_back,v0]).square().sum(dim=(0,1)).mul(0.01).add(0.5))
    motion_boundary = motionedge.ge(v1_back.square().sum(dim=0).mul(0.01).add(0.002))

    reliable = torch.ones((height, width), device=device)
    reliable[motion_boundary] = 0
    reliable[missed] = -1
    reliable[overshoot] = 0
    mask = TF.gaussian_blur(reliable.unsqueeze(0), 3).clip(0,1)

    return mask

  @staticmethod
  @torch.no_grad()
  def get_flow(image1, image2, device=DEVICE, max_long=768, iters=8):
    """Fast FP16 optical flow (single direction) capped at `max_long` px then upscaled cleanly."""
    ckpt = os.path.join('GMA', 'checkpoints', 'gma-sintel.pth')
    if GMA is None:
      init_GMA(ckpt)
    if isinstance(image1, Image.Image):
      image1 = TF.to_tensor(image1).unsqueeze(0).to(device)
    if isinstance(image2, Image.Image):
      image2 = TF.to_tensor(image2).unsqueeze(0).to(device)
    H, W = image1.shape[-2:]
    scale = min(1.0, float(max_long) / max(1, max(H, W)))
    if scale < 0.99:
      hs = max(64, int(round(H * scale / 8)) * 8)
      ws = max(64, int(round(W * scale / 8)) * 8)
      im1 = F.interpolate(image1.float(), size=(hs, ws), mode='area')
      im2 = F.interpolate(image2.float(), size=(hs, ws), mode='area')
    else:
      hs, ws = H, W
      im1, im2 = image1.float(), image2.float()
    padder = InputPadder(im1.shape)
    im1p, im2p = padder.pad(im1, im2)
    with torch.cuda.amp.autocast(dtype=torch.float16, enabled=im1p.is_cuda):
      _, flow_up = GMA(im1p, im2p, iters=iters, test_mode=True)
    flow_up = padder.unpad(flow_up.float())
    if (hs, ws) != (H, W):
      flow_up = F.interpolate(flow_up, size=(H, W), mode='bilinear', align_corners=False)
      flow_up[:, 0] *= (float(W) / float(ws))
      flow_up[:, 1] *= (float(H) / float(hs))
    return flow_up

  @staticmethod
  @torch.no_grad()
  def get_flow_bidir(image1, image2, device=DEVICE, max_long=768, iters=8):
    """Batched forward+backward FP16 optical flow in ONE GPU call (2x faster than two calls!)."""
    ckpt = os.path.join('GMA', 'checkpoints', 'gma-sintel.pth')
    if GMA is None:
      init_GMA(ckpt)
    if isinstance(image1, Image.Image):
      image1 = TF.to_tensor(image1).unsqueeze(0).to(device)
    if isinstance(image2, Image.Image):
      image2 = TF.to_tensor(image2).unsqueeze(0).to(device)
    H, W = image1.shape[-2:]
    scale = min(1.0, float(max_long) / max(1, max(H, W)))
    if scale < 0.99:
      hs = max(64, int(round(H * scale / 8)) * 8)
      ws = max(64, int(round(W * scale / 8)) * 8)
      im1 = F.interpolate(image1.float(), size=(hs, ws), mode='area')
      im2 = F.interpolate(image2.float(), size=(hs, ws), mode='area')
    else:
      hs, ws = H, W
      im1, im2 = image1.float(), image2.float()
    padder = InputPadder(im1.shape)
    im1p, im2p = padder.pad(im1, im2)
    a = torch.cat([im1p, im2p], dim=0)
    b = torch.cat([im2p, im1p], dim=0)
    with torch.cuda.amp.autocast(dtype=torch.float16, enabled=a.is_cuda):
      _, flow_up = GMA(a, b, iters=iters, test_mode=True)
    flow_up = padder.unpad(flow_up.float())
    if (hs, ws) != (H, W):
      flow_up = F.interpolate(flow_up, size=(H, W), mode='bilinear', align_corners=False)
      flow_up[:, 0] *= (float(W) / float(ws))
      flow_up[:, 1] *= (float(H) / float(hs))
    return flow_up[0:1], flow_up[1:2]

  def __init__(self, comp, weight = 0.5, stop = -math.inf, name = "direct target loss", image_shape = None):
    super().__init__(comp, weight, stop, name, image_shape)
    with torch.no_grad():
      self.latent_loss = MSELoss(comp.new_zeros((1,1,1,1)), weight, stop, name, image_shape)
      self.register_buffer('bg_mask',comp.new_zeros((1,1,1,1)))

  @torch.no_grad()
  def set_flow(self, frame_prev, frame_next, img, path, border_mode = 'smear', sampling_mode = 'bilinear', device = DEVICE):
    if path is not None:
      img = img.clone()
      state_dict = torch.load(path)
      img.load_state_dict(state_dict)

    image1 = TF.to_tensor(frame_prev).unsqueeze(0).to(device) if isinstance(frame_prev, Image.Image) else frame_prev.to(device)
    image2 = TF.to_tensor(frame_next).unsqueeze(0).to(device) if isinstance(frame_next, Image.Image) else frame_next.to(device)

    if self.bg_mask.shape[-2:] != image1.shape[-2:]:
      bg_mask = TF.resize(self.bg_mask, image1.shape[-2:])
      self.bg_mask.set_(bg_mask)
    noise = torch.empty_like(image2)
    noise.normal_(mean = 0, std = 0.05)
    noise.mul_(self.bg_mask)
    #adding the same noise vectors to both images forces
    #the flow model to match those parts of the frame, effectively
    #disabling the flow in those areas.
    image1.add_(noise)
    image2.add_(noise)

    # bdy = image2.clone().squeeze(0).mean(dim = 0)
    # h, w = bdy.shape
    # s = 4
    # bdy[s:-s,s:-s] = 0
    # mean = bdy.sum().div(w*h - (w-2*s)*(h-s*2))
    # overlay = image2.gt(0.5) if mean > 0.5 else image2.lt(0.5)
    # noise = torch.empty_like(image2)
    # noise.normal_(mean = 0, std = 0.05)
    # noise[torch.logical_not(overlay)] = 0
    # image1.add_(noise)
    # image2.add_(noise)

    flow_forward, flow_backward = OpticalFlowLoss.get_flow_bidir(image1, image2, device=device)
    unwarped_target_direct = img.decode_tensor()
    flow_target_direct = apply_flow(img, -flow_backward, border_mode = border_mode, sampling_mode = sampling_mode)
    
    fancy_mask = OpticalFlowLoss.motion_edge_map(flow_forward, flow_backward, img, border_mode, sampling_mode)
    
    target_direct = flow_target_direct
    target_latent = img.get_latent_tensor(detach = True)
    mask = fancy_mask.unsqueeze(0)

    self.comp.set_(target_direct)
    self.latent_loss.comp.set_(target_latent)
    self.set_flow_mask(mask)

    return None, fancy_mask

  @torch.no_grad()
  def set_flow_mask(self,mask):
    super().set_mask(TF.resize(mask, self.comp.shape[-2:]))
    if mask is not None:
      self.latent_loss.set_mask(TF.resize(mask, self.latent_loss.comp.shape[-2:]))
    else:
      self.latent_loss.set_mask(None)

  @torch.no_grad()
  def set_mask(self, mask, inverted = False, device = DEVICE):
    if isinstance(mask, str) and mask != '':
      if mask[0] == '-':
        mask = mask[1:]
        inverted = True
      if mask.strip()[-4:] == '.mp4':
        r = Rotoscoper(mask,self)
        r.update(0)
        return
      mask = Image.open(fetch(mask)).convert('L')
    if isinstance(mask, Image.Image):
      with vram_usage_mode('Masks'):
        mask = TF.to_tensor(mask).unsqueeze(0).to(device, memory_format = torch.channels_last)
    if mask not in ['',None]:
      #this is where the inversion is. This mask is naturally inverted :)
      #since it selects the background
      self.bg_mask.set_(mask if inverted else (1-mask))
      
  def get_loss(self, input, img):
    l1 = super().get_loss(input, img)
    l2 = self.latent_loss.get_loss(img.get_latent_tensor(), img)
    #print(float(l1),float(l2))
    return l1+l2*img.latent_strength


    
