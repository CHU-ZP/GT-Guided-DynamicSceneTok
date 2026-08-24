import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json

from src.misc.dl3dv_utils import load_metadata
from src.misc.camera_utils import convert_poses

def get_extrinsics(path):
    scene = load_metadata(path, scale_focal_by_256=False)
    extrinsics, intrinsics= convert_poses(scene["cameras"])

    return extrinsics, intrinsics

def get_trajectory(extrinsics):
    R = extrinsics[:, :3, :3]
    t = extrinsics[:, :3, 3:]

    return R, t

def plot_trajectory(t1, name=None):
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111, projection="3d")
    x1 = t1[:, 0]
    y1 = t1[:, 1]
    z1 = t1[:, 2]
    ax.plot(x1,y1,z1)

    plt.show()    

    if name is not None:
        plt.savefig(f"trajectory{name}.png")
    else:
        plt.savefig("trajectory.png")

def load_camera_metadata(path):
    with open(path, "r") as f:
        meta_data = json.load(f)
    b = len(meta_data["frames"])
    w2c = torch.eye(4).repeat(b, 1, 1)
    intr = torch.eye(3).repeat(b, 1, 1)

    for i in range(b):
        w2c[i, :, :] = torch.tensor(meta_data["frames"][i]["w2c"], dtype=torch.float32) 
        fx, fy, cx, cy = torch.tensor(meta_data["frames"][i]["fxfycxcy"], dtype=torch.float32)
        intr[i, 0, 0] = fx
        intr[i, 1, 1] = fy
        intr[i, 0, 2] = cx
        intr[i, 1, 2] = cy

    return w2c.inverse(), intr

if __name__ == "__main__":
    path = '/workspace/data/dl3dv/test/5c3af581028068a3c402c7cbe16ecf9471ddf2897c34ab634b7b1b6cf81aba00/transforms.json'
    re10k_path = '/workspace/data/DynamicRE10K/train/metadata_vggt_omega/dl3dv_test_scene.json'
    extrinsics, intrinsics = get_extrinsics(path)
    R, t = get_trajectory(extrinsics[:68])
    plot_trajectory(t, "dl3dv")

    extr_re10k, intr_re10k = load_camera_metadata(re10k_path)
    R_re10k, t_re10k = get_trajectory(extr_re10k[:68])
    plot_trajectory(t_re10k, 're10k')
    
   
    
