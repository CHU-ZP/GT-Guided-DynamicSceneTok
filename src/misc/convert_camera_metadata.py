import json
from src.misc.dl3dv_utils import load_metadata
from src.misc.camera_utils import convert_poses
import torch

def get_poses(poses):
    b = poses.shape[0]
    intr = torch.eye(3).repeat(b, 1, 1)
    fx, fy, cx, cy = poses[:, :4].T
    intr[:, 0, 0] = fx
    intr[:, 1, 1] = fy
    intr[:, 0, 2] = cx
    intr[:, 1, 2] = cy
    w2c = torch.eye(4).repeat(b, 1, 1)
    w2c[:, :3] = poses[:, 6:].reshape(b, 3, 4)
    
    return w2c, intr

def convert_dl3dv_2_dynamic_re10K(path, new_name):
    scene = load_metadata(path, scale_focal_by_256=False)
    extrinsics, intrinsics = get_poses(scene["cameras"])

    dl3dv_dict = {"frames": []}

    for w2c, cam_intr in zip(extrinsics, intrinsics):
        view = {"w2c": w2c.tolist()}

        diagonal = torch.diagonal(cam_intr).tolist()
        fx, fy, _ = diagonal
        cx, cy, _ = cam_intr[:, 2].tolist()

        view["fxfycxcy"] = [fx, fy, cx, cy]

        dl3dv_dict["frames"].append(view)

    with open(new_name, 'w') as json_file:
        json.dump(dl3dv_dict, json_file, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    path = '/workspace/data/dl3dv/test/02267acf6fb98de36173bf4e7db9734c8c421dcb00267e42964dc15134cbb1be/nerfstudio/transforms.json'
    new_name = 'dl3dv_test_scene2.json'
    convert_dl3dv_2_dynamic_re10K(path, new_name)
