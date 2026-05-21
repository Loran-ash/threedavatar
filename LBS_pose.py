import numpy as np
import torch
import smplx
import os
from scipy.spatial.transform import Rotation as R
from plyfile import PlyData, PlyElement
from smplx.lbs import batch_rigid_transform, blend_shapes
import smplx.lbs as lbs_module

SMPLX_MODEL_PATH = "SMPLX_NEUTRAL.npz"
GAUSSIAN_NPZ     = "points_weights.npz"
MOTION_NPZ       = "B21_-_put_down_box_to_walk_stageii.npz"
OUTPUT_DIR       = "put_down_box_to_walk"
os.makedirs(OUTPUT_DIR, exist_ok=True)

geo_data  = np.load(GAUSSIAN_NPZ)
canon_pcd = geo_data['canon_pcd'][0]   # (200800, 3)
sigma     = geo_data['sigma'][0]       # (200800, 1)
rgb       = geo_data['rgb'][0]         # (200800, 3)
radius    = geo_data['radius'][0]      # (200800, 3)
rot       = geo_data['rot'][0]         # (200800, 3)
weights   = geo_data['weights'][0]     # (200800, 55)
N = canon_pcd.shape[0]

motion = np.load(MOTION_NPZ, allow_pickle=True)
motion_body_pose   = motion['pose_body']      # (1006, 63)
motion_glob_orient = motion['root_orient']    # (1006, 3)
motion_transl      = motion['trans']          # (1006, 3)

TOTAL_FRAMES = motion_body_pose.shape[0]      # 1006
print(f"total frames: {TOTAL_FRAMES}")

model = smplx.create(SMPLX_MODEL_PATH, model_type='smplx', gender='neutral', use_pca=False, flat_hand_mean=True)

betas       = torch.zeros(1, 10)
v_template  = model.v_template
shapedirs   = model.shapedirs
J_regressor = model.J_regressor
parents     = model.parents

v_shaped = v_template + blend_shapes(betas, shapedirs)
J = torch.einsum('bik,ji->bjk', v_shaped, J_regressor)
full_pose_base = torch.tensor(model.create_mean_pose(betas), dtype=torch.float32).unsqueeze(0)

for frame_idx in range(TOTAL_FRAMES):
    bp = torch.tensor(motion_body_pose[frame_idx], dtype=torch.float32).view(1, 63)
    go = torch.tensor(motion_glob_orient[frame_idx], dtype=torch.float32).view(1, 3)
    tr = torch.tensor(motion_transl[frame_idx], dtype=torch.float32).view(1, 3)
    
    full_pose_custom = full_pose_base.clone()
    full_pose_custom[0, :3]   = go[0]
    full_pose_custom[0, 3:66] = bp[0]
    
    rot_mats = lbs_module.batch_rodrigues(full_pose_custom.view(-1, 3)).view(1, -1, 3, 3)
    _, tfs = batch_rigid_transform(rot_mats, J, parents)
    tfs_np = tfs[0].numpy()  # (55, 4, 4)
    
    T_blend = np.einsum('nj,jab->nab', weights, tfs_np)
    ones    = np.ones((N, 1), dtype=np.float32)
    pts_h   = np.concatenate([canon_pcd, ones], axis=1)
    
    xyz_posed = np.einsum('nij,nj->ni', T_blend, pts_h)[:, :3] + tr.numpy()
    
    w_tf_rot = T_blend[:, :3, :3]
    rot_mats_canon = R.from_rotvec(rot).as_matrix()
    rot_mats_posed = np.einsum('nij,njk->nik', w_tf_rot, rot_mats_canon)
    
    quats = R.from_matrix(rot_mats_posed).as_quat()
    rot_final = np.empty((N, 4), dtype=np.float32)
    rot_final[:, 0] = quats[:, 3]  # w
    rot_final[:, 1] = quats[:, 0]  # x
    rot_final[:, 2] = quats[:, 1]  # y
    rot_final[:, 3] = quats[:, 2]  # z
    
    vertex = np.empty(N, dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
    ])
    
    vertex['x'], vertex['y'], vertex['z'] = xyz_posed[:, 0], xyz_posed[:, 1], xyz_posed[:, 2]
    vertex['f_dc_0'], vertex['f_dc_1'], vertex['f_dc_2'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    vertex['red']   = np.clip(rgb[:, 0] * 255, 0, 255).astype(np.uint8)
    vertex['green'] = np.clip(rgb[:, 1] * 255, 0, 255).astype(np.uint8)
    vertex['blue']  = np.clip(rgb[:, 2] * 255, 0, 255).astype(np.uint8)
    vertex['opacity'] = sigma[:, 0]
    vertex['scale_0'], vertex['scale_1'], vertex['scale_2'] = radius[:, 0], radius[:, 1], radius[:, 2]
    vertex['rot_0'], vertex['rot_1'], vertex['rot_2'], vertex['rot_3'] = rot_final[:, 0], rot_final[:, 1], rot_final[:, 2], rot_final[:, 3]
    
    output_ply = os.path.join(OUTPUT_DIR, f"frame_{frame_idx:04d}.ply")
    el = PlyElement.describe(vertex, 'vertex')
    PlyData([el]).write(output_ply)
    
    if frame_idx % 50 == 0 or frame_idx == TOTAL_FRAMES - 1:
        print(f"{frame_idx + 1}/{TOTAL_FRAMES}] to {output_ply}")

print(f"Finieshed")