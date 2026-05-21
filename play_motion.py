import open3d as o3d
import os
import time

PLY_DIR = "put_down_box_to_walk"

frame_files = sorted([f for f in os.listdir(PLY_DIR) if f.endswith('.ply')])
total_frames = len(frame_files)


vis = o3d.visualization.Visualizer()
vis.create_window(window_name="3DGS AMASS 動作播放器", width=1280, height=720)

first_frame_path = os.path.join(PLY_DIR, frame_files[0])
current_pcd = o3d.io.read_point_cloud(first_frame_path)
vis.add_geometry(current_pcd)

frame_idx = 0
is_looping = True

try:
    while True:
        frame_path = os.path.join(PLY_DIR, frame_files[frame_idx])
        
        next_pcd = o3d.io.read_point_cloud(frame_path)
        
        current_pcd.points = next_pcd.points
        current_pcd.colors = next_pcd.colors
        
        vis.update_geometry(current_pcd)
        vis.poll_events()
        vis.update_renderer()
        
        frame_idx += 1
        if frame_idx >= total_frames:
            if is_looping:
                frame_idx = 0
            else:
                break
                
        time.sleep(0.03)
        
        if not vis.poll_events():
            break

except Exception as e:
    print(f"播放中斷：{e}")

vis.destroy_window()
