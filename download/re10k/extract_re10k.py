import os
import json
import cv2
from pytube import YouTube

def extract_scene(file_path):
    trajectory_metadata = {"frames": []}
    with open(file_path, 'r') as f:
        url = f.readline().strip()
        for i, line in enumerate(f):
            values = line.split()
            timestamp = int(values[0])
            cam_intr = [float(x) for x in values[1:7]]
            cam_extr = [float(y) for y in values[7:]]

            #print(len(cam_intr))
            #print(len(cam_extr))
            #print(len(values))

            fx, fy, cx, cy = cam_intr[:4]

            w2c = [
            cam_extr[0:4],
            cam_extr[4:8],
            cam_extr[8:12],
            [0.0, 0.0, 0.0, 1.0],
            ]

            view = {"timestamp": timestamp,"frame_idx": i, "fxfycxcy": [fx, fy, cx, cy], "w2c": w2c}

            trajectory_metadata["frames"].append(view)

    return url, trajectory_metadata

def extract_frames_from_metadata(video_path, trajectory_metadata, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    for frame in trajectory_metadata["frames"]:
        timestamp = frame["timestamp"]
        frame_idx = frame["frame_idx"]

        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp / 1000)

        ret, img = cap.read()

        if ret:
            cv2.imwrite(
                os.path.join(output_dir, f"frame_{frame_idx:05d}.png"),
                img
            )

    cap.release()
    


if __name__ == "__main__":
    #file_path = "/workspace/data/RealEstate10K/test/1a7d164646410568.txt"
    file_path = "/workspace/data/RealEstate10K/test/01e18dbbf22ff263.txt"
    url, trajectory_metadata = extract_scene(file_path)
    print(url)
    
    new_name = "test-re10k-scene4.json"
    with open(new_name, 'w') as json_file:
        json.dump(trajectory_metadata, json_file, indent=4, ensure_ascii=False)

    video_path = "/workspace/data/RealEstate10K/test/videos/test_scene_re10k_3.mp4"
    extract_frames_from_metadata(video_path, trajectory_metadata, output_dir="test-re10k-scene4")




