import os
import cv2
from pathlib import Path
import argparse

def extract_frames_from_video(video_path, output_dir, frame_prefix="frame", 
                              start_frame=1, sample_interval=1, max_frames=None):
    """
    从视频中提取帧并保存为图片
    
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        frame_prefix: 帧文件前缀
        start_frame: 起始帧编号
        sample_interval: 帧采样间隔
        max_frames: 最大提取帧数（None表示提取所有）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return 0
    
    frame_count = 0
    saved_count = 0
    frame_num = start_frame
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 检查是否达到最大帧数限制
        if max_frames and saved_count >= max_frames:
            break
            
        # 按采样间隔提取帧
        if frame_count % sample_interval == 0:
            # 生成帧文件名
            frame_filename = f"{frame_prefix}_{frame_num:03d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            
            # 保存帧
            cv2.imwrite(frame_path, frame)
            saved_count += 1
            frame_num += 1
        
        frame_count += 1
    
    cap.release()
    return saved_count

def convert_video_structure(input_dir, output_dir, camera_prefix="camera", 
                           frame_prefix="frame", sample_interval=1, max_frames_per_video=None):
    """
    将视频文件结构转换为帧序列结构
    
    Args:
        input_dir: 输入目录（gallery_videos/）
        output_dir: 输出目录（gallery_sequences/）
        camera_prefix: 相机目录前缀
        frame_prefix: 帧文件前缀
        sample_interval: 帧采样间隔
        max_frames_per_video: 每个视频最大提取帧数
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # 确保输入目录存在
    if not input_path.exists():
        print(f"输入目录不存在: {input_dir}")
        return
    
    # 创建输出目录
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有视频文件
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    video_files = [f for f in input_path.iterdir() 
                   if f.is_file() and f.suffix.lower() in video_extensions]
    
    if not video_files:
        print(f"在 {input_dir} 中没有找到视频文件")
        return
    
    print(f"找到 {len(video_files)} 个视频文件")
    print(f"输出目录: {output_dir}")
    
    # 处理每个视频文件
    camera_counter = 1
    for video_file in sorted(video_files):
        # 创建相机目录
        camera_dir_name = f"{camera_prefix}_{camera_counter:02d}"
        camera_dir = output_path / camera_dir_name
        camera_dir.mkdir(exist_ok=True)
        
        print(f"\n处理: {video_file.name}")
        print(f"  -> 保存到: {camera_dir}")
        
        # 提取帧
        frames_extracted = extract_frames_from_video(
            str(video_file),
            str(camera_dir),
            frame_prefix=frame_prefix,
            sample_interval=sample_interval,
            max_frames=max_frames_per_video
        )
        
        print(f"  -> 提取了 {frames_extracted} 帧")
        
        camera_counter += 1
    
    # 打印生成的目录结构
    print_tree_structure(output_dir)

def print_tree_structure(directory):
    """
    打印目录树结构
    """
    print(f"\n生成的目录结构:")
    print(f"{directory}/")
    
    dir_path = Path(directory)
    if not dir_path.exists():
        return
    
    # 获取所有子目录
    subdirs = sorted([d for d in dir_path.iterdir() if d.is_dir()])
    
    for i, subdir in enumerate(subdirs):
        # 打印目录连接线
        if i < len(subdirs) - 1:
            print("├──", subdir.name)
            prefix = "│   "
        else:
            print("└──", subdir.name)
            prefix = "    "
        
        # 获取目录中的图片文件
        image_files = sorted([f for f in subdir.iterdir() 
                            if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
        
        # 只显示前几个文件，然后用省略号表示更多
        max_show = 3
        for j, img_file in enumerate(image_files[:max_show]):
            if j < len(image_files) - 1 or len(image_files) <= max_show:
                print(prefix + "├──", img_file.name)
            else:
                print(prefix + "└──", img_file.name)
        
        # 如果文件太多，显示省略号
        if len(image_files) > max_show:
            print(prefix + "└── ...")

def main():
    parser = argparse.ArgumentParser(description='将视频文件结构转换为帧序列结构')
    parser.add_argument('--input', '-i', default='gallery_videos/', 
                        help='输入目录，包含视频文件 (默认: gallery_videos/)')
    parser.add_argument('--output', '-o', default='gallery_sequences/', 
                        help='输出目录 (默认: gallery_sequences/)')
    parser.add_argument('--camera-prefix', default='camera', 
                        help='相机目录前缀 (默认: camera)')
    parser.add_argument('--frame-prefix', default='frame', 
                        help='帧文件前缀 (默认: frame)')
    parser.add_argument('--sample-interval', '-s', type=int, default=1,
                        help='帧采样间隔 (默认: 1，提取每一帧)')
    parser.add_argument('--max-frames', '-m', type=int, default=None,
                        help='每个视频最大提取帧数 (默认: 无限制)')
    
    args = parser.parse_args()
    
    # 执行转换
    convert_video_structure(
        input_dir=args.input,
        output_dir=args.output,
        camera_prefix=args.camera_prefix,
        frame_prefix=args.frame_prefix,
        sample_interval=args.sample_interval,
        max_frames_per_video=args.max_frames
    )

if __name__ == "__main__":
    main()