from videos2frames import convert_video_structure
if __name__ == '__main__':
    convert_video_structure(
        input_dir="data/gallery_videos/",  # 输入目录
        output_dir="data/gallery_persons/",  # 输出目录
        sample_interval=1,  # 提取每一帧
        max_frames_per_video=1000  # 每个视频最多提取1000帧
    )