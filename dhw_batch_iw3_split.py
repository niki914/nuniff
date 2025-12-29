import os
from os import path
import argparse
from iw3.utils import create_parser, set_state_args, process_images, process_video
from nunif.utils.ui import list_subdir
from nunif.utils.image_loader import ImageLoader
from nunif.utils import video as VU
from iw3.utils import resolve_mapper_name, create_stereo_model
from nunif.models.data_parallel import DeviceSwitchInference
from nunif.initializer import gc_collect

def main():
    # 将 required_true 设置为 False，这样就不需要在命令行传入参数了
    parser = create_parser(required_true=False)
    args = parser.parse_args()

    # 硬编码路径 - 请在这里修改为你想要的路径
    args.input = "/Users/bytedance/Library/CloudStorage/MacDroid-realmeRMX38501/storage/emulated/0/DCIM/MyAlbums/gg"
    args.output = "/Users/bytedance/Library/CloudStorage/MacDroid-realmeRMX38501/storage/emulated/0/DCIM/MyAlbums/3d"
    
    # 如果你也想硬编码其他参数，可以在这里设置，例如:
    # args.gpu = [0]
    # args.method = "row_flow"

    if args.input is None or args.output is None:
        print("Error: Please set args.input and args.output in the code.")
        return

    # Initialize models
    args = set_state_args(args)
    depth_model = args.state["depth_model"]
    
    if args.update:
        depth_model.force_update()

    if not depth_model.loaded():
        depth_model.load(gpu=args.gpu, resolution=args.resolution)

    is_metric = depth_model.is_metric()
    args.mapper = resolve_mapper_name(mapper=args.mapper, foreground_scale=args.foreground_scale,
                                      metric_depth=is_metric,
                                      mapper_type=args.mapper_type)

    side_model = create_stereo_model(
        args.method,
        divergence=args.divergence * (2.0 if args.synthetic_view in {"right", "left"} else 1.0),
        device_id=args.gpu[0],
        inpaint_model=args.inpaint_model,
    )
    if side_model is not None and len(args.gpu) > 1 and args.method not in {"forward_inpaint", "mlbw_l2_inpaint"}:
        side_model = DeviceSwitchInference(side_model, device_ids=args.gpu)

    # Output directories
    image_output_root = args.output
    video_output_root = path.join(args.output, "videos")

    # Processing loop
    process_dir(args.input, args.input, image_output_root, video_output_root, args, depth_model, side_model)
    
    if args.recursive:
        subdirs = list_subdir(args.input, include_root=False, excludes=args.output)
        for input_dir in subdirs:
            process_dir(input_dir, args.input, image_output_root, video_output_root, args, depth_model, side_model)

def process_dir(input_dir, input_root, image_output_root, video_output_root, args, depth_model, side_model):
    rel_path = path.relpath(input_dir, start=input_root)
    if rel_path == ".":
        rel_path = ""
        
    current_image_output = path.join(image_output_root, rel_path)
    current_video_output = path.join(video_output_root, rel_path)

    # Process Images
    if depth_model.is_image_supported():
        image_files = ImageLoader.listdir(input_dir)
        if image_files:
            print(f"Processing images in {input_dir} -> {current_image_output}")
            process_images(image_files, current_image_output, args, depth_model, side_model,
                           title=f"Images {rel_path}")
            gc_collect()

    # Process Videos
    if depth_model.is_video_supported():
        videos = VU.list_videos(input_dir)
        if videos:
            print(f"Processing videos in {input_dir} -> {current_video_output}")
            if not path.exists(current_video_output):
                os.makedirs(current_video_output, exist_ok=True)
                
            for video_file in videos:
                if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                    return
                process_video(video_file, current_video_output, args, depth_model, side_model)
                gc_collect()

if __name__ == "__main__":
    main()
