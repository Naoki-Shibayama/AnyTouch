import os
# os.environ['CUDA_VISIBLE_DEVICES']='0,3'
import torch
from transformers import AutoConfig
from transformers.models.vit.configuration_vit import ViTConfig
from model.tactile_extractor import TactileExtractor
import random
import numpy as np
from robo_manip_baselines.common import DataKey, RmbData, find_rmb_files
from torchvision import transforms

import argparse
import copy

import util.misc as misc
    
def transform_image(images):
    image_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(size=(224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return image_transform(images)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--model', default='ultratouch',
                        help='')

    parser.add_argument("--use_sensor_token", action='store_true', help="")
    parser.add_argument("--use_same_patchemb", action='store_true', help="")
    parser.add_argument("--use_universal", action='store_true', help="")
    
    parser.add_argument('--dataset_path', required=True, type=str,
                        help='dataset_path')   
    parser.add_argument('--tactile_camera_names', type=str, nargs="+", default=["gelsight"], help="tactile rgb names")
    parser.add_argument('--overwrite', action='store_true')            
    parser.add_argument('--pooling', default='global',
                        help='cls, global')
    parser.add_argument("--load_from_clip", action='store_true', help="")
    parser.add_argument("--load_from_align", action='store_true', help="")
    parser.add_argument("--load_path", type=str, help="")

    parser.add_argument(
        "--seed", type=int, default=0, help="Default random seed."
    )


    return parser


def load_model_from_clip(ckpt, model):
    new_ckpt = {}
    for key,item in ckpt.items():
        if "vision_model" in key and 'position_ids' not in key:
            #new_ckpt[key] = item
            new_ckpt[key.replace("vision_model","touch_model")] = copy.deepcopy(item)
        
        if "visual_projection" in key:
            #new_ckpt[key] = item
            new_ckpt[key.replace("visual","touch")] = copy.deepcopy(item)
    
    for k,v in model.named_parameters():
        if k not in new_ckpt.keys():
            new_ckpt[k] = v
    
    model.load_state_dict(new_ckpt, strict=True)
    
    return model

def load_model_from_mae(ckpt, model, args):
    new_ckpt = {}
    for key,item in ckpt.items():
        if "touch_model" in key or "touch_projection" in key or "sensor_token" in key and "sensor_token_proj" not in key:
            new_ckpt[key] = copy.deepcopy(item)
        if args.use_same_patchemb:
            if "video_patch_embedding" in key:
                new_ckpt[key.replace("video_patch_embedding","touch_model.embeddings.patch_embedding")] = copy.deepcopy(item)
    
    for k,v in model.named_parameters():
        if k not in new_ckpt.keys():
            new_ckpt[k] = v
    
    model.load_state_dict(new_ckpt, strict=True)

    return model

def load_model_from_multi_clip(ckpt, model):
    new_ckpt = {}
    for key,item in ckpt.items():
        if "touch_model" in key or "touch_projection" in key or "sensor_token" in key and "sensor_token_proj" not in key:
            new_ckpt[key.replace('touch_mae_model.','')] = copy.deepcopy(item)
        if args.use_same_patchemb:
            if "video_patch_embedding" in key:
                new_key = key.replace('touch_mae_model.','')
                new_ckpt[new_key.replace("video_patch_embedding","touch_model.embeddings.patch_embedding")] = copy.deepcopy(item)
    
    for k,v in model.named_parameters():
        if k not in new_ckpt.keys():
            new_ckpt[k] = v
    
    model.load_state_dict(new_ckpt, strict=True)

    return model

def random_seed(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def main(args):
    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get all RMB Data
    all_rmbs = find_rmb_files(args.dataset_path)

    config = AutoConfig.from_pretrained('CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json')
    print(args)

    model = TactileExtractor(args, config, 1, False, 1)

    if args.load_from_clip:
        load_dir = 'CLIP-ViT-L-14-DataComp.XL-s13B-b90K/pytorch_model.bin'
        ckpt = torch.load(load_dir, map_location='cpu')
        model = load_model_from_clip(ckpt, model)

    elif args.load_from_align:
        load_dir = args.load_path
        ckpt = torch.load(load_dir, map_location='cpu')['model']
        model = load_model_from_multi_clip(ckpt, model)
    else:
        load_dir = args.load_path
        ckpt = torch.load(load_dir, map_location='cpu')['model']
        model = load_model_from_mae(ckpt, model, args)
    # torch.save(model.state_dict(), 'ultratouch_encoder.pth')
    # exit(0)
    print(load_dir)

    model.to(device)
    model.eval()

    for rmb in all_rmbs:
        with RmbData(rmb, mode="r+") as target_rmb:
            for tact_rgb_name in args.tactile_camera_names:
                tact_rgb_key = DataKey.get_rgb_image_key(tact_rgb_name)
                tact_emb_key = tact_rgb_name + "_embedding"
                if tact_emb_key in target_rmb.keys():
                    if args.overwrite:
                        del target_rmb.h5file[tact_emb_key]
                    else:
                        raise ValueError(
                            f"Pointcloud already exists: {rmb} (use --overwrite to replace)"
                        )
                images = target_rmb[tact_rgb_key][:]
                print(f"Add {tact_rgb_name} embeddings from rgb images")
                sensors = torch.zeros(len(images), dtype=torch.int)

                if args.use_universal:
                    sensors = torch.ones_like(sensors) * -1
                    sensors = sensors.int()
                # compute output
                with torch.amp.autocast("cuda"):
                    embs = []
                    for image, sensor in zip(images, sensors):
                        image = transform_image(image).to(device).reshape(1, 3, 224, 224)
                        output = model(image, sensor_type = sensor.reshape(1))
                        embs += output.cpu().tolist()
                target_rmb.h5file[tact_emb_key] = np.array(embs)
                


if __name__ == "__main__":
    parser = parse_args()
    args = parser.parse_args()
    main(args)
