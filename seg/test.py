import os
import cv2
import numpy as np
import torch
import albumentations as albu
from albumentations.core.composition import Compose
import argparse
import RARA_2262_TC

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='model.pth')
    parser.add_argument('--input_image', type=str, required=True)
    parser.add_argument('--output_path', type=str, default='result.png')
    parser.add_argument('--device', type=str, default='cpu')
    return parser.parse_args()

def load_model(model_path, device):
    """加载模型并设置为train模式以获得稳定输出"""
    model = RARA_2262_TC.RARA_2262_TC()
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(cur_dir, model_path)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)

    model.train()
    
    return model

def preprocess_image(image_path):
    """按训练时方式预处理图像"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    transform = Compose([
        albu.Resize(224, 224),
        albu.Normalize(), 
    ])
    
    transformed = transform(image=img)['image']
    tensor = torch.from_numpy(transformed.transpose(2, 0, 1)).float().unsqueeze(0)
    
    return tensor, img.shape

def postprocess_output(output, original_shape):
    """按训练时方式后处理输出"""
    result = (output[0, 0] * 255).cpu().numpy()  
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    # 恢复原始尺寸
    original_h, original_w = original_shape[:2]
    if result.shape != (original_h, original_w):
        result = cv2.resize(result, (original_w, original_h))
    
    return result

def main():
    args = parse_args()
    
    # 获取脚本所在的目录
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    # 将输出路径与脚本目录结合，形成绝对路径
    output_filepath = os.path.join(cur_dir, args.output_path)

    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # 加载模型
    model = load_model(args.model_path, device)
    print(" Model loaded in TRAIN mode for stable BN behavior")
    
    # 预处理
    image_tensor, original_shape = preprocess_image(args.input_image)
    image_tensor = image_tensor.to(device)
    
    # 推理
    with torch.no_grad():
        output = model(image_tensor)
    
    print(f"Model output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # 后处理
    result = postprocess_output(output, original_shape)
    
    # 保存结果
    cv2.imwrite(output_filepath, result)
    
    # 结果统计
    print(f"   Result saved to: {output_filepath}")
    print(f"   Pixel range: [{result.min()}, {result.max()}]")

if __name__ == '__main__':
    main()