import argparse
import os
from glob import glob
import cv2
import numpy as np
import torch
from torchvision import transforms
import albumentations as albu
from albumentations.pytorch import ToTensorV2

from archs_resnet226T import resnet2262T as create_model

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', '-a', metavar='ARCH', default='resnet2262T',
                        help='model architecture')
    parser.add_argument('--img',  type=str, required=True,
                        help='测试图片路径')
    parser.add_argument('--input_channels', default=3, type=int,
                        help='input channels')
    parser.add_argument('--num_classes', default=5, type=int,
                        help='number of classes')
    parser.add_argument('--input_w', default=224, type=int,
                        help='image width for model input')
    parser.add_argument('--input_h', default=224, type=int,
                        help='image height for model input')
    parser.add_argument('--threshold', default=0.5, type=float, # 通常阈值设为0.5
                        help='threshold for binary segmentation (default: 0.5)')
    return parser.parse_args()

def inference_single_image(image_path, model, device, config):
    """
    单张图片推理函数
    Args:
        image_path (str): 输入图片路径
        model: 已加载权重的模型
        device (str): 使用的设备 ('cuda' or 'cpu')
        config (dict): 配置参数
    Returns:
        numpy.ndarray: 最终的二值化分割掩码 (0 或 255)
    """
    model.eval()

    # 1. 读取原始图片，并记录原始尺寸用于后续还原
    # 使用cv2读取的图片是BGR格式，(H, W, C)
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Error: Could not read image at {image_path}")
        return None

    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    original_h, original_w = original_image.shape[:2]

    # 2. 定义与训练时验证集完全相同的预处理流程
    transform = albu.Compose([
        albu.Resize(256, 256),
        albu.CenterCrop(224, 224),
        albu.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
        ])

    
    # 3. 应用预处理
    transformed = transform(image=original_image)
    image_tensor = transformed['image'].to(device)

    # 4. 增加批次维度 (Batch Dimension)
    image_tensor = image_tensor.unsqueeze(0)  # 从 (C, H, W) 变为 (1, C, H, W)

    # 5. 模型推理
    with torch.no_grad():
        logits = model(image_tensor) # shape: [1, num_classes]
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy() # [num_classes]
        pred_idx = int(probs.argmax())
        print("logits:", logits.cpu().numpy())
        print("probs:", probs, "sum=", probs.sum(), "pred_idx=", pred_idx)

    
    return pred_idx

def main():
    config = vars(parse_args())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 创建模型结构
    model = create_model(num_classes=config['num_classes']).to(device)

    # 加载训练好的模型权重
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(cur_dir, 'model.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"=> Loaded model weights from '{model_path}'")
    else:
        print(f"=> ERROR: No model weights found at '{model_path}'")
        return

    # 对单张测试图片进行推理
    test_image_path = config['img']
    output = inference_single_image(test_image_path, model, device, config)

    if output is not None:
        print(output)

if __name__ == '__main__':
    main()