import os, argparse
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

from models.Inception import Inception


def build_transform():
    """
    返回一个 torchvision 的标准变换：
        1. Resize 到 299×299
        2. 转为 Tensor，数值归一化到 [0,1]
        3. 按 ImageNet 统计量做 Normalize
    """
    return transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])


def load_single_image(path, tf):
    img = Image.open(path).convert('RGB')
    return tf(img)


def load_gallery(cache_path, device):
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f'gallery feature file "{cache_path}" not found')
    data    = np.load(cache_path, allow_pickle=True).item()
    feats   = torch.from_numpy(data['feat']).to(device)  
    pids    = data['pid']                                
    paths   = data.get('path', ['N/A'] * len(pids))       
    return feats, pids, paths

def get_normalized_black_tensor(device='cpu'):
    mean=torch.tensor([0.485, 0.456, 0.406])
    std =torch.tensor([0.229, 0.224, 0.225])
    # 计算归一化后的“零” (即 -mean/std)
    normalized_zero = -mean / std
    # 创建一个 (3, 299, 299) 的张量并填充这个值
    black_tensor = torch.zeros(3, 299, 299)
    black_tensor[0, :, :] = normalized_zero[0]
    black_tensor[1, :, :] = normalized_zero[1]
    black_tensor[2, :, :] = normalized_zero[2]
    return black_tensor.to(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query_img',  required=True, help='可见光图')
    parser.add_argument('--guang_img',  default=None,   help='光学图(可选)')
    parser.add_argument('--ckpt',       default='model.pth.tar')
    parser.add_argument('--gallery_npy',default='gallery_feat.npy')
    parser.add_argument('--gpu',        default='0')
    parser.add_argument('--topk',       type=int, default=11)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    cur_dir = os.path.dirname(os.path.abspath(__file__))
    feat_path = os.path.join(cur_dir, args.gallery_npy)
    # 检查 gallery 文件是否存在，如果不存在则进入演示模式
    if not os.path.exists(feat_path):
        print("DEMO_MODE")
        return  # 直接退出 main 函数

    # 1. 模型
    model = Inception(num_classes=123) 

    model_path = os.path.join(cur_dir, args.ckpt)

    ckpt  = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=False)
    model.eval().to(device)

    # 2. 预处理
    tf = build_transform()

    # 3. 提取 query 特征
    q_vis   = load_single_image(args.query_img,  tf)
    if args.guang_img:
        q_guang = load_single_image(args.guang_img, tf)
    else:
        # 确保占位符和 q_vis 在同一个设备上 (cpu or cuda)
        q_guang = get_normalized_black_tensor(device=q_vis.device)

    with torch.no_grad():
        q_feat = model(q_vis.unsqueeze(0).to(device),
                       q_guang.unsqueeze(0).to(device))   # (1, D)

    # 4. 读取 gallery 特征
    
    g_feats, g_pids, g_paths = load_gallery(feat_path, device)  # (N, D)   

    # 5. 计算距离并排序
    m, n = 1, g_feats.size(0)
    dist = torch.pow(q_feat,2).sum(1,keepdim=True).expand(m,n) + \
           torch.pow(g_feats,2).sum(1,keepdim=True).expand(n,m).t()
    dist.addmm_(q_feat, g_feats.t(), beta=1, alpha=-2)
    dist  = dist.squeeze(0).cpu().numpy()     # shape (N,)

    order = np.argsort(dist)                  # 从小到大
    topk  = order[1:args.topk]

    for rank, idx in enumerate(topk, 1):
        print(f'{g_paths[idx]}')


if __name__ == '__main__':
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True) 
    mp.freeze_support()
    main()