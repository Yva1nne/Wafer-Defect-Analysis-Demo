#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
根据 models.py 和 text_train.py 写的推理脚本：
    python test.py --img ./example.jpg \
                   --model ./results\ data/BEST_checkpoint_defect_1_cap_per_img_5_min_word_freq.pth.tar \
                   --word_map ./results\ data/WORDMAP_defect_1_cap_per_img_5_min_word_freq.json
"""
import json
import os
import argparse
from tkinter import W
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 图像预处理与反标准化
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

preprocess = transforms.Compose([
    transforms.Resize((256, 256)),     # 与创建 hdf5 时保持一致即可，尺寸不是关键
    transforms.ToTensor(),
    normalize
])


# 生成描述（贪婪搜索）
def caption_image_greedy(encoder, decoder, image_tensor, word_map, max_len=50):
    """
    image_tensor : (1, 3, H, W)
    return: 生成的单词 list
    """
    encoder.eval()
    decoder.eval()

    # ---- Encode ----
    with torch.no_grad():
        encoder_out, _ = encoder(image_tensor)          # (1, enc_size, enc_size, encoder_dim)

    # ---- Flatten ----
    enc_image_size  = encoder_out.size(1)
    encoder_dim     = encoder_out.size(-1)
    encoder_out = encoder_out.view(1, -1, encoder_dim)  # (1, num_pixels, encoder_dim)

    # ---- 初始化 hidden / cell ----
    h, c = decoder.init_hidden_state(encoder_out)

    # <start> token
    vocab_size = len(word_map)
    rev_word_map = {v: k for k, v in word_map.items()}
    start_idx = word_map['<start>']
    end_idx   = word_map['<end>']

    word_idx = torch.LongTensor([start_idx]).to(device)
    embeddings = decoder.embedding(word_idx)            # (1, embed_dim)

    seq = []

    for _ in range(max_len):

        # attention
        awe, _ = decoder.attention1(encoder_out, h)      # (1, attention_dim)
        gate = decoder.sigmoid(decoder.f_beta(h))
        awe  = gate * awe

        # GRUCell
        h = decoder.decode_step(torch.cat([embeddings, awe], dim=1), h)  # (1, decoder_dim)

        # 预测下一个词
        scores = decoder.fc(h)                           # (1, vocab_size)
        _, next_word_idx = torch.max(scores, dim=1)      # (1,)

        next_idx = next_word_idx.item()
        if next_idx == end_idx:
            break

        seq.append(rev_word_map[next_idx])

        # 准备下一步
        embeddings = decoder.embedding(next_word_idx)

    return seq

def main(args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    wordmap_path = os.path.join(script_dir, args.word_map)

    with open(wordmap_path, 'r', encoding='utf-8') as f:
        word_map = json.load(f)

    print('Loading model:', args.model)
    model_path = os.path.join(script_dir, args.model)
    model = torch.load(model_path, map_location=device, weights_only=False)
    decoder = model['decoder']
    encoder = model['encoder']
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    encoder.eval()
    decoder.eval()

    if not os.path.isfile(args.img):
        raise FileNotFoundError(args.img)
    img = Image.open(args.img).convert('RGB')
    image_tensor = preprocess(img).unsqueeze(0).to(device)   # shape (1,3,H,W)

    words = caption_image_greedy(encoder, decoder, image_tensor, word_map,
                                 max_len=args.max_len)

    sentence = ' '.join(words)
    print('\nGenerated Caption:')
    print(sentence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img',  type=str, required=True,
                        help='测试图片路径')
    parser.add_argument('--model', type=str, default='text_model.pth.tar',
                        help='训练阶段保存的 BEST_checkpoint 路径')
    parser.add_argument('--word_map',  type=str, default='wordmap.json',
                        help='WORDMAP_xxx.json 路径')
    parser.add_argument('--max_len', type=int, default=50,
                        help='生成序列的最大长度')
    args = parser.parse_args()
    main(args)
