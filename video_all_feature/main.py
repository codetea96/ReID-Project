#!/usr/bin/env python3
"""
OSNet增强版行人重识别系统
包含：多查询融合 + 局部特征 + 重排序
"""

import os
import sys
import time
import numpy as np
import glob
from tqdm import tqdm
import torch
import torch.nn.functional as F

# 导入配置
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config_osnet import config


class EnhancedOSNetSystem:
    """增强的OSNet系统"""

    def __init__(self):
        # 安装依赖
        self.install_dependencies()

        # 初始化组件
        self.extractor = self.create_enhanced_extractor()
        self.reranker = RerankingEnhancer()
        self.use_local_features = True
        self.use_reranking = True

        print(" 增强系统初始化完成")
        print(f"   使用局部特征: {self.use_local_features}")
        print(f"   使用重排序: {self.use_reranking}")

    def install_dependencies(self):
        """安装依赖"""
        print("=" * 60)
        print("安装增强系统依赖...")

        packages = [
            ("torch", "torch torchvision --index-url https://download.pytorch.org/whl/cpu"),
            ("torchreid", "torchreid"),
            ("numpy", "numpy"),
            ("PIL", "pillow"),
            ("matplotlib", "matplotlib"),
            ("tqdm", "tqdm"),
            ("scipy", "scipy"),
            ("sklearn", "scikit-learn")
        ]

        for package, install_cmd in packages:
            try:
                if package == "PIL":
                    from PIL import Image
                else:
                    __import__(package)
                print(f"  ✓ {package}")
            except ImportError:
                print(f"  ✗ {package} (正在安装...)")
                os.system(f"pip install {install_cmd}")

        print("-" * 60)

    def create_enhanced_extractor(self):
        """创建增强的特征提取器"""

        class EnhancedOSNetExtractor:
            def __init__(self):
                import torchreid
                import torch.nn as nn

                self.device = torch.device(config.DEVICE)

                # 加载OSNet
                model_path = os.path.join(config.PATHS['models'], "osnet_x1_0.pth")

                if os.path.exists(model_path):
                    self.model = torchreid.models.build_model(
                        name=config.MODEL_NAME,
                        num_classes=1000,
                        pretrained=False
                    )
                    state_dict = torch.load(model_path, map_location=self.device)
                    self.model.load_state_dict(state_dict)
                else:
                    self.model = torchreid.models.build_model(
                        name=config.MODEL_NAME,
                        num_classes=1000,
                        pretrained=True
                    )

                # 移除分类头
                if hasattr(self.model, 'classifier'):
                    self.model.classifier = nn.Identity()

                self.model.to(self.device)
                self.model.eval()

                # 预处理
                import torchvision.transforms as transforms
                self.transform = transforms.Compose([
                    transforms.Resize((256, 128)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                ])

                print(f" 增强提取器创建完成")

            def extract_global_features(self, image_path):
                """提取全局特征"""
                from PIL import Image

                try:
                    img = Image.open(image_path).convert('RGB')
                    img_tensor = self.transform(img).unsqueeze(0).to(self.device)

                    with torch.no_grad():
                        features = self.model(img_tensor)
                        features = F.normalize(features, p=2, dim=1)

                    return features.cpu().numpy().flatten()
                except Exception as e:
                    print(f"特征提取失败 {image_path}: {e}")
                    return None

            def extract_local_features(self, image_path, num_parts=6):
                """提取局部特征"""
                from PIL import Image

                try:
                    img = Image.open(image_path).convert('RGB')
                    height = img.height
                    part_height = height // num_parts

                    local_feats = []

                    for i in range(num_parts):
                        top = i * part_height
                        bottom = (i + 1) * part_height if i < num_parts - 1 else height

                        crop_img = img.crop((0, top, img.width, bottom))
                        crop_tensor = self.transform(crop_img).unsqueeze(0).to(self.device)

                        with torch.no_grad():
                            feat = self.model(crop_tensor)
                            feat = F.normalize(feat, p=2, dim=1)
                            local_feats.append(feat.cpu().numpy().flatten())

                    # 拼接所有局部特征
                    combined = np.concatenate(local_feats, axis=0)
                    return combined

                except Exception as e:
                    print(f"局部特征提取失败 {image_path}: {e}")
                    return None

        return EnhancedOSNetExtractor()

    def extract_features_enhanced(self, image_paths, use_local=True):
        """增强特征提取"""
        print(f"提取特征 ({len(image_paths)} 张图片)...")

        global_features = []
        local_features = []
        valid_paths = []

        for img_path in tqdm(image_paths, desc="提取特征"):
            try:
                # 全局特征
                global_feat = self.extractor.extract_global_features(img_path)
                if global_feat is None:
                    continue

                # 局部特征
                local_feat = None
                if use_local:
                    local_feat = self.extractor.extract_local_features(img_path)

                global_features.append(global_feat)
                if local_feat is not None:
                    local_features.append(local_feat)
                valid_paths.append(img_path)

            except Exception as e:
                print(f"处理失败 {os.path.basename(img_path)}: {e}")
                # 添加零向量保持对齐
                global_features.append(np.zeros(512, dtype=np.float32))
                if use_local:
                    local_features.append(np.zeros(512 * 6, dtype=np.float32))
                valid_paths.append(img_path)

        result = {
            'global': np.array(global_features) if global_features else np.array([]),
            'paths': valid_paths
        }

        if use_local and local_features:
            result['local'] = np.array(local_features)

        return result

    def compute_enhanced_similarity(self, query_feats, gallery_feats):
        """计算增强相似度"""
        if self.use_local_features and 'local' in query_feats and 'local' in gallery_feats:
            # 使用局部特征计算相似度
            return self.compute_local_similarity(
                query_feats['local'], gallery_feats['local']
            )
        else:
            # 使用全局特征
            return self.compute_global_similarity(
                query_feats['global'], gallery_feats['global']
            )

    def compute_global_similarity(self, query_global, gallery_global):
        """计算全局相似度"""
        # 归一化
        query_norm = query_global / (np.linalg.norm(query_global, axis=1, keepdims=True) + 1e-8)
        gallery_norm = gallery_global / (np.linalg.norm(gallery_global, axis=1, keepdims=True) + 1e-8)

        # 余弦相似度
        similarity = np.dot(query_norm, gallery_norm.T)

        if self.use_reranking and similarity.shape[1] > 10:
            # 转换为距离
            distance = 1 - similarity

            # 重排序
            reranked_dist = self.reranker.k_reciprocal_rerank(
                query_global, gallery_global, distance
            )

            # 转回相似度
            reranked_sim = 1 - reranked_dist

            # 融合
            final_sim = 0.7 * reranked_sim + 0.3 * similarity
            return final_sim

        return similarity

    def compute_local_similarity(self, query_local, gallery_local):
        """计算局部相似度"""
        num_parts = 6
        part_dim = query_local.shape[1] // num_parts

        similarities = []
        weights = [0.8, 1.0, 1.2, 1.2, 1.0, 0.8]  # 中间部分权重更高

        for i in range(num_parts):
            q_part = query_local[:, i * part_dim:(i + 1) * part_dim]
            g_part = gallery_local[:, i * part_dim:(i + 1) * part_dim]

            # 归一化
            q_norm = q_part / (np.linalg.norm(q_part, axis=1, keepdims=True) + 1e-8)
            g_norm = g_part / (np.linalg.norm(g_part, axis=1, keepdims=True) + 1e-8)

            part_sim = np.dot(q_norm, g_norm.T)
            similarities.append(part_sim * weights[i])

        # 加权平均
        total_weight = sum(weights)
        similarity = np.sum(similarities, axis=0) / total_weight

        return similarity

    def filter_matches(self, matches, min_similarity=0.7, max_matches=50):
        """过滤匹配结果"""
        filtered = []

        for match in matches:
            if match['similarity'] >= min_similarity:
                filtered.append(match)

        # 按相似度排序
        filtered.sort(key=lambda x: x['similarity'], reverse=True)

        return filtered[:max_matches]

class RerankingEnhancer:
    """重排序增强器"""

    def __init__(self, k1=20, k2=6, lambda_value=0.3):
        self.k1 = k1
        self.k2 = k2
        self.lambda_value = lambda_value

    def k_reciprocal_rerank(self, query_feats, gallery_feats, original_dist):
        """k-reciprocal重排序"""
        from scipy.spatial.distance import cdist

        query_num = query_feats.shape[0]
        gallery_num = gallery_feats.shape[0]

        # 初始排序
        initial_rank = np.argsort(original_dist, axis=1)

        V = np.zeros_like(original_dist, dtype=np.float32)

        for i in range(query_num):
            # k-reciprocal邻居
            forward_k_neigh_index = initial_rank[i, :self.k1 + 1]
            backward_k_neigh_index = initial_rank[forward_k_neigh_index, :self.k1 + 1]
            fi = np.where(backward_k_neigh_index == i)[0]
            k_reciprocal_index = forward_k_neigh_index[fi]
            k_reciprocal_expansion_index = k_reciprocal_index

            for j in range(len(k_reciprocal_index)):
                candidate = k_reciprocal_index[j]
                candidate_k_neigh_index = initial_rank[candidate, :int(np.around(self.k1 / 2.)) + 1]
                if len(np.intersect1d(candidate_k_neigh_index, k_reciprocal_index)) > 2 / 3 * len(
                        candidate_k_neigh_index):
                    k_reciprocal_expansion_index = np.append(k_reciprocal_expansion_index, candidate_k_neigh_index)

            k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
            weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
            V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

        # 查询扩展
        if self.k2 != 1:
            V_qe = np.zeros_like(V, dtype=np.float32)
            for i in range(query_num):
                V_qe[i, :] = np.mean(V[initial_rank[i, :self.k2], :], axis=0)
            V = V_qe

        # 计算Jaccard距离
        invIndex = []
        for i in range(gallery_num):
            invIndex.append(np.where(V[:, i] != 0)[0])

        jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)

        for i in range(query_num):
            temp_min = np.zeros(shape=[1, gallery_num], dtype=np.float32)
            indNonZero = np.where(V[i, :] != 0)[0]
            indImages = [invIndex[ind] for ind in indNonZero]

            for j in range(len(indNonZero)):
                temp_min[0, indImages[j]] = temp_min[0, indImages[j]] + np.minimum(
                    V[i, indNonZero[j]], V[indImages[j], indNonZero[j]])

            jaccard_dist[i] = 1 - temp_min / (2 - temp_min)

        # 组合距离
        final_dist = jaccard_dist * (1 - self.lambda_value) + original_dist * self.lambda_value

        return final_dist


def main():
    print("=" * 70)
    print("OSNet增强版行人重识别系统")
    print("包含：局部特征 + 重排序 + 多特征融合")
    print("=" * 70)

    start_time = time.time()

    # 1. 初始化增强系统
    print("\n 初始化增强系统...")
    system = EnhancedOSNetSystem()

    # 2. 查找图片
    print("\n 查找图片...")

    def find_images(directory):
        if not os.path.exists(directory):
            return []

        images = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            images.extend(glob.glob(os.path.join(directory, f"*{ext}")))
            images.extend(glob.glob(os.path.join(directory, f"**/*{ext}"), recursive=True))

        # 去重
        unique_images = []
        seen = set()
        for img in images:
            real_path = os.path.realpath(img)
            if real_path not in seen:
                seen.add(real_path)
                unique_images.append(real_path)

        return sorted(unique_images)

    query_images = find_images(config.PATHS['query_persons'])
    gallery_images = find_images(config.PATHS['gallery_persons'])

    if not query_images:
        print(f" 没有查询图片")
        return

    if not gallery_images:
        print(f" 没有图库图片")
        return

    print(f" 查询图片: {len(query_images)} 张")
    print(f" 图库图片: {len(gallery_images)} 张")

    # 3. 提取特征
    print(f"\n 提取查询特征...")
    query_start = time.time()
    query_features = system.extract_features_enhanced(query_images, use_local=system.use_local_features)


    print(f"\n 提取图库特征...")
    gallery_start = time.time()
    gallery_features = system.extract_features_enhanced(gallery_images, use_local=system.use_local_features)


    if len(query_features['paths']) == 0 or len(gallery_features['paths']) == 0:
        print(" 特征提取失败")
        return

    # 4. 计算相似度
    print(f"\n 计算相似度...")
    similarity_matrix = system.compute_enhanced_similarity(query_features, gallery_features)


    # 5. 查找匹配
    matches = []
    for i in range(len(query_features['paths'])):
        for j in range(len(gallery_features['paths'])):
            sim = similarity_matrix[i, j]
            matches.append({
                'query_idx': i,
                'gallery_idx': j,
                'similarity': float(sim),
                'query_path': query_features['paths'][i],
                'gallery_path': gallery_features['paths'][j]
            })

    # 6. 过滤结果
    filtered_matches = system.filter_matches(matches, config.SIMILARITY_THRESHOLD, 50)

    mc=[]
    a=[]
    # 8. 输出结果
    if filtered_matches:

        for idx, match in enumerate(filtered_matches):
            sim = match['similarity']
            a.append(match['gallery_path'])
            query_name = os.path.basename(match['query_path'])
            gallery_name = os.path.basename(match['gallery_path'])
            mc.append(gallery_name)
            print(f"{idx + 1:3d}.  相似度: {sim:.4f}")
            print(f"     查询: {query_name}")
            print(f"     匹配: {gallery_name}")

    def sort_frames(frames):
        # 去重
        unique_frames = list(set(frames))
        # 排序：提取数字部分进行排序
        return sorted(unique_frames, key=lambda x: int(x.split('_')[1].split('.')[0]))

    c=list(set(a))
    # 方法1: 使用字典存储分类结果
    result = {}

    for path in c:
        # 分割路径
        parts = path.split('\\')
        # 找到camera部分
        for part in parts:
            if part.startswith('camera'):
                camera = part
                break

        # 提取frame编号
        filename = parts[-1]  # 获取文件名
        frame = filename.split('.')[0]  # 去掉扩展名
        frame_num = frame.replace('frame_', '')  # 提取纯数字部分

        # 添加到对应camera的列表中
        if camera not in result:
            result[camera] = []
        result[camera].append(frame_num)
    print('-' * 70)
    # 输出结果
    sorted_mc = sort_frames(mc)
    print("查找到匹配：{}个:".format(len(sorted_mc)))
    for camera, frames in sorted(result.items()):
        frames_sorted = sorted(frames, key=int)  # 按数字排序
        print(f"{camera}: {frames_sorted}")
    # 9. 性能统计

    print(f"\n{'=' * 70}")
    print(" 处理完成!")
    print('=' * 70)


if __name__ == "__main__":
    main()