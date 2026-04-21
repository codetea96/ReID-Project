import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
import os
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ================= 数据增强 =================
transform = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.Pad(10),
    transforms.RandomCrop((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ================= 模型 =================
class PCB_ReID(nn.Module):
    def __init__(self, num_classes, parts=6):
        super().__init__()

        self.parts = parts

        resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.pool = nn.AdaptiveAvgPool2d((parts, 1))

        # ✅ 每个part一个BN
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(2048) for _ in range(parts)
        ])

        # ✅ 每个part一个分类器
        self.classifiers = nn.ModuleList([
            nn.Linear(2048, num_classes) for _ in range(parts)
        ])

    def forward(self, x):
        feat_map = self.backbone(x)      # (B,2048,H,W)
        pooled = self.pool(feat_map)     # (B,2048,P,1)

        part_feats = []
        logits_list = []

        for i in range(self.parts):
            f = pooled[:, :, i, 0]       # (B,2048)

            f = self.bns[i](f)           # ⭐ 每个part独立BN

            logits = self.classifiers[i](f)

            part_feats.append(f)
            logits_list.append(logits)

        # 拼接用于triplet
        feat = torch.cat(part_feats, dim=1)
        feat = F.normalize(feat, dim=1)

        return feat, logits_list

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c = x.size()
        y = self.fc(x)
        return x * y

# ================= Triplet Dataset =================
class TripletMarket1501Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.imgs = [img for img in os.listdir(data_dir) if img.endswith('.jpg')]

        self.pid_to_imgs = {}
        for img in self.imgs:
            pid = img.split('_')[0]
            self.pid_to_imgs.setdefault(pid, []).append(img)

        self.pids = list(self.pid_to_imgs.keys())
        self.pid2label = {pid: idx for idx, pid in enumerate(self.pids)}

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        anchor_img = self.imgs[idx]
        anchor_pid = anchor_img.split('_')[0]

        positive_img = np.random.choice(self.pid_to_imgs[anchor_pid])
        negative_pid = np.random.choice([p for p in self.pids if p != anchor_pid])
        negative_img = np.random.choice(self.pid_to_imgs[negative_pid])

        def load(img_name):
            img = Image.open(os.path.join(self.data_dir, img_name)).convert('RGB')
            return self.transform(img)

        label = self.pid2label[anchor_pid]

        return load(anchor_img), load(positive_img), load(negative_img), label


# ================= 普通Dataset =================
class Market1501Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.imgs = [img for img in os.listdir(data_dir) if img.endswith('.jpg')]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img = Image.open(os.path.join(self.data_dir, img_name)).convert('RGB')
        return self.transform(img), img_name


# ================= Loss =================
class TripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos = (anchor - positive).pow(2).sum(1)
        neg = (anchor - negative).pow(2).sum(1)
        return torch.mean(torch.clamp(pos - neg + self.margin, min=0))


# ================= Feature Extraction =================
def extract_feature(model, dataloader):
    model.eval()
    features, names = [], []

    with torch.no_grad():
        for imgs, n in dataloader:
            imgs = imgs.to(device)

            feat, _ = model(imgs)

            imgs_flip = torch.flip(imgs, dims=[3])
            feat_flip, _ = model(imgs_flip)

            feat = F.normalize(feat + feat_flip, dim=1)

            features.append(feat.cpu())
            names.extend(n)

    return torch.cat(features).numpy(), names


# ================= 训练 =================
data_root = '/media/SSDPA/yanmiao/ultralytics-main/Market-1501-v15.09.15'

train_dir = os.path.join(data_root, 'bounding_box_train')
train_dataset = TripletMarket1501Dataset(train_dir, transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

num_classes = len(train_dataset.pids)
model = PCB_ReID(num_classes, parts=6).to(device)

# ===== 加载已有模型 =====
model_path = '/media/SSDPA/yanmiao/ultralytics-main/reid_model2.pt'

if os.path.exists(model_path):
    print("加载已有模型继续训练...")
    model.load_state_dict(torch.load(model_path, map_location=device))

optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
triplet_loss = TripletLoss()
ce_loss = nn.CrossEntropyLoss()

num_epochs = 30

for epoch in range(num_epochs):
    model.train()
    total_loss = 0

    for a, p, n, label in train_loader:
        a, p, n = a.to(device), p.to(device), n.to(device)
        label = label.to(device)

        feat_a, logits_a = model(a)
        feat_p, _ = model(p)
        feat_n, _ = model(n)

        # Triplet Loss
        loss_t = triplet_loss(feat_a, feat_p, feat_n)

        # PCB ID Loss（每个part都算）
        loss_id = 0
        for logits in logits_a:
            loss_id += ce_loss(logits, label)

        loss = loss_t + loss_id

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f'Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader):.4f}')


# ================= 测试 =================
query_loader = DataLoader(
    Market1501Dataset(os.path.join(data_root, 'query'), transform),
    batch_size=32, shuffle=False
)

gallery_loader = DataLoader(
    Market1501Dataset(os.path.join(data_root, 'bounding_box_test'), transform),
    batch_size=32, shuffle=False
)

q_feat, q_names = extract_feature(model, query_loader)
g_feat, g_names = extract_feature(model, gallery_loader)

dist = cdist(q_feat, g_feat, metric='cosine')


def get_pid(name): return name.split('_')[0]


q_pids = [get_pid(n) for n in q_names]
g_pids = [get_pid(n) for n in g_names]

top1, aps = 0, []

for i in range(len(q_feat)):
    idx = np.argsort(dist[i])
    correct = 0
    prec = []

    for j, k in enumerate(idx):
        if g_pids[k] == q_pids[i]:
            if j == 0:
                top1 += 1
            correct += 1
            prec.append(correct/(j+1))

    aps.append(np.mean(prec) if prec else 0)

print(f'Rank-1: {top1/len(q_feat):.4f}, mAP: {np.mean(aps):.4f}')


# ================= 可视化 =================
fig, axes = plt.subplots(3, 11, figsize=(22, 6))

for i in range(3):
    q_img = Image.open(os.path.join(query_loader.dataset.data_dir, q_names[i])).convert('RGB')
    axes[i, 0].imshow(q_img)
    axes[i, 0].set_title(f'Query\nPID:{q_pids[i]}')
    axes[i, 0].axis('off')

    idx = np.argsort(dist[i])[:10]

    for j, k in enumerate(idx):
        g_img = Image.open(os.path.join(gallery_loader.dataset.data_dir, g_names[k])).convert('RGB')
        axes[i, j+1].imshow(g_img)

        match = (g_pids[k] == q_pids[i])
        color = 'green' if match else 'red'

        axes[i, j+1].set_title(f'{g_pids[k]}\n{dist[i][k]:.2f}', fontsize=7, color=color)
        axes[i, j+1].axis('off')

        for spine in axes[i, j+1].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)

plt.suptitle('ReID Results: Query vs Top-10 Gallery Matches')
plt.tight_layout()
plt.savefig('reid_results3.png', dpi=150)
plt.show()


# ================= 保存模型 =================
torch.save(model.state_dict(), 'reid_model3.pt')
print("模型已保存！")