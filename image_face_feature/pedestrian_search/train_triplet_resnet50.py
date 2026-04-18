import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
import os
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class TripletMarket1501Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.imgs = [img for img in os.listdir(data_dir) if img.endswith('.jpg')]
        self.pid_to_imgs = {}
        for img in self.imgs:
            pid = img.split('_')[0]
            if pid not in self.pid_to_imgs:
                self.pid_to_imgs[pid] = []
            self.pid_to_imgs[pid].append(img)
        self.pids = list(self.pid_to_imgs.keys())

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        anchor_img = self.imgs[idx]
        anchor_pid = anchor_img.split('_')[0]
        positive_img = np.random.choice(self.pid_to_imgs[anchor_pid])
        negative_pid = np.random.choice([p for p in self.pids if p != anchor_pid])
        negative_img = np.random.choice(self.pid_to_imgs[negative_pid])

        anchor_path = os.path.join(self.data_dir, anchor_img)
        positive_path = os.path.join(self.data_dir, positive_img)
        negative_path = os.path.join(self.data_dir, negative_img)

        anchor = Image.open(anchor_path).convert('RGB')
        positive = Image.open(positive_path).convert('RGB')
        negative = Image.open(negative_path).convert('RGB')

        if self.transform:
            anchor = self.transform(anchor)
            positive = self.transform(positive)
            negative = self.transform(negative)

        return anchor, positive, negative


class Market1501Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.imgs = [img for img in os.listdir(data_dir) if img.endswith('.jpg')]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, self.imgs[idx])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.imgs[idx]


def extract_feature(model, dataloader):
    model.eval()
    features = []
    img_names = []
    with torch.no_grad():
        for imgs, names in dataloader:
            imgs = imgs.to(device)
            feats = model(imgs)
            feats = nn.functional.normalize(feats, dim=1)
            features.append(feats.cpu())
            img_names.extend(names)
    features = torch.cat(features, dim=0)
    return features.numpy(), img_names


class TripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = torch.sum((anchor - positive) ** 2, dim=1)
        neg_dist = torch.sum((anchor - negative) ** 2, dim=1)
        loss = torch.mean(torch.clamp(pos_dist - neg_dist + self.margin, min=0))
        return loss


resnet = models.resnet50(pretrained=True)
resnet.fc = nn.Linear(resnet.fc.in_features, 512)
resnet = resnet.to(device)

optimizer = torch.optim.Adam(resnet.parameters(), lr=0.0001)
triplet_loss = TripletLoss(margin=0.3)

data_root = 'Market-1501-v15.09.15'
train_dir = os.path.join(data_root, 'bounding_box_train')
train_dataset = TripletMarket1501Dataset(train_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

num_epochs = 5
for epoch in range(num_epochs):
    resnet.train()
    total_loss = 0
    for anchor, positive, negative in train_loader:
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)

        anchor_feat = resnet(anchor)
        positive_feat = resnet(positive)
        negative_feat = resnet(negative)

        loss = triplet_loss(anchor_feat, positive_feat, negative_feat)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}')

query_dir = os.path.join(data_root, 'query')
gallery_dir = os.path.join(data_root, 'bounding_box_test')

query_dataset = Market1501Dataset(query_dir, transform=transform)
gallery_dataset = Market1501Dataset(gallery_dir, transform=transform)

query_loader = DataLoader(query_dataset, batch_size=32, shuffle=False)
gallery_loader = DataLoader(gallery_dataset, batch_size=32, shuffle=False)

query_features, query_names = extract_feature(resnet, query_loader)
gallery_features, gallery_names = extract_feature(resnet, gallery_loader)

distances = cdist(query_features, gallery_features, metric='cosine')


def get_pid(img_name):
    return img_name.split('_')[0]


query_pids = [get_pid(name) for name in query_names]
gallery_pids = [get_pid(name) for name in gallery_names]

top1_acc = 0
aps = []
for i, dist in enumerate(distances):
    sorted_idx = np.argsort(dist)
    correct = 0
    precisions = []
    for j, idx in enumerate(sorted_idx):
        if gallery_pids[idx] == query_pids[i]:
            if j == 0:
                top1_acc += 1
            correct += 1
            precisions.append(correct / (j + 1))
    ap = np.mean(precisions) if precisions else 0
    aps.append(ap)
    print(f'Query {i + 1} (PID: {query_pids[i]}): AP = {ap:.4f}')

cmc_top1 = top1_acc / len(query_pids)
mAP = np.mean(aps)
print(f'\nRank-1 Accuracy: {cmc_top1:.4f}')
print(f'mAP: {mAP:.4f}')

fig, axes = plt.subplots(3, 11, figsize=(22, 6))
for i in range(3):
    query_img_path = os.path.join(query_dir, query_names[i])
    query_img = Image.open(query_img_path).convert('RGB')
    axes[i, 0].imshow(query_img)
    axes[i, 0].set_title(f'Query {i + 1}\n{query_pids[i]}', fontsize=8)
    axes[i, 0].axis('off')

    dist = distances[i]
    sorted_idx = np.argsort(dist)[:10]
    for j, idx in enumerate(sorted_idx):
        gallery_img_path = os.path.join(gallery_dir, gallery_names[idx])
        gallery_img = Image.open(gallery_img_path).convert('RGB')
        axes[i, j + 1].imshow(gallery_img)
        pid_match = '✓' if gallery_pids[idx] == query_pids[i] else '✗'
        axes[i, j + 1].set_title(f'{gallery_pids[idx]}\n{pid_match}\n{dist[idx]:.3f}', fontsize=7)
        axes[i, j + 1].axis('off')

plt.suptitle('ReID Results: Query vs Top-10 Gallery Matches', fontsize=14)
plt.tight_layout()
out_path = os.path.join('artifacts', 'pedestrian_search', 'reid_results_triplet.png')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.show()
