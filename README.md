使用深度学习模型 UNET模型训练无人机光伏分割数据集 无人机太阳能光伏分割数据集的训练及应用
@[toc]
**数据集文字描述：
无人机光伏分割数据集
该数据集包括504张1024x1024尺寸大小的亚米级卫星图片的农业光伏数据集，该数据集可用于农业光伏提取任务。
裁剪为512x512大小后共计3926张。格式如图所示。**

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ef1a85c63ad2467bb804dce6d7a560b8.png)
1


---

### 🛸 无人机光伏分割数据集 信息表

| **项目** | **详细信息** |
|---------|-------------|
| **数据集名称** | 无人机光伏分割数据集 |
| **任务类型** | 遥感图像分析、光伏板目标检测与分割 |
| **数据来源** | 亚米级卫星光学影像（通过无人机采集） |
| **原始图像数量** | **504 张** |
| **原始图像尺寸** | **1024 × 1024 像素** |
| **裁剪后图像数量** | **3,926 张** |
| **裁剪后图像尺寸** | **512 × 512 像素** |
| **空间分辨率** | 亚米级（高分辨率遥感） |
| **标签格式** | 二值掩膜（Binary Mask），红色区域表示光伏板位置 |
| **总数据量** | ） |
| **应用场景** | 农业光伏监测、光伏板自动化巡检、能源管理 |

---

### 📊 数据集详细构成

| **目录** | `images/` | `masks/` |
|----------|-----------|----------|
| **用途** | 存储原始卫星光学图像 | 存储对应光伏板分割掩膜 |
| **内容说明** | - 504张原始图像（1024×1024）<br>- 裁剪后的3926张图像（512×512） | - 对应的二值掩膜图像<br>- 红色区域表示光伏板位置<br>- 黑色背景表示非光伏板区域 |
| **文件示例** | - `00174.tif`<br>- `00246.tif`<br>- ... | - `00174_mask.tif`<br>- `00246_mask.tif`<br>- ... |


---

### 📁 作者推荐最终训练数据组织结构

```bash
drone_pv_dataset/
├── images/
│   ├── original/           # 原始图像（1024x1024）
│   │   ├── 00174.tif
│   │   └── ...
│   └── cropped/            # 裁剪后图像（512x512）
│       ├── 00174_00.tif
│       └── ...
├── masks/
│   ├── original/           # 原始图像对应的掩膜
│   │   ├── 00174_mask.tif
│   │   └── ...
│   └── cropped/            # 裁剪后图像对应的掩膜
│       ├── 00174_00_mask.tif
│       └── ...
├── dataset.yaml            # 数据集配置文件
└── README.md
```

---

### 🧾 `dataset.yaml` 配置文件示例

```yaml
# dataset.yaml
path: ./drone_pv_dataset
train:
  - ./images/cropped
  - ./masks/cropped
val:
  - ./images/cropped
  - ./masks/cropped

# 类别数量（语义分割用）
nc: 1

# 类别名称
names:
  - pv_panel  # 光伏板区域
```

---

### 📊 数据统计摘要

| 统计项 | 数量/说明 |
|--------|----------|
| 原始图像数 | 504 张（1024×1024） |
| 裁剪后图像数 | 3,926 张（512×512） |
| 图像分辨率 | 亚米级（高精度） |
| 标签形式 | 二值掩膜（Binary Mask） |
| 是否配准 | ✅ 图像与掩膜严格对齐 |
| 应用场景 | 农业光伏监测、光伏板自动化巡检、能源管理 |

---

### ✅ 数据集核心优势

| 优势 | 说明 |
|------|------|
| ✅ **高分辨率遥感** | 亚米级分辨率可清晰识别光伏板边界与细节 |
| ✅ **大规模数据量** | 3926张裁剪图像提供丰富训练样本 |
| ✅ **精确标注** | 二值掩膜清晰区分光伏板与背景 |
| ✅ **农业光伏场景** | 来自实际农业光伏园区，具备现实应用价值 |

---

### 🎯 典型应用场景

| 应用场景 | 功能实现 |
|--------|----------|
| **光伏板自动巡检** | 使用U-Net等模型进行光伏板分割，辅助无人机巡检 |
| **光伏园区管理** | 实时监测光伏板状态，评估发电效率 |
| **能源规划** | 分析光伏板分布规律，优化园区布局 |
| **故障检测** | 结合时间序列数据，检测光伏板异常情况 |


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b8b9b096f8a54cb188a5921beff0c387.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d4912379f9c742b0b384f1916dae4508.png)
使用U-Net进行农业光伏提取任务的训练，首先需要数据集格式正确，并且准备好相应的环境和依赖项。下面是一个完整的指南，从准备数据集开始，到定义模型、训练以及评估。代码示例，仅供参考学习。

### 准备工作

1. **安装必要的库**

   确保已经安装了以下Python库：
   ```bash
   pip install torch torchvision segmentation-models-pytorch rasterio opencv-python numpy tqdm
   ```

2. **数据预处理**
   
   因为数据集已经被裁剪为512x512大小，接下来需要将这些图像和它们对应的标签（假设是二值掩码）配对，并转换成适合U-Net模型输入的格式。同学你可以编写一个自定义的`Dataset`类来加载和预处理数据。

### 定义Dataset类

```python
import os
import cv2
import numpy as np
from torch.utils.data import Dataset

class AgriPV_Dataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace(".tif", "_mask.tif")) # 假设标签文件以_mask.tif结尾
        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)  # 读取为灰度图
        
        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        # 归一化
        image = image / 255.0
        mask = mask / 255.0

        # PyTorch expects CHW instead of HWC
        image = np.transpose(image, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0)

        return torch.tensor(image), torch.tensor(mask)
```

### 数据增强

在上述`Dataset`类中，可通过传入不同的`transform`参数来进行数据增强。例如，使用`albumentations`库：

```bash
pip install albumentations
```

然后，在实例化`Dataset`时传入：

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose(
    [
        A.Resize(height=512, width=512),
        A.Rotate(limit=35, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        ToTensorV2(),
    ],
)
```

### 模型定义

使用`segmentation_models_pytorch`中的U-Net实现：

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",        # 使用ResNet34作为编码器
    encoder_weights="imagenet",     # 使用ImageNet预训练权重初始化编码器
    in_channels=3,                  # 输入通道数，RGB图像
    classes=1                       # 输出类别数，这里是二分类问题
)
```

### 训练过程

定义损失函数、优化器等，然后开始训练：

```python
import torch.optim as optim

# 假设train_loader和val_loader已经定义好了
criterion = torch.nn.BCEWithLogitsLoss()  # 对于二分类问题
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.float().to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}")
```

### 测试与评估

训练完成后，可以使用测试集评估模型性能：

```python
model.eval()
with torch.no_grad():
    for images, masks in test_loader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        # 这里可以根据实际需求计算IoU、Dice系数等指标
```


