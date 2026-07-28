# Find True Love

Find True Love 是一个面向 Windows 的本地人脸偏好学习与排名工具。它可以通过 A/D 二选一学习使用者的个人审美，并对本地图片或四个已适配网站中的人物脸部进行排名。

项目当前只训练和比较脸部，不包含身材模型。

## 隐私说明

GitHub 仓库只包含：

- 项目源代码
- MediaPipe 公共人脸检测模型
- 基于公开评分数据训练的女性基础模型

仓库不包含：

- 任何使用者的个人偏好模型
- A/D 选择记录
- 本地训练图片
- 网站下载图片或裁脸缓存
- 排名结果

个人数据默认保存在本机，不会自动上传到 GitHub。

## 系统要求

- Windows 10 或 Windows 11
- Python 3.11 或 3.12（没有时可由 `Environment_Setup.bat` 自动安装）
- 可用网络连接
- Chrome 或 Edge（Eurogirls 页面抓取需要）
- NVIDIA 显卡为可选项；有 CUDA 时训练会自动使用 CUDA

如果电脑存在 `E:` 盘，大型数据默认保存在：

```text
E:\preference_learning_data
```

没有 `E:` 盘时，数据保存在项目目录下的：

```text
data
```

## 获取项目

可以使用 Git：

```powershell
git clone https://github.com/Meiko-777/Find-True-Love.git
cd Find-True-Love
```

也可以在 GitHub 页面点击 `Code -> Download ZIP`，解压后直接使用。

第一次使用建议先双击 `Environment_Setup.bat`。它会检查Python和项目环境：

1. 检查Python 3.11或3.12。
2. 没有Python时，通过Windows `winget` 安装Python 3.12。
3. 创建项目专用的 `.venv`。
4. 安装CUDA版PyTorch、MediaPipe、Playwright和其他依赖。
5. 输出CUDA是否可用。

其他四个BAT也会自动检查环境；如果尚未配置，会调用同一个安装流程。

## 环境安装入口

### `Environment_Setup.bat`

新电脑第一次使用时双击这个文件。安装完成后终端会显示：

```text
Environment setup completed.
```

如果显示 `cuda_available=True`，训练会使用NVIDIA显卡；显示 `False` 时仍可使用CPU运行。

## 四个功能入口

### 1. `Start_Ranking.bat`

对电脑中的外部图片文件夹进行排名。

运行流程：

1. 输入原始图片文件夹路径。
2. 自动检测、过滤并裁剪人脸。
3. 优先使用个人偏好模型；没有个人模型时使用仓库内的公共女性基础模型。
4. 输入需要输出的 Top N。
5. 自动生成带图片的 HTML 排名页面。
6. 删除本次排名产生的临时裁脸目录，保留 Top N 结果。

排名结果保存在：

```text
outputs\rankings
```

### 2. `Start_URL_Ranking.bat`

抓取四个已配置网站的全部检测到的页面，并按当前模型输出排名：

- Ladies.de
- Rotelaterne.de
- Eurogirlsescort.com
- Erotik.markt.de

程序会自动：

- 跟随各网站分页直到最后一页
- 排除带有 TS 标记的条目
- 下载封面并检测人脸
- 过滤无脸、严重模糊、明显马赛克和身体误检
- 使用个人模型或公共女性基础模型排名
- 输出姓名/标题、裁脸、原封面和来源链接
- 删除非 Top 结果的临时下载缓存

Eurogirls 可能会临时打开 Chrome 或 Edge 以加载页面。

### 3. `Training_Based_On_Gallery.bat`

基于公开女性图库进行 A/D 偏好学习。

首次运行时程序会自动检查：

1. SCUT-FBP5500 公开数据是否存在。
2. 女性 AF/CF 裁脸图库是否存在。
3. 公共女性基础模型是否存在。

缺少的数据会自动下载和准备；已有数据不会重复下载。

启动后有两个功能：

```text
1. 开始 A/D 偏好训练
2. 添加自己的图片到训练图库
```

A/D 窗口快捷键：

```text
A = 选择左图
D = 选择右图
S = 跳过
Q / Esc = 退出
```

完成选择后，选择训练模型即可更新个人偏好模型。

### 4. `Training_Based_On_URLs.bat`

基于四个网站的真实图片进行针对性 A/D 学习。

运行流程：

1. 重新访问四个网站，并检查所有检测到的页面。
2. 已经处理过且 URL 未改变的图片直接复用。
3. 新图片自动下载、检测、质量过滤和裁脸。
4. 原始下载缓存删除，只保留 224×224 的合格人脸裁图。
5. 使用全部网站合格裁图，加上随机抽取的 30% 公开女性图库。
6. 打乱后打开 A/D 选择窗口。
7. 使用累计选择结果更新同一个个人偏好模型。

网站训练裁图默认保存在：

```text
E:\preference_learning_data\website_face_training_pool
```

这些小型裁图会保留，因为以后重新训练个人模型时仍需读取历史 A/D 选择。

## 推荐使用顺序

第一次使用建议：

1. 双击 `Training_Based_On_Gallery.bat`，完成约 200 至 300 组基础选择。
2. 双击 `Training_Based_On_URLs.bat`，分批完成约 300 至 500 组网站场景选择。
3. 双击 `Start_URL_Ranking.bat` 检查四站 Top 结果。
4. 使用 `Start_Ranking.bat` 对其他本地图片进行排名。

建议每轮完成 100 至 150 组选择后重新排名观察效果，避免长时间连续选择造成标签不一致。

## 模型与数据位置

公共女性基础模型：

```text
outputs\face_regressor_female\best.pt
```

个人偏好模型：

```text
outputs\face_regressor_personal\best.pt
```

A/D 选择记录：

```text
E:\preference_learning_data\preference_labels\face_comparisons.csv
```

公开女性裁脸图库：

```text
E:\preference_learning_data\prepared_faces_female_relaxed
```

自行添加的训练图片：

```text
E:\preference_learning_data\face_training_pool
```

没有 `E:` 盘时，上述数据会改为保存在项目的 `data` 目录。

## 公共基础模型说明

仓库中包含的公共女性基础模型约为17MB：

```text
outputs\face_regressor_female\best.pt
```

这个文件不是图片库，也不包含任何人的个人偏好记录。它是基于SCUT-FBP5500公开女性评分数据训练得到的模型参数，为所有新使用者提供一个通用初始评分函数。

因此：

- 只运行 `Start_Ranking.bat`：不需要下载SCUT-FBP5500，安装好Python环境后即可使用公共基础模型排名。
- 只运行 `Start_URL_Ranking.bat`：同样不需要下载SCUT-FBP5500，可以直接使用公共基础模型进行网站排名。
- 运行 `Training_Based_On_Gallery.bat`：需要公开女性图片作为A/D选择素材，因此首次运行仍会下载并裁剪SCUT-FBP5500，但不需要重新训练公共基础模型。
- 运行 `Training_Based_On_URLs.bat`：因为混合训练池包含30%公开女性图库，首次运行也需要下载和准备SCUT-FBP5500；公共基础模型本身无需重新下载或重新训练。

个人A/D训练会从这个公共模型开始，生成独立的：

```text
outputs\face_regressor_personal\best.pt
```

个人模型只保存在使用者自己的电脑上，不会被Git上传。

## 当前处理结构

```text
原始图片
  -> 多尺度人脸检测
  -> 人脸裁剪
  -> 清晰度/马赛克/误检过滤
  -> 公共模型或个人偏好模型
  -> A/D 学习或 Top N 排名
```

人脸检测和偏好模型是两个独立部分：MediaPipe 负责找脸和裁脸，偏好模型只负责给通过过滤的人脸评分。

## 常见问题

### 第一次运行很慢

首次运行可能需要安装 PyTorch、MediaPipe、Playwright 等依赖。公开图库训练入口还可能下载并处理 SCUT-FBP5500。以后运行会复用已有环境和数据。

### 没有 NVIDIA 显卡

程序可以使用 CPU，但训练速度会明显慢于 CUDA。

### 网站突然无法抓取

网站结构或访问保护可能发生变化。查看终端中的站点名称和报错页面；程序在四站抓取不完整时不会把部分结果伪装成完整结果。

### 排名不符合个人偏好

继续使用 `Training_Based_On_URLs.bat` 完成网站场景训练。通常累计 300 至 500 组针对性选择后会出现明显变化。

## 开发者命令

检查 CUDA：

```powershell
.\.venv\Scripts\python.exe -m scripts.check_cuda
```

手动创建环境：

```powershell
.\scripts\setup_env.ps1
```

本项目的个人数据、模型输出和训练图片均已通过 `.gitignore` 排除。只有公共女性基础模型被明确纳入版本控制。
