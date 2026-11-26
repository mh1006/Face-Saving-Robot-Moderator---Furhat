# 部署指南：Windows + NVIDIA 显卡

目标：在一台 Windows 笔记本上跑起本地语音识别（faster-whisper `large-v3-turbo`，GPU）、
声纹识别（SpeechBrain ECAPA，CPU）和整个主持程序。按顺序做完大约 30 分钟，
其中大部分是下载时间。

参考配置（已验证）：Windows 11，RTX 3060 Laptop 6 GB，驱动 596.49，Python 3.10.5，
torch 2.14.1+cpu，ctranslate2 4.9.0，faster-whisper 1.2.1，speechbrain 1.1.2。
实测：每句话识别 0.3–0.9 s，说完到出字约 1.1–1.5 s。

## 0. 硬件和系统要求

| 项目 | 要求 |
|---|---|
| 显卡 | NVIDIA，显存 4 GB 以上（模型约 1.6 GB）。RTX 20/30/40 系列、GTX 16 系列可以；GTX 10 系列及更老的卡不支持代码里用的 float16，会报错 |
| 显卡驱动 | 支持 CUDA 12 的版本（528 以上，建议直接装最新） |
| 内存 | 8 GB 以上（程序运行约占 3–4 GB） |
| 硬盘 | 约 6 GB：Python 环境约 3 GB，模型约 1.7 GB |
| Python | 3.10、3.11 或 3.12（64 位）。不要用 3.13 及以上，部分包没有对应版本 |
| 网络 | 第一次运行要下载模型（Hugging Face）；调用大模型需要能访问 api.groq.com |

**不需要**单独安装 CUDA Toolkit 或 cuDNN：需要的 CUDA 库由 pip 包
`nvidia-cublas-cu12` / `nvidia-cudnn-cu12` 提供，`asr_local.py` 会自动找到它们。

## 1. 检查显卡驱动

PowerShell 里运行：

```powershell
nvidia-smi
```

能看到显卡型号，右上角 `CUDA Version` 是 12.x 或更高就可以。命令不存在或版本低于 12，
先去 NVIDIA 官网更新驱动。

## 2. 获取代码

```powershell
git clone https://github.com/mh1006/Face-Saving-Robot-Moderator---Furhat.git
cd Face-Saving-Robot-Moderator---Furhat
git checkout test/lab1
```

（分支以组里当前使用的为准。）

## 3. 创建虚拟环境并安装

```powershell
python --version                      # 确认 3.10–3.12
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned   # 允许激活脚本（只对当前窗口有效）
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 先装 CPU 版 torch（声纹模型用 CPU 就够，避免下载 2 GB 以上的 GPU 版）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 再装其余依赖（含 faster-whisper 和两个 nvidia CUDA 库包）
pip install -r requirements.txt
```

之后每次打开新终端都要先激活环境（提示符前出现 `(.venv)`）：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## 4.（可选）把模型下载到 D 盘

模型默认下载到 `C:\Users\<用户名>\.cache\huggingface`。C 盘空间紧张的话，**在第一次运行之前**：

```powershell
setx HF_HOME "D:\hf_cache"
```

然后关掉终端重新打开（再激活一次环境）才生效。

## 5. 检查 GPU 能被识别

```powershell
python -c "import asr_local, ctranslate2; print('CUDA devices:', ctranslate2.get_cuda_device_count())"
```

输出 `CUDA devices: 1`（或更多）就对了。输出 0 说明驱动有问题，回到第 1 步。

## 6. 下载并测试语音识别

先找到麦克风的编号（输入设备，后面的步骤都会用到）：

```powershell
python moderator.py --list-devices
```

录 10 秒英文并识别。第一次运行会自动下载 `large-v3-turbo`（约 1.6 GB），需要几分钟：

```powershell
python asr_bench.py --models large-v3-turbo --record 10 --device-in 编号
```

看到识别出的文字、`cuda/float16` 和耗时（10 秒音频应在 1–2 s 内）就说明 GPU 识别正常。
再用麦克风实时测试（Ctrl+C 退出）：

```powershell
python asr_live.py --mic Me=编号
```

对着麦克风说英文，大约 1–1.5 s 后应出现文字。

## 7. 测试声纹识别

第一次运行会下载 ECAPA 模型（约 80 MB，存到项目里的 `models\ecapa`）：

```powershell
python voice_id_test.py --names A,B --mic 编号 --enroll-seconds 10
```

每人按提示说一段英文自我介绍，之后随意轮流说话，看每句的说话人标签是否正确。
注册后打印的相似度矩阵里，两人之间最好低于 0.5。

## 8. 配置大模型 key

在项目根目录新建 `api_keys.py`（已在 `.gitignore` 里，**不要提交**；仓库是公开的）：

```python
LLM_API_KEY = "gsk_..."   # Groq key，向组里要，或在 console.groq.com 自己申请
```

测试（检查 key、DNS、网络、一次真实请求和 JSON 模式）：

```powershell
python llm_test.py
```

最后一行出现 `All good` 即可。失败时脚本会打印可能原因。

## 9. 不连机器人跑一遍完整流程

```powershell
python moderator.py --dry-run --voice voiceprint --asr local --shared-mic 编号 --names A,B
```

按 `w` 进入自我介绍和热身，`s` 开始讨论，`q` 退出。机器人的动作会打印在终端里。
连实体 Furhat 的步骤见 `Readme.md`（加 `--ip <机器人IP>`，去掉 `--dry-run`）。

## 常见问题

| 现象 | 原因和处理 |
|---|---|
| `Could not locate cublas64_12.dll` / `cudnn_ops64_9.dll` | nvidia 包没装进当前虚拟环境。确认已激活 `.venv`，再 `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"` |
| `CUDA driver version is insufficient` | 驱动太旧，更新 NVIDIA 驱动 |
| `float16 ... not supported` | 显卡太老（GTX 10 系列及更早），需要改代码用 int8 |
| `CUDA out of memory` | 关掉占用显卡的程序（游戏、其他模型），或换显存更大的电脑 |
| `OMP: Error #15 ... libiomp5md.dll` | 没有通过 `asr_local` 导入。用仓库里的脚本运行即可，它们会先设置 `KMP_DUPLICATE_LIB_OK` |
| Hugging Face 关于 symlink 的警告 | 无害，可忽略（开启 Windows 开发者模式后会消失） |
| 下载模型很慢或失败 | 换网络（校园网偶尔限速），或从已经装好的队友电脑复制整个 `huggingface` 缓存文件夹和项目里的 `models` 文件夹 |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | 先运行第 3 步里的 `Set-ExecutionPolicy -Scope Process ...` |
| `llm_test.py` 报 403 / 超时 | 网络拦截，见脚本打印的提示；可先用手机热点验证 |
| 识别很慢（每句好几秒） | 没用上 GPU：检查第 5 步，并确认 `config.py` 里 `LOCAL_ASR_CPU = False` |
