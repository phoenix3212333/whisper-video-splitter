Whisper 视频批量切片工具（FasterWhisper + GUI）

A Batch Video Split & Transcription Tool Based on FasterWhisper (with GUI)

📚 目录 / Table of Contents

📌 项目简介 / Introduction

✨ 功能特性 / Features

🧩 系统要求 / Requirements

📥 安装依赖 / Install-Dependencies

🎬 运行程序 / Run the Application

🧠 Whisper 模型下载 / Whisper Model Download

🤖 可选：配置大模型 API / LLM (Optional)

🖥 使用步骤 / How to Use

📂 文件说明 / Repository Structure

📄 License

📌 项目简介 / Introduction

本项目基于 FasterWhisper 与 Tkinter GUI，实现：

批量转写视频音频（Whisper 本地推理）

自动按固定时长切割视频（重新编码以避免黑屏）

自动生成 .srt 字幕、.txt 文本、片段 JSON

可选大模型 API（Moonshot / Kimi / OpenAI 兼容接口）自动生成分段标题

全图形界面，无需命令行基础

本仓库不包含敏感文件（如 API Key）以及 Whisper 模型文件，以避免体积过大。

✨ 功能特性 / Features

✔ 支持 FasterWhisper 本地推理（GPU / CPU）

✔ 自动音频抽取、转写、视频切片

✔ 输出格式：SRT、TXT、JSON、MP4

✔ 支持 LLM 自动生成摘要标题

✔ 无 LLM 配置时自动用片段第一句作为标题

✔ 完整 GUI，适合小白使用

🧩 系统要求 / Requirements

Python 3.9+（建议）

FFmpeg（用于音视频处理）

Windows / macOS / Linux 均可运行

若使用 GPU 推理：需安装对应 CUDA / PyTorch 版本

📥 安装依赖 / Install Dependencies
pip install faster-whisper torch openai tqdm


⚠ 注意：Torch 安装方式根据 GPU/CUDA 环境不同，请参考官方文档：
https://pytorch.org/get-started/locally/

你也可以使用 requirements.txt：

pip install -r requirements.txt

🎬 运行程序 / Run the Application
python main.py


启动后会出现可视化 GUI。

🧠 Whisper 模型下载 / Whisper Model Download

Whisper 模型体积较大（几百 MB 到数 GB），仓库不包含模型。

示例 medium 模型下载：

https://huggingface.co/SYSTRAN/faster-whisper-medium

下载后放到：

./whisper_models/medium/

🤖 可选：配置大模型 API / LLM (Optional)

用于自动生成视频片段标题。

在 GUI 中点击 “下载示例” 按钮后，会生成：

llm_config.json


示例：

{
  "api_base_url": "https://api.moonshot.cn/v1",
  "api_key": "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxx",
  "model": "kimi-k2-0905-preview"
}


若不提供该文件，程序将自动使用片段第一句话作为标题（不会请求外部 API）。

🖥 使用步骤 / How to Use

选择视频所在文件夹

（可选）上传或生成 llm_config.json

设置切片时长（默认 20 分钟）

点击 开始处理

程序自动执行：

视频转写

切片

输出字幕 / 文本 / JSON / 视频

GUI 中提供 暂停 / 停止 控制任务执行。

👉 如果需要使用大模型生成片段标题：

将 llm_config.example.json 复制为 llm_config.json

替换其中的 api_key 为自己的密钥

在 GUI 中选择该文件或直接使用默认路径

📂 文件说明 / Repository Structure
main.py            # 主程序
README.md          # 项目说明
.gitignore         # Git 忽略规则
requirements.txt   # 依赖列表
video_split.ico    # GUI 图标（可选）


不会上传（被 .gitignore 排除）：

llm_config.json    # 大模型 API Key
whisper_models/    # Whisper 模型（体积大）
*_output/          # 输出文件目录
error_log.txt      # 日志

📄 License

本项目采用 MIT License
你可以在 LICENSE 文件查看完整内容。