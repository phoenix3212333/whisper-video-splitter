import os
import sys
import json
import math
import subprocess
import time
import threading
from typing import List, Optional, Dict, Any
import traceback
from bisect import bisect_left

# ==========================================================
# Windows 下隐藏 ffmpeg/ffprobe 黑色子进程窗口
# ==========================================================
if os.name == "nt":
    FF_STARTUPINFO = subprocess.STARTUPINFO()
    FF_STARTUPINFO.dwFlags |= subprocess.STARTF_USESHOWWINDOW
else:
    FF_STARTUPINFO = None

# ==========================================================
# 在打包 exe（sys.frozen=True）时，修复 stdout/stderr + 关闭 tqdm
# ==========================================================
if getattr(sys, "frozen", False):
    class _DummyStream:
        def write(self, *args, **kwargs):
            pass
        def flush(self):
            pass
    sys.stdout = _DummyStream()
    sys.stderr = _DummyStream()
    os.environ.setdefault("TQDM_DISABLE", "1")

# ==========================================================
# 日志相关：获取程序目录 + 写 error_log.txt
# ==========================================================
def get_app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.abspath(__file__))

APP_DIR = get_app_dir()
ERROR_LOG_PATH = os.path.join(APP_DIR, "error_log.txt")

def log_exception(e: BaseException, context: str = ""):
    try:
        with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
            f.write("======== 异常捕获 ========\n")
            f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            if context:
                f.write(f"上下文: {context}\n")
            f.write("异常类型: " + type(e).__name__ + "\n")
            f.write("异常信息: " + str(e) + "\n")
            f.write("堆栈信息:\n")
            traceback.print_exc(file=f)
            f.write("\n")
    except Exception:
        pass

# ==========================================================
# LLM 配置加载（用户上传的 json）
# json 内应包含：
#   api_base_url / base_url
#   api_key
#   model (可选)
# ==========================================================
def load_llm_config(json_path: str) -> Optional[Dict[str, Any]]:
    if not json_path:
        return None
    try:
        if not os.path.exists(json_path):
            return None
        with open(json_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        base_url = (cfg.get("api_base_url") or cfg.get("base_url") or "").strip()
        api_key = (cfg.get("api_key") or cfg.get("APIkey") or cfg.get("apikey") or "").strip()
        model = (cfg.get("model") or "").strip()

        if not base_url or not api_key:
            return None

        return {
            "base_url": base_url,
            "api_key": api_key,
            "model": model or "kimi-k2-0905-preview"  # 默认模型名，不是链接
        }
    except Exception as e:
        log_exception(e, context="load_llm_config")
        return None

# ==========================================================
# Kimi / OpenAI SDK（仅在有 json 时初始化）
# ==========================================================
try:
    from openai import OpenAI
except Exception as e:
    OpenAI = None
    log_exception(e, context="import_openai_sdk")

def init_llm_client(cfg: Dict[str, Any]):
    if OpenAI is None or not cfg:
        return None
    try:
        client = OpenAI(
            api_key=cfg["api_key"],
            base_url=cfg["base_url"],  # ✅ base_url 来自 json
        )
        return client
    except Exception as e:
        log_exception(e, context="init_llm_client")
        return None

# ==========================================================
# 导入第三方包
# ==========================================================
import torch
from faster_whisper import WhisperModel
from tqdm import tqdm
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# ==========================================================
# ffmpeg PATH：兼容开发 / 打包
# ==========================================================
def setup_ffmpeg_path():
    try:
        candidates = [
            os.path.join(APP_DIR, "ffmpeg"),
            os.path.join(APP_DIR, "_internal", "ffmpeg"),
        ]
        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                candidates.append(os.path.join(meipass, "ffmpeg"))

        for d in candidates:
            if os.path.isdir(d):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                break
    except Exception as e:
        log_exception(e, context="setup_ffmpeg_path")

setup_ffmpeg_path()

# ==========================================================
# 模型路径：兼容开发 / 打包（内置模型优先）
# ==========================================================
def get_model_root_candidates() -> List[str]:
    candidates = [
        os.path.join(APP_DIR, "whisper_models"),
        os.path.join(APP_DIR, "_internal", "whisper_models"),
    ]
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(os.path.join(meipass, "whisper_models"))
    seen, uniq = set(), []
    for c in candidates:
        if c and c not in seen:
            uniq.append(c); seen.add(c)
    return uniq

def resolve_local_model_dir(model_name: str) -> str:
    for root in get_model_root_candidates():
        if os.path.isdir(os.path.join(root, model_name)):
            return root
    return os.path.join(APP_DIR, "whisper_models")

# ==========================================================
# 全局配置
# ==========================================================
TARGET_MINUTES = 20
WHISPER_MODEL = "medium"
LOCAL_MODEL_DIR = resolve_local_model_dir(WHISPER_MODEL)

WHISPER_LANGUAGE = "zh"
LANGUAGE_DISPLAY_NAME = "中文"
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".flv", ".wmv")

pause_flag = False
stop_flag = False
stop_requested = False
stop_request_time = 0.0

task_running = False
transcribe_running = False
cutting_running = False

transcribe_start_time = 0.0
transcribe_est_total = 0.0

cut_total_parts = 0
cut_current_part = 0

heartbeat_state = False

avg_rtf: Optional[float] = None
rtf_alpha = 0.35

completed_videos = []

# LLM 相关全局（可为空）
llm_cfg: Optional[Dict[str, Any]] = None
llm_client = None

# ==========================================================
# GPU / CPU 检测
# ==========================================================
def detect_gpu_info():
    if not torch.cuda.is_available():
        return False, "无 NVIDIA 显卡（使用 CPU）", "显存：无"
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
    return True, name, f"显存：{mem} MB"

GPU_AVAILABLE, GPU_NAME, GPU_MEMORY = detect_gpu_info()
DEVICE = "cuda" if GPU_AVAILABLE else "cpu"

# ==========================================================
# ffmpeg 检查
# ==========================================================
def check_ffmpeg():
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=FF_STARTUPINFO,
        )
        return True
    except Exception as e:
        log_exception(e, context="check_ffmpeg")
        return False

# ==========================================================
# 暂停/停止控制
# ==========================================================
def wait_if_paused(label_status):
    global pause_flag, stop_flag
    while pause_flag:
        label_status.config(text="任务已暂停…")
        time.sleep(0.3)
        if stop_flag:
            return False
    return not stop_flag

# ==========================================================
# 工具函数
# ==========================================================
def seconds_to_hms(t):
    t = int(t)
    return f"{t//3600:02d}:{(t%3600)//60:02d}:{t%60:02d}"

def seconds_to_srt(t):
    s = int(t)
    return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d},{int((t-s)*1000):03d}"

def seconds_to_ffmpeg_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"

def sanitize_filename(name: str, max_len: int = 50) -> str:
    invalid_chars = '\\/:*?"<>|'
    for ch in invalid_chars:
        name = name.replace(ch, "")
    name = name.replace("\n", "").replace("\r", "").replace("\t", " ").strip()
    if not name:
        return ""
    return name[:max_len]

def first_sentence_fallback(text: str) -> str:
    if not text:
        return ""
    first_sentence = text.strip()
    for sep in ["。", "！", "？", "!", "?", ";", "；", "\n"]:
        pos = first_sentence.find(sep)
        if pos != -1:
            first_sentence = first_sentence[:pos]
            break
    return first_sentence.strip()

def generate_title_from_text(text: str, max_len_chars: int = 20, client=None, model_name: str = "") -> str:
    if not text:
        return "未命名片段"

    text = text.strip()

    # 无 LLM：第一句话
    if client is None:
        title = first_sentence_fallback(text)
        title = title[:max_len_chars] if title else "未命名片段"
        return title

    # 有 LLM：用模型生成标题
    text_for_model = text[:2000] if len(text) > 2000 else text
    title = ""
    try:
        completion = client.chat.completions.create(
            model=model_name or "kimi-k2-0905-preview",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个中文视频标题生成助手。"
                        "用户会提供一段视频的逐字稿，请你为这段视频生成一个简洁、通顺、书面化的中文标题。"
                        "要求：1）标题概括核心内容；2）尽量控制在20个汉字以内；"
                        "3）只输出标题本身，不要引号、不要前后解释、不要分点。"
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "下面是一段视频的逐字稿，请你根据内容生成一个不超过20个汉字的标题：\n\n"
                        f"{text_for_model}"
                    )
                }
            ],
            temperature=0.4,
        )
        title = completion.choices[0].message.content.strip()
    except Exception as e:
        log_exception(e, context="generate_title_from_text_llm")

    if not title:
        title = first_sentence_fallback(text)

    return (title[:max_len_chars] if title else "未命名片段")

# ==========================================================
# 视频时长
# ==========================================================
def get_video_duration(video_path: str) -> float:
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        out = subprocess.check_output(
            cmd, stderr=subprocess.STDOUT, startupinfo=FF_STARTUPINFO
        ).decode().strip()
        return float(out)
    except Exception as e:
        log_exception(e, context=f"get_video_duration: {video_path}")
        return 0.0

# ==========================================================
# 更准的预估（RTF）
# ==========================================================
def heuristic_rtf(model_name: str) -> float:
    key = model_name.lower()
    if "tiny" in key:
        base = 0.15
    elif "base" in key:
        base = 0.22
    elif "small" in key:
        base = 0.35
    elif "medium" in key:
        base = 0.60
    else:
        base = 1.0

    if DEVICE == "cpu":
        base *= 2.8
    else:
        base *= 0.55

    return max(0.08, base)

def estimate_total_time(video_path: str, model_name: str) -> float:
    duration = get_video_duration(video_path)
    if duration <= 0:
        return 0.0
    rtf = avg_rtf if avg_rtf is not None else heuristic_rtf(model_name)
    est = duration * rtf
    return max(15.0, est)

# ==========================================================
# 音频抽取
# ==========================================================
def extract_audio_from_video(video_path: str, out_dir: str, base_name: str, label_status) -> str:
    audio_path = os.path.join(out_dir, f"{base_name}_audio_16k.wav")
    if os.path.exists(audio_path):
        return audio_path

    label_status.config(text=f"正在抽取音频：{os.path.basename(video_path)}")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav",
        audio_path
    ]
    subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        startupinfo=FF_STARTUPINFO, check=True
    )
    return audio_path

# ==========================================================
# 模型加载
# ==========================================================
def load_model_with_progress(model_name, progress_var, label_status, root):
    label_status.config(text="正在加载 FasterWhisper 模型（本地）…")
    root.update()

    progress_var.set(5)
    root.update()

    model_path = os.path.join(LOCAL_MODEL_DIR, model_name)
    if not os.path.isdir(model_path):
        msg = f"本地模型目录不存在：{model_path}"
        label_status.config(text=msg)
        log_exception(FileNotFoundError(msg), context="load_model_with_progress")
        raise FileNotFoundError(msg)

    progress_var.set(20)
    label_status.config(text=f"检测到模型目录：{model_path}")
    root.update()

    compute_type = "float16" if DEVICE == "cuda" else "int8"
    label_status.config(text=f"初始化模型（设备：{DEVICE}，量化：{compute_type}）…")
    root.update()
    progress_var.set(40)
    root.update()

    model = WhisperModel(model_path, device=DEVICE, compute_type=compute_type)

    progress_var.set(100)
    root.update()
    time.sleep(0.2)

    label_status.config(text="模型加载完成！")
    return model

# ==========================================================
# 转写
# ==========================================================
def transcribe_audio(model: WhisperModel, audio_path: str, label_status):
    label_status.config(text=f"正在转写音频：{os.path.basename(audio_path)}")
    start = time.time()

    segments_iter, info = model.transcribe(
        audio_path,
        language=WHISPER_LANGUAGE,
        beam_size=2,
        vad_filter=True
    )

    segments_list, full_text_parts = [], []
    for idx, seg in enumerate(segments_iter):
        segments_list.append({
            "id": idx,
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text
        })
        full_text_parts.append(seg.text)

    result = {"text": "".join(full_text_parts), "segments": segments_list}
    elapsed = time.time() - start
    label_status.config(text=f"转写完成（耗时 {elapsed:.1f}s）")
    return result, elapsed

# ==========================================================
# 保存输出
# ==========================================================
def save_output(result, out_dir, name):
    with open(os.path.join(out_dir, name + ".txt"), "w", encoding="utf-8") as f:
        f.write(result["text"])

    with open(os.path.join(out_dir, name + "_segments.json"), "w", encoding="utf-8") as f:
        json.dump(result["segments"], f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, name + ".srt"), "w", encoding="utf-8") as f:
        for idx, seg in enumerate(result["segments"], start=1):
            f.write(f"{idx}\n")
            f.write(f"{seconds_to_srt(seg['start'])} --> {seconds_to_srt(seg['end'])}\n")
            f.write(seg["text"].strip() + "\n\n")

# ==========================================================
# 自动章节
# ==========================================================
def auto_make_chapters(segments, minutes):
    if not segments:
        return []

    target = minutes * 60
    total = segments[-1]["end"]
    chapters, start = [], 0.0
    ends = [seg["end"] for seg in segments]

    while start < total:
        goal = start + target
        pos = bisect_left(ends, goal)

        candidates = []
        if 0 <= pos - 1 < len(ends):
            candidates.append(pos - 1)
        if 0 <= pos < len(ends):
            candidates.append(pos)

        best_end = total if not candidates else ends[min(candidates, key=lambda i: abs(ends[i] - goal))]
        end = best_end

        if chapters and (total - end) < 300:
            chapters[-1] = (chapters[-1][0], total)
            break

        chapters.append((start, end))
        start = end

    if chapters and chapters[-1][1] < total:
        chapters[-1] = (chapters[-1][0], total)

    return chapters

# ==========================================================
# 构造精确切割的 ffmpeg 命令（重新编码，避免关键帧吸附和黑屏）
# ==========================================================
def build_ffmpeg_cut_cmd(input_path: str, start_sec: float, duration_sec: float, output_path: str):
    start_str = seconds_to_ffmpeg_time(start_sec)
    dur_str = seconds_to_ffmpeg_time(duration_sec)
    return [
        "ffmpeg", "-y",
        "-ss", start_str,
        "-i", input_path,
        "-t", dur_str,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        output_path
    ]

# ==========================================================
# 切割视频
# ==========================================================
def cut_video(video_path, chapters, out_dir, base_name, label_status, segments):
    global cutting_running, cut_total_parts, cut_current_part, llm_client, llm_cfg

    cutting_running = True
    cut_total_parts = len(chapters)
    cut_current_part = 0

    for idx, (s, e) in enumerate(tqdm(chapters, desc="切割中"), start=1):
        if stop_flag:
            cutting_running = False
            return
        if not wait_if_paused(label_status):
            cutting_running = False
            return

        cut_current_part = idx

        clip_segments, clip_text_parts = [], []
        for seg in segments:
            if seg["end"] <= s or seg["start"] >= e:
                continue
            clip_segments.append({
                "id": len(clip_segments),
                "start": max(seg["start"] - s, 0.0),
                "end": max(seg["end"] - s, 0.0),
                "text": seg["text"]
            })
            clip_text_parts.append(seg["text"])

        clip_text = "".join(clip_text_parts).strip()

        raw_title = generate_title_from_text(
            clip_text,
            20,
            client=llm_client,
            model_name=(llm_cfg.get("model") if llm_cfg else "")
        ) if clip_text else f"{base_name}_第{idx}段"

        safe_title = sanitize_filename(raw_title) or f"{base_name}_part{idx:02d}"
        clip_base_name = f"{idx:02d}_{safe_title}"

        duration = max(0.1, e - s)
        out_file = os.path.join(out_dir, clip_base_name + ".mp4")

        cmd = build_ffmpeg_cut_cmd(video_path, s, duration, out_file)

        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            startupinfo=FF_STARTUPINFO, check=False
        )

        save_output({"text": clip_text, "segments": clip_segments}, out_dir, clip_base_name)

    cutting_running = False
    label_status.config(text="切割完成！")

# ==========================================================
# 输出目录
# ==========================================================
def make_output_dir(video_path):
    name = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(os.path.dirname(video_path), name + "_output")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir, name

# ==========================================================
# GUI 线程安全调用
# ==========================================================
def ui_call(fn, *args, **kwargs):
    if 'root' in globals():
        root.after(0, lambda: fn(*args, **kwargs))

def add_completed_row(row_dict):
    def _add():
        completed_videos.append(row_dict)
        tree_completed.insert(
            "", tk.END,
            values=(
                row_dict["name"],
                row_dict["duration_hms"],
                row_dict["transcribe_hms"],
                row_dict["total_hms"],
                f'{row_dict["rtf"]:.3f}',
                row_dict["done_time"]
            )
        )
    ui_call(_add)

# ==========================================================
# 单个视频处理
# ==========================================================
def process_video(model, video_path, label_status, model_name, target_minutes):
    global transcribe_running, transcribe_start_time, transcribe_est_total, avg_rtf

    out_dir, base_name = make_output_dir(video_path)

    if os.path.exists(os.path.join(out_dir, base_name + "_segments.json")):
        label_status.config(text=f"[跳过] {base_name} 已处理过")
        return

    video_duration = get_video_duration(video_path)

    transcribe_running = True
    transcribe_start_time = time.time()
    transcribe_est_total = estimate_total_time(video_path, model_name)

    total_start = time.time()

    audio_path = extract_audio_from_video(video_path, out_dir, base_name, label_status)
    result, transcribe_elapsed = transcribe_audio(model, audio_path, label_status)

    transcribe_running = False

    if stop_flag:
        return

    if video_duration > 1:
        cur_rtf = transcribe_elapsed / video_duration
        if avg_rtf is None:
            avg_rtf = cur_rtf
        else:
            avg_rtf = (1 - rtf_alpha) * avg_rtf + rtf_alpha * cur_rtf
    else:
        cur_rtf = float("nan")

    save_output(result, out_dir, base_name)
    chapters = auto_make_chapters(result["segments"], target_minutes)
    cut_video(video_path, chapters, out_dir, base_name, label_status, result["segments"])

    total_elapsed = time.time() - total_start

    add_completed_row({
        "name": os.path.basename(video_path),
        "duration_hms": seconds_to_hms(video_duration),
        "transcribe_hms": seconds_to_hms(transcribe_elapsed),
        "total_hms": seconds_to_hms(total_elapsed),
        "rtf": cur_rtf if not math.isnan(cur_rtf) else 0.0,
        "done_time": time.strftime("%H:%M:%S")
    })

# ==========================================================
# 批处理线程
# ==========================================================
def run_batch_thread(folder, model_name, progress_var, label_status, root, target_minutes, llm_json_path: str):
    global stop_flag, stop_requested, task_running, transcribe_running, cutting_running
    global llm_cfg, llm_client

    stop_flag = False
    stop_requested = False

    if not check_ffmpeg() and not getattr(sys, "frozen", False):
        messagebox.showerror("错误", "未检测到 ffmpeg，请确认 ffmpeg 目录是否存在！")
        return

    task_running = True
    transcribe_running = False
    cutting_running = False

    try:
        llm_cfg = load_llm_config(llm_json_path)
        llm_client = init_llm_client(llm_cfg) if llm_cfg else None
        if llm_cfg and llm_client:
            label_status.config(text="已加载大模型配置，将使用 LLM 生成标题…")
        else:
            label_status.config(text="未加载大模型配置，将使用第一句话生成标题…")
        root.update()

        model = load_model_with_progress(model_name, progress_var, label_status, root)

        videos = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(VIDEO_EXTS)
        ]

        if not videos:
            messagebox.showwarning("无视频", "该文件夹中没有视频文件！")
            return

        label_status.config(text=f"共找到 {len(videos)} 个视频，开始处理…")
        root.update()

        for idx, video in enumerate(videos, start=1):
            if stop_flag:
                break

            label_status.config(text=f"处理中 {idx}/{len(videos)}：{os.path.basename(video)}")
            root.update()

            process_video(model, video, label_status, model_name, target_minutes)

        if not stop_flag:
            messagebox.showinfo("完成", "所有视频处理已完成！")

    except Exception as e:
        log_exception(e, context="run_batch_thread")
        try:
            messagebox.showerror("错误", f"处理过程中发生异常：\n{e}\n\n详细信息见 error_log.txt")
        except Exception:
            pass
        label_status.config(text="任务因错误中止")

    finally:
        task_running = False
        transcribe_running = False
        cutting_running = False

        def _finish_ui():
            global stop_requested
            if stop_flag:
                label_status.config(text="任务已停止")
            else:
                label_status.config(text="空闲")
            stop_requested = False

        ui_call(_finish_ui)

# ==========================================================
# GUI 控制函数
# ==========================================================
def choose_folder():
    path = filedialog.askdirectory()
    if path:
        entry_folder.delete(0, tk.END)
        entry_folder.insert(0, path)

def choose_llm_json():
    path = filedialog.askopenfilename(
        title="选择大模型配置 JSON",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
    )
    if path:
        entry_llm_json.delete(0, tk.END)
        entry_llm_json.insert(0, path)

def download_llm_json_example():
    """
    ✅ 新增行为：
    - 默认保存到程序同目录 APP_DIR/llm_config.json
    - 如已存在，询问是否覆盖
    - 保存后自动填入输入框
    """
    example_cfg = {
        "api_base_url": "https://api.moonshot.cn/v1",
        "api_key": "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        "model": "kimi-k2-0905-preview"
    }

    save_path = os.path.join(APP_DIR, "llm_config.json")

    if os.path.exists(save_path):
        ok = messagebox.askyesno(
            "文件已存在",
            f"检测到同目录已有 llm_config.json：\n{save_path}\n\n是否覆盖？"
        )
        if not ok:
            return

    try:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(example_cfg, f, ensure_ascii=False, indent=2)

        # ✅ 自动填入输入框
        entry_llm_json.delete(0, tk.END)
        entry_llm_json.insert(0, save_path)

        messagebox.showinfo(
            "已保存",
            f"示例已保存到程序同目录：\n{save_path}\n\n请直接编辑该文件后开始处理。"
        )
    except Exception as e:
        log_exception(e, context="download_llm_json_example")
        messagebox.showerror("保存失败", f"保存示例失败：\n{e}")

def start_processing():
    folder = entry_folder.get()
    if not folder:
        messagebox.showwarning("提示", "请先选择视频所在文件夹")
        return

    llm_json_path = entry_llm_json.get().strip()

    try:
        minutes = int(target_minutes_var.get())
        if minutes <= 0:
            minutes = TARGET_MINUTES
    except Exception:
        minutes = TARGET_MINUTES

    threading.Thread(
        target=run_batch_thread,
        args=(folder, WHISPER_MODEL, progress_var, label_status, root, minutes, llm_json_path),
        daemon=True
    ).start()

def pause_processing():
    global pause_flag
    pause_flag = not pause_flag
    btn_pause.config(text="继续" if pause_flag else "暂停")

def stop_processing():
    global stop_flag, pause_flag, stop_requested, stop_request_time
    stop_flag = True
    stop_requested = True
    stop_request_time = time.time()
    pause_flag = False
    label_status.config(text="正在停止…（等待当前转写安全结束）")

# ==========================================================
# 心跳 + 状态栏刷新（停止优先级最高）
# ==========================================================
def ui_heartbeat_and_status():
    global heartbeat_state

    if 'label_status_detail' not in globals():
        return

    if task_running and not stop_flag:
        heartbeat_state = not heartbeat_state
        heart = "●" if heartbeat_state else "○"
    else:
        heart = "○"

    if stop_requested:
        waited = time.time() - stop_request_time if stop_request_time > 0 else 0
        waited_hms = seconds_to_hms(waited)
        if task_running:
            label_status_detail.config(
                text=f"{heart} 停止中… 已等待 {waited_hms}（当前转写无法中断）"
            )
        else:
            label_status_detail.config(text=f"{heart} 已停止")
        root.after(500, ui_heartbeat_and_status)
        return

    detail_text = f"{heart} 空闲"

    if transcribe_running:
        now = time.time()
        elapsed = now - transcribe_start_time
        total = transcribe_est_total if transcribe_est_total > 0 else elapsed
        if total < elapsed:
            total = elapsed
        remain = max(0, total - elapsed)

        rtf_show = f"{avg_rtf:.3f}" if avg_rtf is not None else "未学习"

        detail_text = (
            f"{heart} 转写中 | "
            f"已运行 {seconds_to_hms(elapsed)} | "
            f"估算总时长 {seconds_to_hms(total)} | "
            f"预计剩余 {seconds_to_hms(remain)} | "
            f"RTF(均值) {rtf_show}"
        )
    elif cutting_running:
        if cut_total_parts > 0:
            detail_text = f"{heart} 切割中 | 进度 {cut_current_part}/{cut_total_parts}"
        else:
            detail_text = f"{heart} 切割中"

    label_status_detail.config(text=detail_text)
    root.after(500, ui_heartbeat_and_status)

# ==========================================================
# GUI 界面
# ==========================================================
def main():
    global root, entry_folder, progress_var, label_status, btn_pause, label_status_detail
    global target_minutes_var, tree_completed, entry_llm_json

    root = tk.Tk()
    root.title("Whisper 视频批量切片工具（FasterWhisper 加速版）")
    root.geometry("900x680")

    try:
        icon_path = os.path.join(APP_DIR, "video_split.ico")
        if os.path.exists(icon_path):
            root.iconbitmap(icon_path)
    except Exception:
        pass

    tk.Label(root, text="Whisper 视频自动切片（FasterWhisper GPU 加速版）",
             font=("Arial", 15, "bold")).pack(pady=8)
    tk.Label(root, text="请选择视频所在文件夹，并点击“开始处理”。").pack()

    tk.Label(root, text=f"计算模式：{'GPU（CUDA）' if GPU_AVAILABLE else 'CPU'}",
             font=("Arial", 11)).pack()
    tk.Label(root, text=f"显卡：{GPU_NAME}").pack()
    tk.Label(root, text=f"{GPU_MEMORY}").pack(pady=2)

    tk.Label(root, text=f"模型目录：{os.path.join(LOCAL_MODEL_DIR, WHISPER_MODEL)}",
             fg="gray").pack()

    tk.Label(root, text=f"识别语言：{LANGUAGE_DISPLAY_NAME}（{WHISPER_LANGUAGE}）").pack(pady=(0, 5))

    # 选择视频文件夹
    frame = tk.Frame(root)
    frame.pack(pady=5)
    entry_folder = tk.Entry(frame, width=70)
    entry_folder.pack(side=tk.LEFT, padx=5)
    tk.Button(frame, text="浏览…", command=choose_folder).pack(side=tk.LEFT)

    # 选择 LLM json 配置 + 下载示例
    frame_llm = tk.Frame(root)
    frame_llm.pack(pady=5)
    tk.Label(frame_llm, text="大模型配置 JSON（可选）：").pack(side=tk.LEFT)
    entry_llm_json = tk.Entry(frame_llm, width=48)
    entry_llm_json.pack(side=tk.LEFT, padx=5)
    tk.Button(frame_llm, text="上传/浏览…", command=choose_llm_json).pack(side=tk.LEFT, padx=(0, 5))
    tk.Button(frame_llm, text="下载示例", command=download_llm_json_example).pack(side=tk.LEFT)

    # 片段时长
    frame_minutes = tk.Frame(root)
    frame_minutes.pack(pady=5)
    tk.Label(frame_minutes, text="每段时长（分钟）：").pack(side=tk.LEFT)

    target_minutes_var = tk.IntVar(value=TARGET_MINUTES)
    spin_minutes = tk.Spinbox(frame_minutes, from_=1, to=240,
                              textvariable=target_minutes_var, width=5)
    spin_minutes.pack(side=tk.LEFT)

    tk.Button(root, text="开始处理", width=20, command=start_processing).pack(pady=3)
    btn_pause = tk.Button(root, text="暂停", width=20, command=pause_processing)
    btn_pause.pack(pady=3)
    tk.Button(root, text="停止", width=20, command=stop_processing).pack(pady=3)

    progress_var = tk.IntVar()
    ttk.Progressbar(root, variable=progress_var, maximum=100, length=700).pack(pady=8)

    label_status = tk.Label(root, text="等待中…", anchor="w", font=("Arial", 10))
    label_status.pack(fill="x", pady=(5, 2))

    label_status_detail = tk.Label(root, text="○ 空闲", anchor="w",
                                   font=("Arial", 9), fg="gray")
    label_status_detail.pack(fill="x", pady=(0, 8))

    frame_done = tk.LabelFrame(root, text="已完成视频列表（含用时）")
    frame_done.pack(fill="both", expand=True, padx=10, pady=6)

    columns = ("name", "duration", "transcribe", "total", "rtf", "done_time")
    tree_completed = ttk.Treeview(frame_done, columns=columns, show="headings", height=12)

    tree_completed.heading("name", text="视频文件")
    tree_completed.heading("duration", text="视频时长")
    tree_completed.heading("transcribe", text="转写耗时")
    tree_completed.heading("total", text="总耗时")
    tree_completed.heading("rtf", text="RTF")
    tree_completed.heading("done_time", text="完成时间")

    tree_completed.column("name", width=360, anchor="w")
    tree_completed.column("duration", width=90, anchor="center")
    tree_completed.column("transcribe", width=90, anchor="center")
    tree_completed.column("total", width=90, anchor="center")
    tree_completed.column("rtf", width=70, anchor="center")
    tree_completed.column("done_time", width=80, anchor="center")

    vsb = ttk.Scrollbar(frame_done, orient="vertical", command=tree_completed.yview)
    tree_completed.configure(yscrollcommand=vsb.set)

    tree_completed.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

    root.after(500, ui_heartbeat_and_status)
    root.mainloop()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log_exception(e, context="__main__")
        raise
