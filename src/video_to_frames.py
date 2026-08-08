#!/usr/bin/env python3
"""
Clash Royale AI Replay Analyzer - V0.1 视频拆帧模块

功能：
    读取 videos/ 文件夹中的所有 mp4 视频，
    每隔 1 秒截取一帧，保存到 frames/ 文件夹。

用法：
    python3 src/video_to_frames.py

依赖：
    pip install opencv-python

兼容 macOS Apple Silicon (M3 Pro)，使用 opencv-python 即可，无需额外编译。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2


# ---------------------------------------------------------------------------
# 路径配置：以项目根目录 CR_AI/ 为基准，不依赖当前工作目录
# ---------------------------------------------------------------------------

# 当前文件位于 CR_AI/src/video_to_frames.py，向上两级即为项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = PROJECT_ROOT / "videos"
FRAMES_DIR = PROJECT_ROOT / "frames"


def find_mp4_files(videos_dir: Path) -> list[Path]:
    """
    自动扫描 videos 文件夹，返回所有 mp4 文件（不区分大小写）。

    Args:
        videos_dir: 视频文件夹路径

    Returns:
        按文件名排序的 mp4 路径列表
    """
    if not videos_dir.exists():
        print(f"[错误] 视频文件夹不存在: {videos_dir}")
        return []

    # 同时匹配 .mp4 和 .MP4
    mp4_files = sorted(videos_dir.glob("*.mp4")) + sorted(videos_dir.glob("*.MP4"))
    # 去重（极少数情况下可能重复）
    return list(dict.fromkeys(mp4_files))


def format_duration(seconds: float) -> str:
    """将秒数格式化为 时:分:秒 字符串，便于阅读。"""
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def extract_frames(video_path: Path, output_dir: Path, interval_sec: float = 1.0) -> dict:
    """
    从单个 mp4 视频中每隔 interval_sec 秒截取一帧。

    Args:
        video_path:  输入视频路径
        output_dir:  帧图片输出目录（会自动创建）
        interval_sec: 截帧间隔（秒），默认 1 秒

    Returns:
        包含视频统计信息的字典
    """
    # 打开视频文件
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    # 读取视频基本属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 部分视频 fps 可能为 0，做兜底处理
    if fps <= 0:
        fps = 30.0
        print(f"  [警告] 无法读取 FPS，使用默认值 {fps}")

    duration_sec = total_frames / fps if total_frames > 0 else 0.0

    # 为当前视频创建独立的输出子文件夹，避免多视频帧文件混在一起
    video_stem = video_path.stem  # 不含扩展名的文件名
    video_output_dir = output_dir / video_stem
    video_output_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    current_time_sec = 0.0

    # 按时间戳逐秒定位到对应位置并读取帧。
    # 使用 CAP_PROP_POS_MSEC 比手动计算帧号更准确（兼容可变帧率视频）
    while current_time_sec < duration_sec:
        timestamp_ms = current_time_sec * 1000.0
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
        ret, frame = cap.read()

        if not ret or frame is None:
            # 已超出视频末尾
            break

        # 保存为 JPG，文件名包含秒数方便后续对齐
        frame_filename = video_output_dir / f"frame_{int(current_time_sec):05d}s.jpg"
        write_ok = cv2.imwrite(str(frame_filename), frame)
        if not write_ok:
            raise RuntimeError(f"图片保存失败: {frame_filename}")

        saved_count += 1
        current_time_sec += interval_sec

    cap.release()

    return {
        "video_name": video_path.name,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "saved_count": saved_count,
        "output_dir": video_output_dir,
    }


def print_video_info(info: dict) -> None:
    """格式化打印单个视频的处理结果。"""
    print(f"\n{'=' * 60}")
    print(f"视频文件 : {info['video_name']}")
    print(f"FPS      : {info['fps']:.2f}")
    print(f"总帧数   : {info['total_frames']}")
    print(f"视频时长 : {format_duration(info['duration_sec'])} ({info['duration_sec']:.1f} 秒)")
    print(f"保存图片 : {info['saved_count']} 张")
    print(f"输出目录 : {info['output_dir']}")
    print(f"{'=' * 60}")


def main() -> int:
    """主入口：扫描 videos/，逐视频拆帧，汇总输出统计信息。"""
    print("Clash Royale AI Replay Analyzer - V0.1 视频拆帧")
    print(f"项目根目录 : {PROJECT_ROOT}")
    print(f"视频目录   : {VIDEOS_DIR}")
    print(f"帧输出目录 : {FRAMES_DIR}")

    # 确保输出目录存在
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    mp4_files = find_mp4_files(VIDEOS_DIR)
    if not mp4_files:
        print(f"\n[提示] 在 {VIDEOS_DIR} 中未找到任何 mp4 文件。")
        print("请将皇室战争对局视频放入 videos/ 文件夹后重新运行。")
        return 1

    print(f"\n找到 {len(mp4_files)} 个视频文件:")
    for i, p in enumerate(mp4_files, start=1):
        print(f"  {i}. {p.name}")

    all_results: list[dict] = []

    for video_path in mp4_files:
        print(f"\n正在处理: {video_path.name} ...")
        try:
            info = extract_frames(video_path, FRAMES_DIR, interval_sec=1.0)
            print_video_info(info)
            all_results.append(info)
        except Exception as exc:
            print(f"[错误] 处理 {video_path.name} 失败: {exc}")

    # 汇总
    if all_results:
        total_saved = sum(r["saved_count"] for r in all_results)
        print(f"\n全部完成！共处理 {len(all_results)} 个视频，保存 {total_saved} 张图片。")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
