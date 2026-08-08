#!/usr/bin/env python3
"""
Clash Royale AI Replay Analyzer - V0.2 帧索引模块

功能：
    扫描 frames/ 文件夹中已经拆好的图片，
    生成 data/frame_index.csv 作为后续分析和标注的数据清单。

为什么需要这一步：
    拆帧后只有大量 jpg 图片，还不方便知道每张图来自哪个视频、对应第几秒。
    帧索引 CSV 就像一张目录表，后续做人工标注、筛选关键帧、训练前整理数据时都会用到。

用法：
    python3 src/build_frame_index.py

注意：
    本脚本不做模型训练，也不做复杂 AI，只负责整理已经采集到的视频帧。
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# 路径配置：以项目根目录 CR_AI/ 为基准，不依赖当前运行位置
# ---------------------------------------------------------------------------

# 当前文件位于 CR_AI/src/build_frame_index.py，向上两级即为项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = PROJECT_ROOT / "frames"
VIDEOS_DIR = PROJECT_ROOT / "videos"
DATA_DIR = PROJECT_ROOT / "data"

# 输出文件：一份完整帧清单，一份人工标注模板
FRAME_INDEX_CSV = DATA_DIR / "frame_index.csv"
LABEL_TEMPLATE_CSV = DATA_DIR / "labels_template.csv"

# 拆帧脚本生成的图片命名格式，例如：frame_00042s.jpg
FRAME_FILENAME_PATTERN = re.compile(r"^frame_(\d+)s\.(jpg|jpeg|png)$", re.IGNORECASE)


def to_project_relative_path(path: Path) -> str:
    """
    将绝对路径转换成相对项目根目录的路径。

    CSV 中保存相对路径更方便：即使项目文件夹移动了，路径也更不容易失效。
    """
    return str(path.relative_to(PROJECT_ROOT))


def format_timestamp(seconds: int) -> str:
    """将秒数格式化为 HH:MM:SS，方便人工查看。"""
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timestamp_from_filename(frame_path: Path) -> int | None:
    """
    从 frame_00042s.jpg 这类文件名中解析时间戳。

    Returns:
        如果文件名符合规则，返回秒数；否则返回 None。
    """
    match = FRAME_FILENAME_PATTERN.match(frame_path.name)
    if not match:
        return None
    return int(match.group(1))


def find_source_video_path(video_name: str) -> str:
    """
    根据 frames/ 下的子文件夹名，尝试找到对应的 videos/ 原始 mp4。

    拆帧脚本会用视频文件名去掉 .mp4 后作为图片子文件夹名，
    所以这里优先匹配 videos/{video_name}.mp4 和 videos/{video_name}.MP4。
    """
    candidates = [
        VIDEOS_DIR / f"{video_name}.mp4",
        VIDEOS_DIR / f"{video_name}.MP4",
    ]

    for candidate in candidates:
        if candidate.exists():
            return to_project_relative_path(candidate)

    # 如果找不到原视频，留空即可；帧索引仍然可用。
    return ""


def collect_frame_rows() -> tuple[list[dict[str, str]], int]:
    """
    扫描 frames/ 文件夹，收集所有符合命名规则的图片。

    Returns:
        rows: 可直接写入 CSV 的帧记录列表
        skipped_count: 因命名不符合规则而跳过的图片数量
    """
    rows: list[dict[str, str]] = []
    skipped_count = 0

    if not FRAMES_DIR.exists():
        print(f"[错误] frames 文件夹不存在: {FRAMES_DIR}")
        return rows, skipped_count

    # frames/ 下每个子文件夹对应一个原始视频。
    video_frame_dirs = sorted(path for path in FRAMES_DIR.iterdir() if path.is_dir())
    if not video_frame_dirs:
        print(f"[提示] frames 文件夹中没有视频帧子文件夹: {FRAMES_DIR}")
        return rows, skipped_count

    for video_dir in video_frame_dirs:
        video_name = video_dir.name
        source_video_path = find_source_video_path(video_name)

        # 只读取常见图片格式，忽略 .DS_Store 等系统文件。
        frame_files = sorted(
            [
                *video_dir.glob("*.jpg"),
                *video_dir.glob("*.jpeg"),
                *video_dir.glob("*.png"),
                *video_dir.glob("*.JPG"),
                *video_dir.glob("*.JPEG"),
                *video_dir.glob("*.PNG"),
            ]
        )

        for frame_path in frame_files:
            timestamp_sec = parse_timestamp_from_filename(frame_path)
            if timestamp_sec is None:
                skipped_count += 1
                continue

            # frame_id 是后续标注、检索、关联数据时使用的稳定 ID。
            frame_id = f"{video_name}__{timestamp_sec:06d}s"

            rows.append(
                {
                    "frame_id": frame_id,
                    "video_name": video_name,
                    "timestamp_sec": str(timestamp_sec),
                    "timestamp_text": format_timestamp(timestamp_sec),
                    "frame_path": to_project_relative_path(frame_path),
                    "source_video_path": source_video_path,
                }
            )

    # 按视频名和时间顺序排序，保证 CSV 稳定、便于人工浏览。
    rows.sort(key=lambda row: (row["video_name"], int(row["timestamp_sec"])))
    return rows, skipped_count


def write_frame_index(rows: list[dict[str, str]]) -> None:
    """将完整帧索引写入 data/frame_index.csv。"""
    fieldnames = [
        "frame_id",
        "video_name",
        "timestamp_sec",
        "timestamp_text",
        "frame_path",
        "source_video_path",
    ]

    with FRAME_INDEX_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_label_template(rows: list[dict[str, str]]) -> None:
    """
    生成一份人工标注模板。

    现在先不做 AI，先预留一些和矿炸复盘相关的标注列：
        - match_phase: 对局阶段，例如 single_elixir / double_elixir / overtime
        - player_action: 我方当前动作
        - opponent_action: 对手当前动作
        - miner_wall_breakers_event: 是否出现矿工、炸弹兵、矿炸组合等关键事件
        - outcome: 这次动作结果，例如 damage / defended / tower_taken
        - notes: 人工备注
    """
    fieldnames = [
        "frame_id",
        "video_name",
        "timestamp_sec",
        "timestamp_text",
        "frame_path",
        "match_phase",
        "player_action",
        "opponent_action",
        "miner_wall_breakers_event",
        "outcome",
        "notes",
        "reviewed",
    ]

    with LABEL_TEMPLATE_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    "frame_id": row["frame_id"],
                    "video_name": row["video_name"],
                    "timestamp_sec": row["timestamp_sec"],
                    "timestamp_text": row["timestamp_text"],
                    "frame_path": row["frame_path"],
                    "match_phase": "",
                    "player_action": "",
                    "opponent_action": "",
                    "miner_wall_breakers_event": "",
                    "outcome": "",
                    "notes": "",
                    "reviewed": "no",
                }
            )


def main() -> int:
    """主入口：生成帧索引和人工标注模板。"""
    print("Clash Royale AI Replay Analyzer - V0.2 帧索引")
    print(f"项目根目录 : {PROJECT_ROOT}")
    print(f"帧目录     : {FRAMES_DIR}")
    print(f"数据目录   : {DATA_DIR}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rows, skipped_count = collect_frame_rows()
    if not rows:
        print("\n[提示] 没有找到可索引的帧图片。请先运行 src/video_to_frames.py。")
        return 1

    write_frame_index(rows)
    write_label_template(rows)

    video_count = len({row["video_name"] for row in rows})

    print("\n处理完成")
    print(f"索引视频数量 : {video_count}")
    print(f"索引图片数量 : {len(rows)}")
    print(f"跳过图片数量 : {skipped_count}")
    print(f"帧索引文件   : {FRAME_INDEX_CSV}")
    print(f"标注模板文件 : {LABEL_TEMPLATE_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
