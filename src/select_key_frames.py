#!/usr/bin/env python3
"""
Clash Royale AI Replay Analyzer - V0.3 关键帧候选集模块

功能：
    读取 data/frame_index.csv，
    按固定时间间隔筛出一批更适合人工复盘和标注的候选帧，
    输出 data/key_frame_candidates.csv 和 data/key_frame_labels_template.csv。

为什么先做这个：
    原始拆帧是每 1 秒 1 张图，一场 18 分钟视频会产生 1000 多张图片。
    人工直接看完整图片集很费时间。先每 5 秒抽样一次，可以快速浏览整场对局走势。

注意：
    本脚本不做 AI 判断，不识别卡牌，不训练模型。
    它只做透明、可解释的数据抽样，方便后续人工标注。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# 路径配置：以项目根目录 CR_AI/ 为基准，不依赖当前运行位置
# ---------------------------------------------------------------------------

# 当前文件位于 CR_AI/src/select_key_frames.py，向上两级即为项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# 输入：V0.2 生成的完整帧索引
FRAME_INDEX_CSV = DATA_DIR / "frame_index.csv"

# 输出：V0.3 生成的候选帧清单和候选帧标注模板
KEY_FRAME_CANDIDATES_CSV = DATA_DIR / "key_frame_candidates.csv"
KEY_FRAME_LABELS_TEMPLATE_CSV = DATA_DIR / "key_frame_labels_template.csv"


def parse_args() -> argparse.Namespace:
    """解析命令行参数，允许之后灵活调整抽样间隔。"""
    parser = argparse.ArgumentParser(
        description="从完整帧索引中生成关键帧候选集。"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        help="每隔多少秒选一帧，默认 5 秒。",
    )
    return parser.parse_args()


def read_frame_index() -> list[dict[str, str]]:
    """读取 data/frame_index.csv 中的完整帧索引。"""
    if not FRAME_INDEX_CSV.exists():
        raise FileNotFoundError(
            f"找不到 {FRAME_INDEX_CSV}，请先运行 src/build_frame_index.py"
        )

    with FRAME_INDEX_CSV.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"{FRAME_INDEX_CSV} 是空文件，请重新生成帧索引。")

    return rows


def select_regular_samples(
    frame_rows: list[dict[str, str]], interval_sec: int
) -> list[dict[str, str]]:
    """
    按固定间隔选择候选帧。

    Args:
        frame_rows: 完整帧索引，每行代表一张图片。
        interval_sec: 抽样间隔，例如 5 表示每 5 秒选择一张。

    Returns:
        候选帧列表。
    """
    if interval_sec <= 0:
        raise ValueError("interval 必须大于 0。")

    selected_rows: list[dict[str, str]] = []

    for row in frame_rows:
        timestamp_sec = int(row["timestamp_sec"])

        # 透明规则：只要时间戳能被 interval_sec 整除，就选为候选帧。
        # 例：interval=5 时，选择 0s, 5s, 10s, 15s...
        if timestamp_sec % interval_sec == 0:
            candidate = {
                **row,
                "candidate_reason": f"regular_{interval_sec}s_sample",
                "priority": "normal",
            }
            selected_rows.append(candidate)

    return selected_rows


def write_key_frame_candidates(rows: list[dict[str, str]]) -> None:
    """写出关键帧候选集 CSV。"""
    fieldnames = [
        "frame_id",
        "video_name",
        "timestamp_sec",
        "timestamp_text",
        "frame_path",
        "source_video_path",
        "candidate_reason",
        "priority",
    ]

    with KEY_FRAME_CANDIDATES_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_key_frame_label_template(rows: list[dict[str, str]]) -> None:
    """
    写出候选帧人工标注模板。

    相比 labels_template.csv，这份模板只包含候选帧，数量更少，
    适合优先做第一轮人工复盘。
    """
    fieldnames = [
        "frame_id",
        "video_name",
        "timestamp_sec",
        "timestamp_text",
        "frame_path",
        "candidate_reason",
        "priority",
        "match_phase",
        "our_elixir_state",
        "opponent_elixir_state",
        "our_action",
        "opponent_action",
        "miner_seen",
        "wall_breakers_seen",
        "miner_wall_breakers_push",
        "defense_result",
        "tower_damage",
        "notes",
        "reviewed",
    ]

    with KEY_FRAME_LABELS_TEMPLATE_CSV.open("w", newline="", encoding="utf-8") as csv_file:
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
                    "candidate_reason": row["candidate_reason"],
                    "priority": row["priority"],
                    "match_phase": "",
                    "our_elixir_state": "",
                    "opponent_elixir_state": "",
                    "our_action": "",
                    "opponent_action": "",
                    "miner_seen": "",
                    "wall_breakers_seen": "",
                    "miner_wall_breakers_push": "",
                    "defense_result": "",
                    "tower_damage": "",
                    "notes": "",
                    "reviewed": "no",
                }
            )


def print_summary(
    frame_rows: list[dict[str, str]],
    selected_rows: list[dict[str, str]],
    interval_sec: int,
) -> None:
    """打印处理结果，让用户马上知道候选集规模是否合适。"""
    frames_by_video: dict[str, int] = defaultdict(int)
    candidates_by_video: dict[str, int] = defaultdict(int)

    for row in frame_rows:
        frames_by_video[row["video_name"]] += 1

    for row in selected_rows:
        candidates_by_video[row["video_name"]] += 1

    print("\n处理完成")
    print(f"抽样间隔     : 每 {interval_sec} 秒 1 张")
    print(f"完整帧数量   : {len(frame_rows)}")
    print(f"候选帧数量   : {len(selected_rows)}")
    print(f"候选集文件   : {KEY_FRAME_CANDIDATES_CSV}")
    print(f"候选标注模板 : {KEY_FRAME_LABELS_TEMPLATE_CSV}")

    print("\n按视频统计")
    for video_name in sorted(frames_by_video):
        print(
            f"  {video_name}: "
            f"{frames_by_video[video_name]} 张完整帧 -> "
            f"{candidates_by_video[video_name]} 张候选帧"
        )


def main() -> int:
    """主入口：读取完整索引，生成关键帧候选集。"""
    args = parse_args()

    print("Clash Royale AI Replay Analyzer - V0.3 关键帧候选集")
    print(f"项目根目录 : {PROJECT_ROOT}")
    print(f"输入索引   : {FRAME_INDEX_CSV}")

    frame_rows = read_frame_index()
    selected_rows = select_regular_samples(frame_rows, args.interval)

    if not selected_rows:
        print("\n[提示] 没有选出任何候选帧，请检查 interval 设置。")
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_key_frame_candidates(selected_rows)
    write_key_frame_label_template(selected_rows)
    print_summary(frame_rows, selected_rows, args.interval)

    return 0


if __name__ == "__main__":
    sys.exit(main())
