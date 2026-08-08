#!/usr/bin/env python3
"""
Clash Royale AI Replay Analyzer - V0.4 自动聚类模块

功能：
    读取 data/key_frame_candidates.csv 中的候选帧，
    根据图片视觉相似度自动分成若干组，
    输出每张候选帧所属的 cluster，并为每组生成一张预览拼图。

这一步的意义：
    当前没有人工标签，所以程序还不能真正理解“矿工”“炸弹兵”“赚费”。
    但它可以先按画面相似度把帧分组，让你之后只需要看每组代表图，
    而不是逐张查看所有候选帧。

用法：
    python3 src/cluster_key_frames.py
    python3 src/cluster_key_frames.py --clusters 20 --samples-per-cluster 6

输出：
    data/frame_clusters.csv
        每张候选帧对应的聚类结果。

    data/cluster_review_template.csv
        每个 cluster 一行，用于人工给整组画面打标签。

    reports/cluster_previews/cluster_001.jpg ...
        每组代表帧拼图，方便快速浏览。

注意：
    本脚本不训练模型，不调用复杂 AI，只使用 OpenCV + NumPy 做基础图片聚类。
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 路径配置：以项目根目录 CR_AI/ 为基准，不依赖当前运行位置
# ---------------------------------------------------------------------------

# 当前文件位于 CR_AI/src/cluster_key_frames.py，向上两级即为项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
CLUSTER_PREVIEW_DIR = REPORTS_DIR / "cluster_previews"

# 输入：V0.3 生成的关键帧候选集
KEY_FRAME_CANDIDATES_CSV = DATA_DIR / "key_frame_candidates.csv"

# 输出：V0.4 生成的聚类结果和人工复核模板
FRAME_CLUSTERS_CSV = DATA_DIR / "frame_clusters.csv"
CLUSTER_REVIEW_TEMPLATE_CSV = DATA_DIR / "cluster_review_template.csv"
CLUSTER_OVERVIEW_HTML = REPORTS_DIR / "cluster_overview.html"


def parse_args() -> argparse.Namespace:
    """解析命令行参数，方便调整聚类数量和每组预览图数量。"""
    parser = argparse.ArgumentParser(
        description="把关键帧候选集按视觉相似度自动分组。"
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=20,
        help="希望分成多少组，默认 20 组。",
    )
    parser.add_argument(
        "--samples-per-cluster",
        type=int,
        default=6,
        help="每个 cluster 的预览拼图中放几张代表帧，默认 6 张。",
    )
    return parser.parse_args()


def format_timestamp(seconds: int) -> str:
    """将秒数格式化为 HH:MM:SS，方便人工查看。"""
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def to_project_relative_path(path: Path) -> str:
    """将绝对路径转换为相对项目根目录的路径，方便 CSV 迁移。"""
    return str(path.relative_to(PROJECT_ROOT))


def read_candidate_rows() -> list[dict[str, str]]:
    """读取 V0.3 生成的关键帧候选集。"""
    if not KEY_FRAME_CANDIDATES_CSV.exists():
        raise FileNotFoundError(
            f"找不到 {KEY_FRAME_CANDIDATES_CSV}，请先运行 src/select_key_frames.py"
        )

    with KEY_FRAME_CANDIDATES_CSV.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"{KEY_FRAME_CANDIDATES_CSV} 是空文件。")

    return rows


def read_image(image_path: Path) -> np.ndarray | None:
    """
    读取图片。

    使用 np.fromfile + cv2.imdecode，而不是直接 cv2.imread，
    是为了更稳地处理包含中文、空格、表情符号的文件路径。
    """
    if not image_path.exists():
        return None

    image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    if image_bytes.size == 0:
        return None

    return cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)


def write_image(image_path: Path, image: np.ndarray) -> None:
    """
    写入图片。

    使用 cv2.imencode + tofile，让包含特殊字符的路径也能稳定保存。
    """
    ok, encoded = cv2.imencode(image_path.suffix, image)
    if not ok:
        raise RuntimeError(f"图片编码失败: {image_path}")

    encoded.tofile(str(image_path))


def extract_visual_feature(image: np.ndarray) -> np.ndarray:
    """
    从图片中提取一个简单的视觉特征向量。

    特征由两部分组成：
        1. 低分辨率缩略图：保留大致布局、单位位置、界面状态。
        2. HSV 颜色直方图：保留整体颜色分布，例如战斗画面和菜单画面的差异。

    这不是深度学习特征，但足够用于第一轮相似画面分组。
    """
    # 把图片压缩到固定尺寸，减少计算量，也让不同分辨率的视频可以比较。
    thumbnail = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)

    # 低分辨率彩色缩略图特征，数值缩放到 0-1。
    thumbnail_feature = thumbnail.astype(np.float32).reshape(-1) / 255.0

    # HSV 颜色直方图。H 表示色相，S 表示饱和度，V 表示亮度。
    hsv = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv],
        channels=[0, 1, 2],
        mask=None,
        histSize=[8, 6, 4],
        ranges=[0, 180, 0, 256, 0, 256],
    ).astype(np.float32)
    hist = hist.reshape(-1)
    hist_sum = float(hist.sum())
    if hist_sum > 0:
        hist = hist / hist_sum

    # 让直方图在聚类里有足够影响力，但不压过缩略图布局。
    return np.concatenate([thumbnail_feature, hist * 8.0]).astype(np.float32)


def build_feature_matrix(
    rows: list[dict[str, str]]
) -> tuple[list[dict[str, str]], np.ndarray, int]:
    """
    为每张候选帧提取视觉特征。

    Returns:
        valid_rows: 成功读取图片的候选帧
        features: 可送入 OpenCV kmeans 的特征矩阵
        skipped_count: 因图片缺失或损坏而跳过的数量
    """
    valid_rows: list[dict[str, str]] = []
    features: list[np.ndarray] = []
    skipped_count = 0

    for row in rows:
        frame_path = PROJECT_ROOT / row["frame_path"]
        image = read_image(frame_path)
        if image is None:
            skipped_count += 1
            continue

        valid_rows.append(row)
        features.append(extract_visual_feature(image))

    if not features:
        raise RuntimeError("没有任何图片可以用于聚类。")

    feature_matrix = np.vstack(features).astype(np.float32)

    # 标准化每一列特征，避免某些数值范围更大的特征天然占优势。
    mean = feature_matrix.mean(axis=0)
    std = feature_matrix.std(axis=0)
    std[std < 1e-6] = 1.0
    feature_matrix = (feature_matrix - mean) / std

    return valid_rows, feature_matrix.astype(np.float32), skipped_count


def run_kmeans(features: np.ndarray, cluster_count: int) -> tuple[np.ndarray, np.ndarray]:
    """使用 OpenCV kmeans 把图片特征分成 cluster_count 组。"""
    if cluster_count <= 0:
        raise ValueError("clusters 必须大于 0。")

    # cluster 数不能超过样本数。
    cluster_count = min(cluster_count, len(features))

    # 固定随机种子，让同一批数据多次运行时结果尽量稳定。
    cv2.setRNGSeed(42)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.1,
    )
    _compactness, labels, centers = cv2.kmeans(
        data=features,
        K=cluster_count,
        bestLabels=None,
        criteria=criteria,
        attempts=8,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    return labels.reshape(-1), centers


def remap_cluster_labels(
    rows: list[dict[str, str]], raw_labels: np.ndarray
) -> dict[int, str]:
    """
    将 OpenCV 给出的原始 cluster 编号转换成稳定可读的 cluster_001 格式。

    OpenCV 的编号没有语义，所以这里按每组最早出现的时间排序。
    """
    earliest_timestamp_by_raw_label: dict[int, int] = {}

    for row, raw_label in zip(rows, raw_labels, strict=True):
        raw_label_int = int(raw_label)
        timestamp_sec = int(row["timestamp_sec"])
        current = earliest_timestamp_by_raw_label.get(raw_label_int)
        if current is None or timestamp_sec < current:
            earliest_timestamp_by_raw_label[raw_label_int] = timestamp_sec

    ordered_raw_labels = sorted(
        earliest_timestamp_by_raw_label,
        key=lambda label: earliest_timestamp_by_raw_label[label],
    )

    return {
        raw_label: f"cluster_{index:03d}"
        for index, raw_label in enumerate(ordered_raw_labels, start=1)
    }


def attach_cluster_info(
    rows: list[dict[str, str]],
    features: np.ndarray,
    raw_labels: np.ndarray,
    centers: np.ndarray,
    label_map: dict[int, str],
) -> list[dict[str, str]]:
    """把 cluster 信息、距离分数等写回每一行候选帧记录。"""
    cluster_sizes: dict[str, int] = defaultdict(int)
    distances: list[float] = []

    for feature, raw_label in zip(features, raw_labels, strict=True):
        raw_label_int = int(raw_label)
        distance = float(np.linalg.norm(feature - centers[raw_label_int]))
        distances.append(distance)
        cluster_sizes[label_map[raw_label_int]] += 1

    enriched_rows: list[dict[str, str]] = []
    for row, raw_label, distance in zip(rows, raw_labels, distances, strict=True):
        cluster_id = label_map[int(raw_label)]
        enriched_rows.append(
            {
                **row,
                "cluster_id": cluster_id,
                "cluster_size": str(cluster_sizes[cluster_id]),
                "distance_to_cluster_center": f"{distance:.4f}",
                "representative_rank": "",
                "is_representative": "no",
                "cluster_preview_path": to_project_relative_path(
                    CLUSTER_PREVIEW_DIR / f"{cluster_id}.jpg"
                ),
            }
        )

    # 每个 cluster 中，离中心最近的图片最能代表这一组。
    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in enriched_rows:
        rows_by_cluster[row["cluster_id"]].append(row)

    for cluster_rows in rows_by_cluster.values():
        cluster_rows.sort(key=lambda row: float(row["distance_to_cluster_center"]))
        for rank, row in enumerate(cluster_rows, start=1):
            row["representative_rank"] = str(rank)
            if rank == 1:
                row["is_representative"] = "yes"

    enriched_rows.sort(
        key=lambda row: (
            row["cluster_id"],
            float(row["distance_to_cluster_center"]),
            int(row["timestamp_sec"]),
        )
    )
    return enriched_rows


def make_preview_tile(row: dict[str, str], tile_width: int, image_height: int) -> np.ndarray:
    """为单张代表帧生成预览小图，并在底部写上时间戳和代表排名。"""
    frame_path = PROJECT_ROOT / row["frame_path"]
    image = read_image(frame_path)
    if image is None:
        image = np.full((image_height, tile_width, 3), 245, dtype=np.uint8)
    else:
        image = cv2.resize(image, (tile_width, image_height), interpolation=cv2.INTER_AREA)

    footer_height = 42
    tile = np.full((image_height + footer_height, tile_width, 3), 255, dtype=np.uint8)
    tile[:image_height, :tile_width] = image

    footer_text = (
        f"rank {row['representative_rank']} | "
        f"{row['timestamp_text']} | "
        f"{row['timestamp_sec']}s"
    )
    cv2.putText(
        tile,
        footer_text,
        (10, image_height + 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return tile


def write_cluster_previews(
    rows: list[dict[str, str]], samples_per_cluster: int
) -> dict[str, list[dict[str, str]]]:
    """
    为每个 cluster 生成一张代表帧拼图。

    Returns:
        每个 cluster 实际用于预览的代表帧列表。
    """
    if samples_per_cluster <= 0:
        raise ValueError("samples-per-cluster 必须大于 0。")

    CLUSTER_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    # 删除上一轮生成的 cluster 预览图，避免调整 cluster 数量后留下旧文件。
    for old_preview in CLUSTER_PREVIEW_DIR.glob("cluster_*.jpg"):
        old_preview.unlink()

    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_cluster[row["cluster_id"]].append(row)

    preview_rows_by_cluster: dict[str, list[dict[str, str]]] = {}

    for cluster_id, cluster_rows in sorted(rows_by_cluster.items()):
        # 按代表排名选择每组最靠近中心的几张图片。
        cluster_rows.sort(key=lambda row: int(row["representative_rank"]))
        preview_rows = cluster_rows[:samples_per_cluster]
        preview_rows_by_cluster[cluster_id] = preview_rows

        tile_width = 320
        image_height = 180
        columns = 3
        rows_count = math.ceil(len(preview_rows) / columns)
        tile_height = image_height + 42

        canvas = np.full(
            (rows_count * tile_height, columns * tile_width, 3),
            238,
            dtype=np.uint8,
        )

        for index, row in enumerate(preview_rows):
            tile = make_preview_tile(row, tile_width, image_height)
            row_index = index // columns
            column_index = index % columns
            y1 = row_index * tile_height
            x1 = column_index * tile_width
            canvas[y1 : y1 + tile_height, x1 : x1 + tile_width] = tile

        preview_path = CLUSTER_PREVIEW_DIR / f"{cluster_id}.jpg"
        write_image(preview_path, canvas)

    return preview_rows_by_cluster


def write_frame_clusters(rows: list[dict[str, str]]) -> None:
    """写出每张候选帧所属 cluster 的完整结果。"""
    fieldnames = [
        "frame_id",
        "video_name",
        "timestamp_sec",
        "timestamp_text",
        "frame_path",
        "source_video_path",
        "candidate_reason",
        "priority",
        "cluster_id",
        "cluster_size",
        "distance_to_cluster_center",
        "representative_rank",
        "is_representative",
        "cluster_preview_path",
    ]

    with FRAME_CLUSTERS_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_cluster_review_template(
    rows: list[dict[str, str]],
    preview_rows_by_cluster: dict[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    """
    写出每组一行的人工复核模板。

    你后面只需要打开每个 cluster 的预览图，然后在这份 CSV 里给整组画面打标签。
    """
    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_cluster[row["cluster_id"]].append(row)

    fieldnames = [
        "cluster_id",
        "cluster_size",
        "time_start_sec",
        "time_end_sec",
        "time_start_text",
        "time_end_text",
        "representative_frame_id",
        "representative_frame_path",
        "preview_path",
        "sample_frame_paths",
        "cluster_label",
        "contains_miner",
        "contains_wall_breakers",
        "contains_miner_wall_breakers_push",
        "contains_tower_damage",
        "review_priority",
        "notes",
        "reviewed",
    ]

    review_rows: list[dict[str, str]] = []

    for cluster_id, cluster_rows in sorted(rows_by_cluster.items()):
        timestamps = [int(row["timestamp_sec"]) for row in cluster_rows]
        representative = min(
            cluster_rows,
            key=lambda row: int(row["representative_rank"]),
        )
        preview_rows = preview_rows_by_cluster[cluster_id]

        review_rows.append(
            {
                "cluster_id": cluster_id,
                "cluster_size": str(len(cluster_rows)),
                "time_start_sec": str(min(timestamps)),
                "time_end_sec": str(max(timestamps)),
                "time_start_text": format_timestamp(min(timestamps)),
                "time_end_text": format_timestamp(max(timestamps)),
                "representative_frame_id": representative["frame_id"],
                "representative_frame_path": representative["frame_path"],
                "preview_path": representative["cluster_preview_path"],
                "sample_frame_paths": " | ".join(
                    row["frame_path"] for row in preview_rows
                ),
                "cluster_label": "",
                "contains_miner": "",
                "contains_wall_breakers": "",
                "contains_miner_wall_breakers_push": "",
                "contains_tower_damage": "",
                "review_priority": "normal",
                "notes": "",
                "reviewed": "no",
            }
        )

    with CLUSTER_REVIEW_TEMPLATE_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    return review_rows


def write_cluster_overview_html(review_rows: list[dict[str, str]]) -> None:
    """
    生成一个静态 HTML 总览页。

    这个页面只负责看图，不负责保存标注。
    真正的标注结果仍然写在 data/cluster_review_template.csv 中。
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cluster_sections: list[str] = []
    for row in review_rows:
        preview_path = Path(row["preview_path"])
        preview_path_from_html = preview_path.as_posix().replace("reports/", "")

        cluster_sections.append(
            f"""
            <section class="cluster">
              <div class="cluster-meta">
                <h2>{html.escape(row["cluster_id"])}</h2>
                <p>{html.escape(row["cluster_size"])} frames</p>
                <p>{html.escape(row["time_start_text"])} - {html.escape(row["time_end_text"])}</p>
              </div>
              <img src="{html.escape(preview_path_from_html)}" alt="{html.escape(row["cluster_id"])} preview">
            </section>
            """
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CR AI Cluster Overview</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f4f1ea;
      color: #1e293b;
    }}
    body {{
      margin: 0;
      background: #f4f1ea;
    }}
    header {{
      padding: 28px 32px 18px;
      background: #1b4332;
      color: #fff;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      letter-spacing: 0;
    }}
    header p {{
      margin: 0;
      color: #d8f3dc;
      font-size: 15px;
    }}
    main {{
      max-width: 1160px;
      margin: 0 auto;
      padding: 24px;
    }}
    .cluster {{
      display: grid;
      grid-template-columns: 170px 1fr;
      gap: 18px;
      align-items: start;
      padding: 18px 0;
      border-bottom: 1px solid #d6d3ca;
    }}
    .cluster-meta h2 {{
      margin: 0 0 10px;
      font-size: 18px;
      letter-spacing: 0;
    }}
    .cluster-meta p {{
      margin: 6px 0;
      font-size: 14px;
      color: #475569;
    }}
    img {{
      width: 100%;
      max-width: 960px;
      height: auto;
      border: 1px solid #d6d3ca;
      background: #fff;
      display: block;
    }}
    @media (max-width: 760px) {{
      header {{
        padding: 22px 18px 14px;
      }}
      main {{
        padding: 16px;
      }}
      .cluster {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Clash Royale Cluster Overview</h1>
    <p>自动聚类预览。先看每组拼图，再到 data/cluster_review_template.csv 填写粗标签。</p>
  </header>
  <main>
    {"".join(cluster_sections)}
  </main>
</body>
</html>
"""

    CLUSTER_OVERVIEW_HTML.write_text(page, encoding="utf-8")


def print_summary(
    all_candidate_count: int,
    clustered_rows: list[dict[str, str]],
    skipped_count: int,
) -> None:
    """打印聚类结果摘要。"""
    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in clustered_rows:
        rows_by_cluster[row["cluster_id"]].append(row)

    print("\n处理完成")
    print(f"候选帧总数   : {all_candidate_count}")
    print(f"成功聚类帧数 : {len(clustered_rows)}")
    print(f"跳过帧数     : {skipped_count}")
    print(f"cluster 数量 : {len(rows_by_cluster)}")
    print(f"帧聚类文件   : {FRAME_CLUSTERS_CSV}")
    print(f"复核模板文件 : {CLUSTER_REVIEW_TEMPLATE_CSV}")
    print(f"预览图目录   : {CLUSTER_PREVIEW_DIR}")
    print(f"总览页面     : {CLUSTER_OVERVIEW_HTML}")

    print("\ncluster 大小")
    for cluster_id, cluster_rows in sorted(rows_by_cluster.items()):
        timestamps = [int(row["timestamp_sec"]) for row in cluster_rows]
        print(
            f"  {cluster_id}: "
            f"{len(cluster_rows)} 张，"
            f"{format_timestamp(min(timestamps))} - {format_timestamp(max(timestamps))}"
        )


def main() -> int:
    """主入口：读取候选帧，提取视觉特征，聚类并生成复核材料。"""
    args = parse_args()

    print("Clash Royale AI Replay Analyzer - V0.4 自动聚类")
    print(f"项目根目录 : {PROJECT_ROOT}")
    print(f"输入文件   : {KEY_FRAME_CANDIDATES_CSV}")
    print(f"目标组数   : {args.clusters}")

    candidate_rows = read_candidate_rows()
    valid_rows, features, skipped_count = build_feature_matrix(candidate_rows)
    raw_labels, centers = run_kmeans(features, args.clusters)
    label_map = remap_cluster_labels(valid_rows, raw_labels)

    clustered_rows = attach_cluster_info(
        rows=valid_rows,
        features=features,
        raw_labels=raw_labels,
        centers=centers,
        label_map=label_map,
    )

    preview_rows_by_cluster = write_cluster_previews(
        clustered_rows,
        samples_per_cluster=args.samples_per_cluster,
    )

    write_frame_clusters(clustered_rows)
    review_rows = write_cluster_review_template(clustered_rows, preview_rows_by_cluster)
    write_cluster_overview_html(review_rows)
    print_summary(len(candidate_rows), clustered_rows, skipped_count)

    return 0


if __name__ == "__main__":
    sys.exit(main())
