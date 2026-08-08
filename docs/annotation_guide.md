# Clash Royale AI Replay Analyzer 标注指南 V0.3

这份指南用于第一轮人工标注。当前阶段不做模型训练，只先把矿炸复盘需要观察的信息整理清楚。

## 标注文件

- 完整帧标注模板：`data/labels_template.csv`
- 候选帧标注模板：`data/key_frame_labels_template.csv`

建议先标注候选帧模板，因为它默认每 5 秒选一张，数量更少。

## 字段说明

`match_phase`：对局阶段。

可填：

- `single_elixir`
- `double_elixir`
- `overtime`
- `unknown`

`our_elixir_state`：我方圣水状态。

可填：

- `low`
- `even`
- `high`
- `unknown`

`opponent_elixir_state`：对手圣水状态。

可填：

- `low`
- `even`
- `high`
- `unknown`

`our_action`：我方当前主要动作。

示例：

- `miner_attack`
- `wall_breakers_attack`
- `miner_wall_breakers_attack`
- `cycle_card`
- `defense`
- `reset`
- `unknown`

`opponent_action`：对手当前主要动作。

示例：

- `defending_miner`
- `defending_wall_breakers`
- `counter_push`
- `building_pressure`
- `spell_response`
- `unknown`

`miner_seen`：画面里是否能看到矿工。

可填：

- `yes`
- `no`
- `unclear`

`wall_breakers_seen`：画面里是否能看到炸弹兵。

可填：

- `yes`
- `no`
- `unclear`

`miner_wall_breakers_push`：是否是矿工加炸弹兵组合进攻。

可填：

- `yes`
- `no`
- `setup`
- `unclear`

`defense_result`：这次进攻或防守的大致结果。

可填：

- `damage`
- `defended`
- `positive_trade`
- `negative_trade`
- `tower_taken`
- `unknown`

`tower_damage`：防御塔伤害情况。

可填：

- `none`
- `small`
- `medium`
- `large`
- `tower_down`
- `unknown`

`notes`：人工备注，写任何你觉得重要的细节。

`reviewed`：是否已经人工看过。

可填：

- `yes`
- `no`

## 第一轮建议

第一轮只需要粗标，不追求完美。重点找出：

- 哪些时间点出现矿工
- 哪些时间点出现炸弹兵
- 哪些时间点是矿工加炸弹兵组合进攻
- 哪些进攻打出了塔血
- 哪些进攻被对手低费化解

这些标注会成为后面做规则分析和真正 AI 数据集的基础。

## 自动聚类复核

V0.4 会生成：

- `data/frame_clusters.csv`
- `data/cluster_review_template.csv`
- `reports/cluster_overview.html`
- `reports/cluster_previews/cluster_001.jpg` 等预览图

建议先打开 `reports/cluster_overview.html`。这个页面会一次展示所有 cluster 的拼图。

然后在 `data/cluster_review_template.csv` 中给每个 cluster 粗标：

- `cluster_label`：这一组大概是什么画面
- `contains_miner`：是否包含矿工
- `contains_wall_breakers`：是否包含炸弹兵
- `contains_miner_wall_breakers_push`：是否包含矿炸组合进攻
- `contains_tower_damage`：是否能看到塔伤害
- `reviewed`：看过后填 `yes`

这一步的目标不是百分百准确，而是用很少的人工判断给程序建立第一批“标准答案”。
