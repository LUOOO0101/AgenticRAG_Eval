#!/usr/bin/env python3
"""Generate anomaly distribution report from existing GLM/DeepSeek eval scores."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys
import uuid

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

import knowledge_eval as ke

ANOMALY_THRESHOLD = 3.0


def score_value(fields, dim, model_config):
    return ke.parse_score_value(fields.get(ke.eval_field_name(dim, "score", model_config)))


def fmt_pct(numerator, denominator):
    return "-" if not denominator else f"{(numerator / denominator * 100):.1f}%"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font_name in font_candidates:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def generate_pie_chart_image(title, labels, values, filename_prefix, max_slices=12):
    ke.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", filename_prefix).strip("_") or "chart"
    image_path = ke.CHARTS_DIR / f"{safe_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.png"
    plt = setup_matplotlib()

    pairs = [(str(label or "未填写"), int(value or 0)) for label, value in zip(labels, values) if int(value or 0) > 0]
    pairs.sort(key=lambda item: item[1], reverse=True)
    if len(pairs) > max_slices:
        kept = pairs[:max_slices - 1]
        other_total = sum(value for _, value in pairs[max_slices - 1:])
        pairs = kept + [("其他", other_total)]
    if not pairs:
        pairs = [("无异常", 1)]

    chart_labels = [label for label, _ in pairs]
    chart_values = [value for _, value in pairs]
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=160)
    colors = [
        "#6BAED6", "#FD8D3C", "#74C476", "#9E9AC8", "#FDD049", "#FB6A4A",
        "#8DD3C7", "#BDBDBD", "#BCBD22", "#17BECF", "#E377C2", "#AEC7E8",
    ]
    wedges, _, autotexts = ax.pie(
        chart_values,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 2 else "",
        startangle=90,
        counterclock=False,
        colors=colors[:len(chart_values)],
        pctdistance=0.72,
        textprops={"fontsize": 9},
    )
    for text in autotexts:
        text.set_color("#111111")
    ax.set_title(title, fontsize=15, pad=14)
    legend_labels = [f"{label} ({value})" for label, value in pairs]
    ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(image_path, bbox_inches="tight")
    plt.close(fig)
    return image_path


def collect_anomaly_stats(records, model_a, model_b, threshold):
    stats = {
        "overall": {"valid": 0, "anomaly": 0, "strong_anomaly": 0, "records_with_anomaly": set(), "records_with_strong_anomaly": set()},
        "dimension": {},
        "scene": {},
        "intent": {},
        "samples": [],
    }

    def bucket(group_name, key):
        return stats[group_name].setdefault(key, {"valid": 0, "anomaly": 0, "strong_anomaly": 0, "dims": {}})

    for rec in records:
        record_id = rec.get("record_id", "")
        fields = rec.get("fields", {})
        scene = ke.extract_field_text(fields.get("scene")) or "未填写"
        intent = ke.extract_field_text(fields.get("intent")) or "未填写"
        question = ke.extract_question_text(fields)
        answer = ke.extract_field_text(fields.get("answer"))
        for dim in ke.DIMENSIONS:
            a = score_value(fields, dim, model_a)
            b = score_value(fields, dim, model_b)
            if a is None or b is None or a == -1 or b == -1:
                continue
            is_anomaly = a < threshold or b < threshold
            is_strong_anomaly = a < threshold and b < threshold
            stats["overall"]["valid"] += 1
            for group_name, key in (("dimension", dim), ("scene", scene), ("intent", intent)):
                item = bucket(group_name, key)
                item["valid"] += 1
                dim_item = item["dims"].setdefault(dim, {"valid": 0, "anomaly": 0, "strong_anomaly": 0})
                dim_item["valid"] += 1
            if not is_anomaly:
                continue
            stats["overall"]["anomaly"] += 1
            stats["overall"]["records_with_anomaly"].add(record_id)
            if is_strong_anomaly:
                stats["overall"]["strong_anomaly"] += 1
                stats["overall"]["records_with_strong_anomaly"].add(record_id)
            for group_name, key in (("dimension", dim), ("scene", scene), ("intent", intent)):
                item = bucket(group_name, key)
                item["anomaly"] += 1
                dim_item = item["dims"].setdefault(dim, {"valid": 0, "anomaly": 0, "strong_anomaly": 0})
                dim_item["anomaly"] += 1
                if is_strong_anomaly:
                    item["strong_anomaly"] += 1
                    dim_item["strong_anomaly"] += 1
            if len(stats["samples"]) < 30:
                low_models = []
                if a is not None and a != -1 and a < threshold:
                    low_models.append(model_a["label"])
                if b is not None and b != -1 and b < threshold:
                    low_models.append(model_b["label"])
                stats["samples"].append({
                    "question": question[:500],
                    "answer": answer[:1200],
                    "scene": scene,
                    "intent": intent,
                    "dimension": dim,
                    model_a["label"]: a,
                    model_b["label"]: b,
                    "low_models": "、".join(low_models),
                    "anomaly_type": "强异常" if is_strong_anomaly else "异常",
                })
    return stats


def top_anomaly_dims(bucket, limit=3):
    dim_counts = [(dim, vals.get("anomaly", 0)) for dim, vals in bucket.get("dims", {}).items() if vals.get("anomaly", 0) > 0]
    dim_counts.sort(key=lambda item: item[1], reverse=True)
    return "、".join(f"{dim}({count})" for dim, count in dim_counts[:limit]) or "-"


def anomaly_rows(stats, group_name):
    total_anomalies = stats["overall"]["anomaly"]
    rows = []
    for key, item in sorted(stats[group_name].items(), key=lambda pair: (-pair[1].get("anomaly", 0), str(pair[0]))):
        anomaly = item.get("anomaly", 0)
        strong_anomaly = item.get("strong_anomaly", 0)
        valid = item.get("valid", 0)
        rows.append([
            key,
            str(anomaly),
            str(strong_anomaly),
            str(valid),
            fmt_pct(anomaly, valid),
            fmt_pct(strong_anomaly, valid),
            fmt_pct(anomaly, total_anomalies),
            top_anomaly_dims(item),
        ])
    return rows


def build_report_blocks(records, model_a, model_b, threshold):
    stats = collect_anomaly_stats(records, model_a, model_b, threshold)
    total_valid = stats["overall"]["valid"]
    total_anomaly = stats["overall"]["anomaly"]
    total_strong_anomaly = stats["overall"]["strong_anomaly"]
    affected_records = len(stats["overall"]["records_with_anomaly"])
    strong_affected_records = len(stats["overall"]["records_with_strong_anomaly"])

    dimension_rows = anomaly_rows(stats, "dimension")
    scene_rows = anomaly_rows(stats, "scene")
    intent_rows = anomaly_rows(stats, "intent")

    def chart(group_name, title, prefix):
        rows = anomaly_rows(stats, group_name)
        return generate_pie_chart_image(title, [row[0] for row in rows], [int(row[1]) for row in rows], prefix)

    dimension_chart = chart("dimension", "异常指标按指标维度分布", "anomaly_dimension_pie")
    scene_chart = chart("scene", "异常指标按场景分布", "anomaly_scene_pie")
    intent_chart = chart("intent", "异常指标按意图分布", "anomaly_intent_pie")

    blocks = [
        ke.make_heading("异常指标分布分析报告", level=1),
        ke.make_callout([
            ke.make_text("异常定义", bold=True),
            ke.make_bullet(f"对比模型：{model_a['label']} vs {model_b['label']}"),
            ke.make_bullet(f"异常规则：同一条记录的同一指标，只有两个模型分数都不是 -1 时才计入有效分母；在有效指标对中，只要任一模型分数 < {threshold:.1f}，即计为异常指标。"),
            ke.make_bullet(f"强异常规则：同一条记录的同一指标，两个模型分数均 < {threshold:.1f}，即计为强异常指标。"),
            ke.make_bullet(f"有效记录-指标对：{total_valid}；异常指标数：{total_anomaly}；异常率：{fmt_pct(total_anomaly, total_valid)}；涉及记录数：{affected_records}。"),
            ke.make_bullet(f"强异常指标数：{total_strong_anomaly}；强异常率：{fmt_pct(total_strong_anomaly, total_valid)}；涉及记录数：{strong_affected_records}。"),
        ], emoji_id="warning"),
        ke.make_heading("按指标维度分布", level=2),
        ke.make_image(dimension_chart, alt="异常指标按指标维度分布饼图"),
        ke.make_table(["指标", "异常数", "强异常数", "有效数", "类内异常率", "类内强异常率", "占全部异常", "主要异常指标"], dimension_rows, column_width=[160, 90, 100, 90, 110, 130, 110, 220]),
        ke.make_heading("按场景分布", level=2),
        ke.make_image(scene_chart, alt="异常指标按场景分布饼图"),
    ]
    blocks.extend(ke.make_split_tables(["场景", "异常数", "强异常数", "有效数", "类内异常率", "类内强异常率", "占全部异常", "主要异常指标"], scene_rows, column_width=[190, 85, 95, 85, 110, 125, 105, 230]))
    blocks.append(ke.make_heading("按意图分布", level=2))
    blocks.append(ke.make_image(intent_chart, alt="异常指标按意图分布饼图"))
    blocks.extend(ke.make_split_tables(["意图", "异常数", "强异常数", "有效数", "类内异常率", "类内强异常率", "占全部异常", "主要异常指标"], intent_rows, column_width=[190, 85, 95, 85, 110, 125, 105, 230]))

    sample_rows = []
    for item in stats["samples"]:
        sample_rows.append([
            item["question"], item["scene"], item["intent"], item["dimension"],
            str(item[model_a["label"]]), str(item[model_b["label"]]), item["low_models"], item["anomaly_type"], item["answer"],
        ])
    if sample_rows:
        blocks.append(ke.make_heading("异常样本明细", level=2))
        blocks.extend(ke.make_split_tables(
            ["问题", "场景", "意图", "指标", f"{model_a['label']}分", f"{model_b['label']}分", "低分模型", "异常类型", "回答"],
            sample_rows,
            column_width=[250, 110, 110, 110, 85, 85, 110, 90, 300],
        ))
    return blocks


def generate_anomaly_report(token_mgr, app_token, table_id, model_configs, wiki_space_id, verbose=False, table_name=None, threshold=ANOMALY_THRESHOLD):
    if len(model_configs) < 2:
        raise ValueError("异常分析需要两个模型")
    model_a, model_b = model_configs[0], model_configs[1]
    token = token_mgr.get()
    records = ke.fetch_all_records(token, app_token, table_id, verbose)
    blocks = build_report_blocks(records, model_a, model_b, threshold)
    try:
        if not table_name:
            table_name = ke.fetch_table_name(token, app_token, table_id, verbose=verbose)
    except Exception:
        table_name = "未命名Bitable"
    report_title = f"{table_name}_异常指标分布分析报告"
    node = ke.create_wiki_report_doc(token, report_title, space_id=wiki_space_id, verbose=verbose)
    document_id = node.get("obj_token")
    if not document_id:
        raise RuntimeError("创建 wiki 节点成功但未返回 document_id/obj_token")
    try:
        ke.upload_block_children(token, document_id, document_id, blocks, verbose=verbose)
        wiki_url = ke.build_wiki_url(node.get("node_token"))
        print(f"✓ 异常指标分布分析报告已上传{f': {wiki_url}' if wiki_url else ''}")
        if verbose:
            print(f"  document: {ke.mask_identifier(document_id)}")
            print(f"  wiki_space: {ke.mask_identifier(wiki_space_id)}")
        return {"title": report_title, "node_token": node["node_token"], "document_id": document_id, "wiki_url": wiki_url}
    finally:
        ke.cleanup_local_generated_files(blocks, verbose=verbose)


def main():
    parser = argparse.ArgumentParser(description="Generate anomaly distribution report from GLM/DeepSeek scores")
    parser.add_argument("--app-token", required=True)
    parser.add_argument("--table-id", required=True)
    parser.add_argument("--wiki-space-id", default=ke.DEFAULT_WIKI_SPACE_ID)
    parser.add_argument("--models", default="glm,deepseek")
    parser.add_argument("--threshold", type=float, default=ANOMALY_THRESHOLD)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not args.wiki_space_id:
        parser.error("必须提供 --wiki-space-id 或 FEISHU_WIKI_SPACE_ID")
    if not 0 <= args.threshold <= ke.MAX_SCORE:
        parser.error(f"--threshold 必须在 0 到 {ke.MAX_SCORE:g} 之间")
    try:
        ke.require_dependency("matplotlib", "python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt")
    except RuntimeError as e:
        parser.error(str(e))

    app_id = ke.os.environ.get("FEISHU_APP_ID")
    app_secret = ke.os.environ.get("FEISHU_APP_SECRET")
    if not app_id or not app_secret:
        raise SystemExit("缺少 FEISHU_APP_ID/FEISHU_APP_SECRET")
    model_keys = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    model_configs = ke.resolve_model_configs(model_keys)
    token_mgr = ke.TokenManager(app_id, app_secret)
    token_mgr.get()
    generate_anomaly_report(token_mgr, args.app_token, args.table_id, model_configs, args.wiki_space_id, verbose=args.verbose, threshold=args.threshold)


if __name__ == "__main__":
    main()





