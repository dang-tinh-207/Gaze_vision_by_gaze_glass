from .gaussian import LEVELS


def number(x, unit=""):
    return "—" if x is None else f"{x:.3f}{unit}"


def report(run, cfg, timing, total, rounds, model, result):
    b = result["overall"]
    lines = [
        f"# Validation · {timing['source']}",
        "",
        (
            f"Điều kiện ghi nhận — {cfg['conditions'] or 'chưa ghi'}. "
            f"Poster {cfg['poster']['mode']}, rộng {cfg['poster']['grid_width_mm']} mm. "
            f"Đã kết thúc {len(rounds)}/{cfg['rounds']} vòng."
        ),
        "",
        "## Dữ liệu và độ chính xác",
        "",
        (
            f"- Ghép {total['assigned']}/{total['expected']} target. Có {total['n_mm']} fixation hợp lệ, "
            f"{total['unmatched_fixations']} fixation chưa ghép."
        ),
        (
            f"- Mẫu hợp lệ {total['valid_samples']}/{total['samples']}. "
            f"Chiếu được lên poster {total['mapped_samples']}/{total['samples']}."
        ),
        f"- Bias mô tả X, Y (mm) = ({number(total['mean_x_mm'])}, {number(total['mean_y_mm'])}).",
        (
            f"- Sai số bán kính trung bình {number(total['mean_mm'], ' mm')} và {number(total['mean_deg'], '°')}. "
            f"P95 {number(total['p95_mm'], ' mm')}."
        ),
        (
            f"- RMS giữa hai mẫu liên tiếp trong fixation {number(total['rms_s2s_mm'], ' mm')}. "
            f"Trung bình RMS góc của GV {number(total['mean_gv_rms_deg'], '°')}."
        ),
        "",
        (
            "Các số đo sai số chỉ dùng fixation ghép được. Ghép theo khoảng cách có thể bỏ sót sai số lớn hoặc "
            "nhầm target. Kiểm tra all_fixations.csv và ảnh assignment từng vòng."
        ),
        "",
        "## Trừ bias trên vòng giữ lại",
        "",
        (
            f"Train {result['train_rounds']} (n={model['n']}), test {result['test_rounds']} (n={b['n']}). "
            "Mỗi fixation có cùng trọng số. Tỷ lệ âm nghĩa là sai số tăng."
        ),
        "",
        "| Chỉ số | Gốc (mm) | Đã trừ (mm) | Cải thiện |",
        "|---|---:|---:|---:|",
    ]
    for key in b["before_mm"]:
        lines.append(
            f"| {key} | {number(b['before_mm'][key])} | {number(b['after_mm'][key])} | "
            f"{number(b['improvement_pct'][key], '%')} |"
        )
    lines += [
        "",
        "## Kiểm tra Gaussian",
        "",
        f"Ước lượng trên train — {model['status']}. Tỷ lệ nằm trong ellipse trên test",
        "",
    ]
    for p in LEVELS:
        value = result["test_coverage"][str(p)]
        lines.append(f"- Danh nghĩa {p:.0%}, thực tế " + ("—" if value is None else f"{value:.1%}"))
    lines += [
        "",
        (
            "Đối chiếu Q–Q, phân bố khoảng cách Mahalanobis và bias từng target. "
            "Độ phủ lệch danh nghĩa, đuôi dài hoặc bias thay đổi theo vị trí là lý do cần thận trọng. "
            "Chưa thể kết luận phân phối chuẩn. Dùng phân vị thực nghiệm khi mô hình không phù hợp."
        ),
        "",
        "## Lưu ý",
        "",
    ]
    if timing["nominal"]:
        lines.append("- Intrinsics danh nghĩa. Ước lượng mm và góc phụ thuộc giả định này.")
    for role, stats in timing.get("streams", {}).items():
        lines.append(
            f"- {role} — {stats['actual_fps']:.1f} FPS, thiếu {stats['seq_gaps']} frame theo seq, "
            f"{stats['duplicates']} frame trùng, {stats['failures']} lỗi đọc."
        )
    if b["n"] < 30:
        lines.append("- Tập test nhỏ hoặc thiếu. Độ phủ đuôi phân phối chưa đáng tin cậy.")
    if result["status"] != "ok":
        lines.append("- Thiếu quan sát train hoặc test để đánh giá correction.")
    if rounds.order_violation.any():
        lines.append("- Có vòng ghép sai thứ tự dự kiến. Kiểm tra per_round_metrics.csv.")
    if rounds.status.ne("processed").any():
        lines.append("- Có vòng không đủ dữ liệu hoặc không ghép được. Xem cột status.")
    lines += [
        (
            "- Các vòng cùng người và cùng lần đeo kính có thể tương quan. "
            "Kết quả chưa đại diện cho người khác hoặc lần đeo khác."
        ),
        "",
    ]
    lines.extend(f"![{p.stem}](figures/{p.name})\n" for p in sorted((run / "figures").glob("*.png")))
    (run / "report.md").write_text("\n".join(lines), encoding="utf8")
