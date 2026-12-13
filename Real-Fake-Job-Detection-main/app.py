import html
import logging
import math
import os
import re
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader import RAW_DATA_PATH, read_raw_dataset, resource_signature
from src.job_input import detect_vietnamese, parse_raw_job_posting
from src.prediction import DEFAULT_MODEL_PATH, load_artifacts, predict_job
from src.ui_helpers import (
    APP_STYLES,
    clean_display_val,
    clean_html,
    format_emp_label,
    format_location_val,
    format_text_for_display,
    inject_seo_meta,
    render_gauge_svg,
    render_safety_checklist,
)

LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="JobGuard — Dashboard Sàng Lọc Tin Tuyển Dụng",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner=False)
def get_artifacts(signature):
    return load_artifacts(signature[0])


@st.cache_data(show_spinner=False)
def load_raw_dataset(signature):
    return read_raw_dataset(signature[0])


@st.cache_data(show_spinner=False)
def get_home_preview_prediction(data_sig, model_sig):
    frame = load_raw_dataset(data_sig)
    real_rows = frame[frame["fraudulent"] == 0]
    sample_row = real_rows.iloc[0].to_dict() if not real_rows.empty else frame.iloc[0].to_dict()
    return sample_row, predict_job(sample_row, model_path=model_sig[0])


@st.cache_data(show_spinner=False)
def filter_explore_df(data_sig, q_search: str, q_label: str, q_emp: str):
    filtered_df = load_raw_dataset(data_sig)
    if q_search.strip():
        s = q_search.strip().lower()
        mask = (
            filtered_df["title"].astype(str).str.lower().str.contains(s, regex=False, na=False)
            | filtered_df["description"].astype(str).str.lower().str.contains(s, regex=False, na=False)
            | filtered_df["company_profile"].astype(str).str.lower().str.contains(s, regex=False, na=False)
            | filtered_df["industry"].astype(str).str.lower().str.contains(s, regex=False, na=False)
            | filtered_df["location"].astype(str).str.lower().str.contains(s, regex=False, na=False)
        )
        filtered_df = filtered_df[mask]

    if q_label == "real":
        filtered_df = filtered_df[filtered_df["fraudulent"] == 0]
    elif q_label == "fake":
        filtered_df = filtered_df[filtered_df["fraudulent"] == 1]

    if q_emp != "Tất cả hình thức":
        filtered_df = filtered_df[filtered_df["employment_type"] == q_emp]

    return filtered_df


def fmt_int(num: int) -> str:
    return f"{int(num):,}".replace(",", ".")


def fmt_pct(part: int, total: int) -> str:
    if not total:
        return "0,00%"
    return f"{(part / total) * 100:.2f}%".replace(".", ",")


try:
    with st.spinner("Đang khởi tạo mô hình phân tích..."):
        artifacts = get_artifacts(resource_signature(DEFAULT_MODEL_PATH))
except Exception:
    LOGGER.exception("Unable to load the prediction pipeline")
    st.error("Bộ phân tích tạm thời chưa sẵn sàng. Vui lòng thử tải lại trang hoặc kiểm tra tệp mô hình.")
    st.stop()

try:
    df_raw = load_raw_dataset(resource_signature(RAW_DATA_PATH))
except Exception:
    LOGGER.exception("Unable to load job postings")
    st.error("Dữ liệu EMSCAD tạm thời chưa sẵn sàng. Vui lòng kiểm tra tệp dữ liệu gốc.")
    st.stop()

encoder = artifacts["encoder"]
metadata_cols = list(artifacts["metadata_cols"])
text_cols = list(artifacts["text_cols"])
category_map = {col: [str(c) for c in cats] for col, cats in zip(metadata_cols, encoder.categories_)}

model_obj = artifacts["model"]
model_name = type(model_obj).__name__
model_c = getattr(model_obj, "C", "—")
model_cw = getattr(model_obj, "class_weight", "—")
model_intercept = float(model_obj.intercept_[0]) if hasattr(model_obj, "intercept_") else None
tfidf_dim = artifacts.get("tfidf_dim", len(artifacts["tfidf_names"]))
encoder_dim = artifacts.get("encoder_dim", len(artifacts["encoder_names"]))
feature_dim = artifacts.get("feature_dim", tfidf_dim + encoder_dim)
ngram_range = getattr(artifacts["tfidf"], "ngram_range", (1, 2))
n_text_cols = len(text_cols)
n_meta_cols = len(metadata_cols)
dataset_filename = RAW_DATA_PATH.name
model_filename = os.path.basename(DEFAULT_MODEL_PATH)

TEXT_FIELD_BINDINGS = (
    ("title", "in_title"),
    ("company_profile", "in_profile"),
    ("description", "in_desc"),
    ("requirements", "in_req"),
    ("benefits", "in_ben"),
)
CATEGORICAL_META_SPECS = (
    ("employment_type", "in_emp", "Hình thức làm việc:"),
    ("required_experience", "in_exp", "Kinh nghiệm yêu cầu:"),
    ("required_education", "in_edu", "Trình độ học vấn:"),
    ("industry", "in_ind", "Ngành nghề:"),
    ("function", "in_func", "Lĩnh vực công việc:"),
)
META_FACTOR_PREFIX_LABELS = {
    "required_experience_": "Kinh nghiệm: ",
    "required_education_": "Học vấn: ",
    "employment_type_": "Hình thức: ",
    "industry_": "Ngành: ",
    "function_": "Lĩnh vực: ",
}
PAGE_SIZE_OPTIONS = (10, 20, 50)


def get_default_category(col: str) -> str:
    opts = category_map.get(col, ["Missing"])
    return "Missing" if "Missing" in opts else (opts[0] if opts else "")


def sanitize_cat(col: str, val) -> str:
    opts = category_map.get(col, ["Missing"])
    s = str(val).strip() if val is not None and not pd.isna(val) else ""
    return s if s in opts else get_default_category(col)


def empty_check_job() -> dict:
    job = {col: "" for col in text_cols}
    for col in metadata_cols:
        if col in ("has_company_logo", "has_questions"):
            job[col] = "Unknown"
        else:
            job[col] = get_default_category(col)
    return job


def _normalize_binary_meta(val, yes_label: str, no_label: str):
    if val == 1 or str(val) == "1" or val in ("Có", yes_label):
        return 1, yes_label
    if val == 0 or str(val) == "0" or val in ("Không", no_label):
        return 0, no_label
    return "Unknown", "Không rõ / Chưa xác định"


def set_check_job(sample_dict: dict, new_run: bool = False):
    if new_run:
        st.session_state["check_run_id"] = st.session_state.get("check_run_id", 0) + 1

    logo_val, logo_str = _normalize_binary_meta(
        sample_dict.get("has_company_logo"), "Có logo công ty", "Không có logo công ty"
    )
    quest_val, quest_str = _normalize_binary_meta(
        sample_dict.get("has_questions"), "Có câu hỏi sàng lọc", "Không có câu hỏi sàng lọc"
    )

    clean_dict = {
        "title": html.unescape(str(sample_dict.get("title", "") or "")),
        "company_profile": html.unescape(str(sample_dict.get("company_profile", "") or "")),
        "description": html.unescape(str(sample_dict.get("description", "") or "")),
        "requirements": html.unescape(str(sample_dict.get("requirements", "") or "")),
        "benefits": html.unescape(str(sample_dict.get("benefits", "") or "")),
        "has_company_logo": logo_val,
        "has_questions": quest_val,
        "employment_type": sanitize_cat("employment_type", sample_dict.get("employment_type")),
        "required_experience": sanitize_cat("required_experience", sample_dict.get("required_experience")),
        "required_education": sanitize_cat("required_education", sample_dict.get("required_education")),
        "industry": sanitize_cat("industry", sample_dict.get("industry")),
        "function": sanitize_cat("function", sample_dict.get("function")),
    }

    st.session_state.check_data = clean_dict.copy()
    for cd_k, sk in TEXT_FIELD_BINDINGS:
        st.session_state[sk] = clean_dict.get(cd_k, "")

    rid = st.session_state.get("check_run_id", 0)
    st.session_state[f"in_logo_{rid}"] = logo_str
    st.session_state[f"in_quest_{rid}"] = quest_str
    for cd_k, prefix, _ in CATEGORICAL_META_SPECS:
        st.session_state[f"{prefix}_{rid}"] = clean_dict.get(cd_k, get_default_category(cd_k))


def format_raw_posting_text(job_dict: dict) -> str:
    sections = []
    if job_dict.get("title"):
        sections.append(f"Position: {job_dict['title']}")
    if job_dict.get("company_profile"):
        sections.append(f"About Us:\n{job_dict['company_profile']}")
    if job_dict.get("description"):
        sections.append(f"Job Description:\n{job_dict['description']}")
    if job_dict.get("requirements"):
        sections.append(f"Requirements:\n{job_dict['requirements']}")
    if job_dict.get("benefits"):
        sections.append(f"Benefits:\n{job_dict['benefits']}")
    return "\n\n".join(sections).strip()


def reset_checker_state():
    set_check_job(empty_check_job(), new_run=True)
    st.session_state["in_raw_text"] = ""
    st.session_state["raw_text_area"] = ""
    st.session_state["pasted_job"] = {}
    st.session_state["last_prediction"] = None
    st.session_state["loaded_ems_meta"] = None
    st.session_state["checker_error"] = ""


def reset_meta_only():
    neutral = empty_check_job()
    new_rid = st.session_state.get("check_run_id", 0) + 1
    st.session_state["check_run_id"] = new_rid
    st.session_state[f"in_logo_{new_rid}"] = "Không rõ / Chưa xác định"
    st.session_state[f"in_quest_{new_rid}"] = "Không rõ / Chưa xác định"
    for cd_k, prefix, _ in CATEGORICAL_META_SPECS:
        st.session_state[f"{prefix}_{new_rid}"] = neutral.get(cd_k, get_default_category(cd_k))
    for mk in metadata_cols:
        st.session_state.check_data[mk] = neutral[mk]


def _sync_meta_from_widgets():
    rid = st.session_state.get("check_run_id", 0)
    logo_choice = st.session_state.get(f"in_logo_{rid}", "Không rõ / Chưa xác định")
    quest_choice = st.session_state.get(f"in_quest_{rid}", "Không rõ / Chưa xác định")
    st.session_state.check_data["has_company_logo"] = (
        1 if logo_choice == "Có logo công ty" else (0 if logo_choice == "Không có logo công ty" else "Unknown")
    )
    st.session_state.check_data["has_questions"] = (
        1 if quest_choice == "Có câu hỏi sàng lọc" else (0 if quest_choice == "Không có câu hỏi sàng lọc" else "Unknown")
    )
    for cd_k, prefix, _ in CATEGORICAL_META_SPECS:
        if f"{prefix}_{rid}" in st.session_state:
            st.session_state.check_data[cd_k] = sanitize_cat(cd_k, st.session_state[f"{prefix}_{rid}"])


def on_raw_text_change():
    raw_txt = st.session_state.get("raw_text_area", "").strip()
    st.session_state["in_raw_text"] = raw_txt
    st.session_state["loaded_ems_meta"] = None
    st.session_state["checker_error"] = ""
    if not raw_txt:
        st.session_state["pasted_job"] = {}
        set_check_job(empty_check_job(), new_run=True)
        return
    parsed = parse_raw_job_posting(raw_txt, category_map)
    st.session_state["pasted_job"] = parsed
    set_check_job(parsed, new_run=True)


def run_analysis_callback():
    mode = st.session_state.get("input_mode", "Dán toàn bộ tin")
    if mode == "Dán toàn bộ tin":
        raw_txt = st.session_state.get("raw_text_area", "").strip()
        if raw_txt != st.session_state.get("in_raw_text", ""):
            on_raw_text_change()
        cur_pasted = st.session_state.get("pasted_job", {})
        if not raw_txt or not (cur_pasted.get("title", "").strip() and cur_pasted.get("description", "").strip()):
            st.session_state["checker_error"] = "Hãy dán nội dung có cả tiêu đề (dòng đầu) và mô tả công việc (từ dòng tiếp theo)."
            return
        _sync_meta_from_widgets()
        payload = st.session_state.check_data.copy()
        for text_k in text_cols:
            payload[text_k] = cur_pasted.get(text_k, "")
        set_check_job(payload, new_run=False)
        st.session_state["checker_error"] = ""
        st.session_state["last_prediction"] = predict_job(st.session_state.check_data, artifacts=artifacts)
    else:
        for cd_k, sk in TEXT_FIELD_BINDINGS:
            if sk in st.session_state:
                st.session_state.check_data[cd_k] = st.session_state[sk]
        t_val = st.session_state.check_data.get("title", "").strip()
        d_val = st.session_state.check_data.get("description", "").strip()
        if not t_val or not d_val:
            st.session_state["checker_error"] = "Hãy nhập cả tiêu đề công việc và mô tả công việc."
            return
        _sync_meta_from_widgets()
        raw_synced = format_raw_posting_text(st.session_state.check_data)
        st.session_state["in_raw_text"] = raw_synced
        st.session_state["raw_text_area"] = raw_synced
        st.session_state["pasted_job"] = st.session_state.check_data.copy()
        st.session_state["checker_error"] = ""
        st.session_state["last_prediction"] = predict_job(st.session_state.check_data, artifacts=artifacts)


def _clear_url_job_param():
    if "job_id" in st.query_params:
        del st.query_params["job_id"]
    st.session_state.pop("_applied_url_job", None)


def open_explore_detail(job_id: int):
    st.session_state.selected_explore_job = int(job_id)
    st.session_state["_applied_url_job"] = str(job_id)
    st.query_params["job_id"] = str(job_id)


def close_explore_detail():
    st.session_state.selected_explore_job = None
    _clear_url_job_param()


def load_emscad_job_and_predict(job_ref):
    if isinstance(job_ref, (int, float)):
        matched = df_raw[df_raw["job_id"] == int(job_ref)]
        if matched.empty:
            return
        job_row = matched.iloc[0].to_dict()
    else:
        job_row = job_ref
    logo_raw = job_row.get("has_company_logo")
    quest_raw = job_row.get("has_questions")
    sample_dict = {
        "title": html.unescape(str(job_row.get("title", ""))) if pd.notna(job_row.get("title")) else "",
        "company_profile": html.unescape(str(job_row.get("company_profile", ""))) if pd.notna(job_row.get("company_profile")) else "",
        "description": html.unescape(str(job_row.get("description", ""))) if pd.notna(job_row.get("description")) else "",
        "requirements": html.unescape(str(job_row.get("requirements", ""))) if pd.notna(job_row.get("requirements")) else "",
        "benefits": html.unescape(str(job_row.get("benefits", ""))) if pd.notna(job_row.get("benefits")) else "",
        "has_company_logo": int(logo_raw) if pd.notna(logo_raw) else "Unknown",
        "has_questions": int(quest_raw) if pd.notna(quest_raw) else "Unknown",
        "employment_type": str(job_row.get("employment_type", "Missing")) if pd.notna(job_row.get("employment_type")) else "Missing",
        "required_experience": str(job_row.get("required_experience", "Missing")) if pd.notna(job_row.get("required_experience")) else "Missing",
        "required_education": str(job_row.get("required_education", "Missing")) if pd.notna(job_row.get("required_education")) else "Missing",
        "industry": str(job_row.get("industry", "Missing")) if pd.notna(job_row.get("industry")) else "Missing",
        "function": str(job_row.get("function", "Missing")) if pd.notna(job_row.get("function")) else "Missing",
    }
    set_check_job(sample_dict, new_run=True)
    raw_joined = format_raw_posting_text(st.session_state.check_data)
    st.session_state["in_raw_text"] = raw_joined
    st.session_state["raw_text_area"] = raw_joined
    st.session_state["pasted_job"] = st.session_state.check_data.copy()
    st.session_state["input_mode"] = "Nhập từng phần"
    st.session_state["checker_error"] = ""
    _clear_url_job_param()
    st.session_state["active_section"] = "check"
    st.session_state["loaded_ems_meta"] = {
        "job_id": int(job_row.get("job_id")),
        "fraudulent": int(job_row.get("fraudulent")),
        "sig": (st.session_state.check_data["title"].strip(), st.session_state.check_data["description"].strip()),
    }
    st.session_state["last_prediction"] = predict_job(st.session_state.check_data, artifacts=artifacts)


def edit_checked_job():
    st.session_state["last_prediction"] = None


def set_active_section(section_key: str):
    if section_key != "explore":
        _clear_url_job_param()
    st.session_state["active_section"] = section_key


def toggle_sidebar():
    st.session_state["sidebar_collapsed"] = not st.session_state.get("sidebar_collapsed", False)


def reset_explore_page():
    st.session_state.explore_page_num = 1
    st.session_state.selected_explore_job = None
    _clear_url_job_param()


def reset_explore_filters():
    st.session_state.explore_search_kw = ""
    st.session_state.explore_filter_label = "all"
    st.session_state.explore_filter_emp = "Tất cả hình thức"
    reset_explore_page()


def _format_factor_label(item: dict) -> str:
    ftype = item.get("type", "text")
    feat = str(item.get("feature", ""))
    if ftype == "text":
        prefix = "Cụm từ" if " " in feat else "Từ đơn"
        return f'{prefix} "{feat}"'
    if feat == "has_company_logo_1":
        return "Có logo công ty"
    if feat == "has_company_logo_0":
        return "Không có logo công ty"
    if feat == "has_questions_1":
        return "Có câu hỏi sàng lọc ứng viên"
    if feat == "has_questions_0":
        return "Không có câu hỏi sàng lọc"
    for col, short_name in META_FACTOR_PREFIX_LABELS.items():
        if feat.startswith(col):
            val = feat[len(col):]
            return f"{short_name}Thiếu thông tin" if val == "Missing" else val
    return str(item.get("display", feat))


def render_kpi_strip_html() -> str:
    return clean_html(
        f"""
        <div class="jg-kpi-strip">
          <div class="jg-kpi-cell">
            <div class="jg-kpi-label">Tổng tin dữ liệu</div>
            <div class="jg-kpi-val">{fmt_int(total_records)}</div>
            <div class="jg-kpi-meta">Nguồn: {html.escape(dataset_filename)}</div>
          </div>
          <div class="jg-kpi-cell">
            <div class="jg-kpi-label">Tin thật (Class 0)</div>
            <div class="jg-kpi-val is-pos">{fmt_int(real_records)}</div>
            <div class="jg-kpi-meta">{fmt_pct(real_records, total_records)} tổng bản ghi</div>
          </div>
          <div class="jg-kpi-cell">
            <div class="jg-kpi-label">Tin giả (Class 1)</div>
            <div class="jg-kpi-val is-neg">{fmt_int(fake_records)}</div>
            <div class="jg-kpi-meta">{fmt_pct(fake_records, total_records)} nhãn gian lận</div>
          </div>
          <div class="jg-kpi-cell">
            <div class="jg-kpi-label">Đặc trưng mô hình</div>
            <div class="jg-kpi-val is-accent">{fmt_int(feature_dim)}</div>
            <div class="jg-kpi-meta">{fmt_int(tfidf_dim)} TF-IDF + {fmt_int(encoder_dim)} One-Hot</div>
          </div>
        </div>
        """
    )


def _build_factor_rows_html(items: list, skip_missing_meta: bool = False) -> str:
    rows = []
    for it in items:
        feat = str(it.get("feature", ""))
        if skip_missing_meta and it.get("type") == "metadata" and feat.endswith("_Missing"):
            continue
        label = html.escape(_format_factor_label(it))
        contrib = float(it.get("contribution", 0.0))
        rows.append(f"<tr><td>{label}</td><td>{contrib:+.4f}</td></tr>")
        if len(rows) >= 5:
            break
    if not rows:
        return "<tr><td style='color:#64748B;'>Không có đặc trưng nổi bật</td><td style='color:#64748B;'>—</td></tr>"
    return "".join(rows)


def _build_highlight_pills_html(job: dict, real_contribs: list, fake_contribs: list, has_vn: bool) -> str:
    check_svg = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6"><polyline points="20 6 9 17 4 12"></polyline></svg>'
    warn_svg = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>'

    pos_pills = []
    title_val = job.get("title", "").strip()
    if title_val:
        short_title = title_val[:34] + ("..." if len(title_val) > 34 else "")
        pos_pills.append(f'<span class="jg-pill is-pos">{check_svg}{html.escape(short_title)}</span>')
    if job.get("has_company_logo") == 1:
        pos_pills.append(f'<span class="jg-pill is-pos">{check_svg}Có logo công ty</span>')
    if job.get("required_education", "Missing") != "Missing":
        pos_pills.append(f'<span class="jg-pill is-pos">{check_svg}{html.escape(str(job["required_education"]))}</span>')
    for it in real_contribs:
        if len(pos_pills) >= 5:
            break
        if it.get("type") == "text" and not has_vn:
            pos_pills.append(f'<span class="jg-pill is-pos">{check_svg}{html.escape(str(it.get("feature", "")))}</span>')

    neg_pills = []
    if not job.get("company_profile", "").strip():
        neg_pills.append(f'<span class="jg-pill is-neg">{warn_svg}Thiếu giới thiệu công ty</span>')
    if job.get("has_company_logo") == 0:
        neg_pills.append(f'<span class="jg-pill is-neg">{warn_svg}Không có logo</span>')
    for it in fake_contribs:
        if len(neg_pills) >= 4:
            break
        if it.get("type") == "text" and not has_vn:
            neg_pills.append(f'<span class="jg-pill is-neg">{warn_svg}{html.escape(str(it.get("feature", "")))}</span>')
        elif it.get("type") == "metadata":
            neg_pills.append(f'<span class="jg-pill is-neg">{warn_svg}{html.escape(_format_factor_label(it))}</span>')

    if not pos_pills and not neg_pills:
        return '<div style="font-size:13px; color:#64748B;">Chưa trích xuất được từ khóa nổi bật.</div>'
    return f'<div class="jg-pill-wrap">{"".join(pos_pills)}{"".join(neg_pills)}</div>'


def _build_quick_summary_html(job: dict, real_contribs: list, fake_contribs: list, is_fake: bool, has_vn: bool) -> str:
    check_svg = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#16A34A" stroke-width="2.6" style="flex-shrink:0; margin-top:3px;"><rect x="3" y="3" width="18" height="18" rx="4" fill="#16A34A" stroke="none"/><polyline points="7 12.5 10.5 16 17 9" stroke="#FFFFFF" stroke-width="2.4"/></svg>'
    warn_svg = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" style="flex-shrink:0; margin-top:3px;"><path d="M12 3L2 20h20L12 3z" fill="#DC2626"/><line x1="12" y1="9" x2="12" y2="14" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"/><circle cx="12" cy="17.2" r="1.2" fill="#FFFFFF"/></svg>'

    pos_lines = []
    if job.get("has_company_logo") == 1:
        pos_lines.append("Có logo công ty")
    if job.get("company_profile", "").strip():
        pos_lines.append("Có phần giới thiệu doanh nghiệp")
    if job.get("required_education", "Missing") != "Missing":
        pos_lines.append(f"Có yêu cầu học vấn rõ ràng ({html.escape(str(job['required_education']))})")
    if job.get("industry", "Missing") != "Missing":
        pos_lines.append(f"Có thông tin ngành nghề cụ thể ({html.escape(str(job['industry']))})")
    if not pos_lines:
        for it in real_contribs[:2]:
            if not (it.get("type") == "metadata" and str(it.get("feature", "")).endswith("_Missing")):
                if it.get("type") == "text" and has_vn:
                    continue
                pos_lines.append(html.escape(_format_factor_label(it)))

    risk_lines = []
    if not job.get("company_profile", "").strip():
        risk_lines.append("Thiếu thông tin giới thiệu công ty")
    if job.get("has_company_logo") == 0:
        risk_lines.append("Không có logo doanh nghiệp")
    if job.get("has_questions") == 0:
        risk_lines.append("Không có câu hỏi sàng lọc ứng viên")
    for it in fake_contribs:
        if len(risk_lines) >= 3:
            break
        if it.get("type") == "text" and not has_vn:
            risk_lines.append(f'Xuất hiện cụm từ rủi ro: "{html.escape(str(it.get("feature", "")))}"')
        elif it.get("type") == "metadata":
            lbl = _format_factor_label(it)
            if lbl not in risk_lines:
                risk_lines.append(html.escape(lbl))

    lead = (
        "<strong>Tin tuyển dụng có dấu hiệu rủi ro vì:</strong>"
        if is_fake
        else "<strong>Tin tuyển dụng này được đánh giá là đáng tin cậy vì:</strong>"
    )
    parts = [f'<div style="font-size:13.5px; color:#0F172A; margin-bottom:4px;">{lead}</div>']
    if pos_lines:
        pos_html = "".join(f"<li>{check_svg}<span>{x}</span></li>" for x in pos_lines[:3])
        parts.append(f'<ul class="jg-summary-list">{pos_html}</ul>')
    if risk_lines:
        parts.append('<div style="font-size:13.5px; font-weight:700; color:#0F172A; margin:10px 0 4px 0;">Một số yếu tố làm tăng rủi ro:</div>')
        risk_html = "".join(f"<li>{warn_svg}<span>{x}</span></li>" for x in risk_lines[:3])
        parts.append(f'<ul class="jg-summary-list">{risk_html}</ul>')
    return "".join(parts)


PAGE_HEADER_ICONS = {
    "explore": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"></ellipse>'
        '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path>'
        '</svg>'
    ),
    "check": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="11" cy="11" r="8"></circle>'
        '<line x1="21" y1="21" x2="16.65" y2="16.65"></line>'
        '</svg>'
    ),
    "guide": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"></path>'
        '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"></path>'
        '</svg>'
    ),
}


def render_page_header_html(icon_key: str, title: str, subtitle: str) -> str:
    """Render an aligned icon + title header matching sidebar navigation icons."""
    icon_svg = PAGE_HEADER_ICONS.get(icon_key, "")
    return f"""
    <div class="jg-header-row">
      <div class="jg-header-titlebar">
        <div class="jg-header-icon">{icon_svg}</div>
        <h1 class="jg-page-title">{html.escape(title)}</h1>
      </div>
      <p class="jg-page-sub">{html.escape(subtitle)}</p>
    </div>
    """


# Session state defaults
if "active_section" not in st.session_state:
    st.session_state.active_section = "home"
if "sidebar_collapsed" not in st.session_state:
    st.session_state.sidebar_collapsed = False
if "check_run_id" not in st.session_state:
    st.session_state.check_run_id = 0
if "check_data" not in st.session_state:
    st.session_state.check_data = empty_check_job()
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "loaded_ems_meta" not in st.session_state:
    st.session_state.loaded_ems_meta = None
if "input_mode" not in st.session_state:
    st.session_state.input_mode = "Dán toàn bộ tin"
if "checker_error" not in st.session_state:
    st.session_state.checker_error = ""
if "selected_explore_job" not in st.session_state:
    st.session_state.selected_explore_job = None
if "explore_page_num" not in st.session_state:
    st.session_state.explore_page_num = 1

url_job = st.query_params.get("job_id")
if url_job is not None and st.session_state.get("_applied_url_job") != str(url_job):
    try:
        st.session_state.selected_explore_job = int(url_job)
        st.session_state.active_section = "explore"
        st.session_state["_applied_url_job"] = str(url_job)
    except Exception:
        pass

st.markdown(clean_html(f"<style>{APP_STYLES}</style>"), unsafe_allow_html=True)

total_records = len(df_raw)
fake_records = int((df_raw["fraudulent"] == 1).sum())
real_records = total_records - fake_records
is_sb_collapsed = st.session_state.get("sidebar_collapsed", False)

nav_items = [
    ("home", "Trang chủ"),
    ("explore", "Khám phá tin tuyển dụng"),
    ("check", "Kiểm tra tin tuyển dụng"),
    ("guide", "Hướng dẫn sử dụng"),
]
nav_label_map = dict(nav_items)
current_sec = st.session_state.active_section

# -----------------------------------------------------------------
# NAVY LEFT SIDEBAR NAVBAR (EXPANDED OR ICON RAIL)
# -----------------------------------------------------------------
with st.sidebar:
    if is_sb_collapsed:
        st.markdown(
            clean_html(
                """
                <div class="jg-sb-rail-brand">
                  <div class="jg-sb-rail-badge" title="JobGuard">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="1.6">
                      <path d="M12 2L4 5.5v6c0 5.2 3.4 9.9 8 11.2 4.6-1.3 8-6 8-11.2v-6L12 2z"></path>
                      <polyline points="8.5 12 11 14.5 16 9.5" fill="none" stroke="#1E3A8A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"></polyline>
                    </svg>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            clean_html(
                """
                <div class="jg-sb-brand-center">
                  <div class="jg-sb-shield-badge">
                    <svg width="28" height="28" viewBox="0 0 24 24" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="1.6">
                      <path d="M12 2L4 5.5v6c0 5.2 3.4 9.9 8 11.2 4.6-1.3 8-6 8-11.2v-6L12 2z"></path>
                      <polyline points="8.5 12 11 14.5 16 9.5" fill="none" stroke="#1E3A8A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"></polyline>
                    </svg>
                  </div>
                  <div class="jg-sb-brand-title">JobGuard</div>
                  <p class="jg-sb-brand-desc">Công cụ hỗ trợ nhận diện tin tuyển dụng giả mạo</p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    for sec_key, sec_label in nav_items:
        st.button(
            sec_label,
            key=f"sb_nav_{sec_key}",
            type="primary" if current_sec == sec_key else "secondary",
            use_container_width=not is_sb_collapsed,
            help=sec_label if is_sb_collapsed else None,
            on_click=set_active_section,
            args=(sec_key,),
        )

    if not is_sb_collapsed:
        st.markdown(
            clean_html(
                f"""
                <div class="jg-sb-footer-meta">
                  <div>Mô hình: <strong>{html.escape(model_name)}</strong></div>
                  <div>Tham số: <strong>C={html.escape(str(model_c))}, {html.escape(str(model_cw))}</strong></div>
                  <div>Đặc trưng: <strong>{fmt_int(feature_dim)}</strong> ({fmt_int(tfidf_dim)} + {fmt_int(encoder_dim)})</div>
                  <div>Dữ liệu: <strong>{fmt_int(total_records)}</strong> bản ghi</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------
# TOP BAR WITH SIDEBAR COLLAPSE/EXPAND TOGGLE [|]
# -----------------------------------------------------------------
tb_c1, tb_c2 = st.columns([0.07, 0.93], gap="small")
with tb_c1:
    st.button(
        " ",
        key="btn_toggle_sidebar",
        help="Mở rộng thanh điều hướng" if is_sb_collapsed else "Thu gọn thanh điều hướng",
        on_click=toggle_sidebar,
    )
with tb_c2:
    page_title_txt = nav_label_map.get(current_sec, "Trang chủ")
    st.markdown(
        clean_html(
            f"""
            <div class="jg-topbar-crumb">
              <span class="jg-topbar-page">{html.escape(page_title_txt)}</span>
              <span class="jg-topbar-sep">·</span>
              <span class="jg-topbar-sub">Hệ thống sàng lọc tin tuyển dụng JobGuard</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------
# 1. TRANG CHỦ (RÚT GỌN + 3 KPI + EXPANDER THÔNG TIN KỸ THUẬT)
# -----------------------------------------------------------------
if st.session_state.active_section == "home":
    _, preview_pred = get_home_preview_prediction(
        resource_signature(RAW_DATA_PATH),
        resource_signature(DEFAULT_MODEL_PATH),
    )
    pv_score = preview_pred["decision_score"]
    pv_is_fake = preview_pred["prediction"] == 1
    pv_verdict_cls = "is-fake" if pv_is_fake else "is-real"
    pv_verdict_txt = "Khả năng cao là TIN GIẢ" if pv_is_fake else "Khả năng cao là TIN THẬT"
    pv_badge_txt = "Rủi ro cao" if pv_is_fake else "Đáng tin cậy"

    pv_rows_html = []
    for it in preview_pred.get("real_contributions", [])[:2]:
        if it.get("type") == "metadata" and str(it.get("feature", "")).endswith("_Missing"):
            continue
        pv_rows_html.append(
            f'<div class="jg-preview-row is-pos"><span>{html.escape(_format_factor_label(it))}</span><span>{float(it["contribution"]):+.4f}</span></div>'
        )
    for it in preview_pred.get("fake_contributions", [])[:1]:
        pv_rows_html.append(
            f'<div class="jg-preview-row is-neg"><span>{html.escape(_format_factor_label(it))}</span><span>{float(it["contribution"]):+.4f}</span></div>'
        )

    hero_left, hero_right = st.columns([1.36, 1.0], gap="medium")
    with hero_left:
        st.markdown(
            clean_html(
                """
                <div class="jg-home-kicker">TỔNG QUAN HỆ THỐNG</div>
                <h1 class="jg-home-headline">
                  Kiểm tra nhanh độ tin cậy của <span class="jg-home-accent">tin tuyển dụng</span>
                </h1>
                <p class="jg-home-sub">
                  Phân tích nội dung mô tả công việc và thông tin doanh nghiệp để phát hiện sớm dấu hiệu bất thường, giúp ứng viên kiểm chứng minh bạch trước khi nộp hồ sơ.
                </p>
                """
            ),
            unsafe_allow_html=True,
        )
        cta_c1, cta_c2 = st.columns([1.0, 1.0], gap="small")
        with cta_c1:
            st.button(
                "Kiểm tra tin tuyển dụng",
                type="primary",
                use_container_width=True,
                key="btn_home_check",
                on_click=set_active_section,
                args=("check",),
            )
        with cta_c2:
            st.button(
                f"Khám phá {fmt_int(total_records)} tin mẫu",
                use_container_width=True,
                key="btn_home_explore",
                on_click=set_active_section,
                args=("explore",),
            )

    with hero_right:
        pv_icon = (
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="#DC2626"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12" stroke="#FFFFFF" stroke-width="2.2"/><circle cx="12" cy="16" r="1.2" fill="#FFFFFF"/></svg>'
            if pv_is_fake
            else '<svg width="16" height="16" viewBox="0 0 24 24" fill="#16A34A"><circle cx="12" cy="12" r="10"/><polyline points="8 12.5 11 15.5 16.5 9.5" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round"/></svg>'
        )
        st.markdown(
            clean_html(
                f"""
                <div class="jg-preview-card">
                  <div class="jg-preview-top">
                    <span class="jg-preview-title">Ví dụ kết quả phân tích</span>
                    <span class="jg-preview-score-pill">Điểm: {pv_score:+.4f}</span>
                  </div>
                  <div class="jg-preview-verdict {pv_verdict_cls}">
                    <span style="display:inline-flex; align-items:center; gap:8px;">{pv_icon}{pv_verdict_txt}</span>
                    <span style="font-size:12px; font-weight:600;">{pv_badge_txt}</span>
                  </div>
                  {"".join(pv_rows_html)}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        clean_html(
            f"""
            <div class="jg-three-kpi-grid">
              <div class="jg-stat-tile">
                <div class="jg-stat-num">{fmt_int(total_records)}</div>
                <div class="jg-stat-lbl">Tổng tin dữ liệu</div>
                <div class="jg-stat-sub">Nguồn: {html.escape(dataset_filename)}</div>
              </div>
              <div class="jg-stat-tile">
                <div class="jg-stat-num">{fmt_pct(fake_records, total_records)}</div>
                <div class="jg-stat-lbl">Tỷ lệ tin giả (Class 1)</div>
                <div class="jg-stat-sub">{fmt_int(fake_records)} tin giả · {fmt_int(real_records)} tin thật</div>
              </div>
              <div class="jg-stat-tile">
                <div class="jg-stat-num is-accent">{fmt_int(feature_dim)}</div>
                <div class="jg-stat-lbl">Chiều đặc trưng mô hình</div>
                <div class="jg-stat-sub">{fmt_int(tfidf_dim)} TF-IDF · {fmt_int(encoder_dim)} One-Hot</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Thông tin kỹ thuật mô hình & dữ liệu (LinearSVC, TF-IDF, One-Hot Encoding)", expanded=False):
        st.markdown(
            f"""
            - **Mô hình phân loại:** `{html.escape(model_name)}` với tham số `C={html.escape(str(model_c))}`, `class_weight={html.escape(str(model_cw))}`.
            - **Đặc trưng văn bản:** `TF-IDF` (`ngram_range={ngram_range}`) trích xuất từ `{n_text_cols}` trường văn bản (`{fmt_int(tfidf_dim)}` chiều).
            - **Đặc trưng phân loại:** `One-Hot Encoding` mã hóa `{n_meta_cols}` trường metadata (`{fmt_int(encoder_dim)}` chiều), tổng cộng `{fmt_int(feature_dim)}` đặc trưng.
            - **Dữ liệu huấn luyện/đối chiếu:** `{html.escape(dataset_filename)}` gồm `{fmt_int(total_records)}` bản ghi (`{fmt_int(real_records)}` tin thật Class 0, `{fmt_int(fake_records)}` tin giả Class 1).
            """
        )

    st.markdown(
        clean_html(
            f"""
            <div class="jg-disclaimer-bar">
              <svg width="19" height="19" viewBox="0 0 24 24" fill="#D97706" style="flex-shrink:0;">
                <path d="M12 3L2 20h20L12 3z"></path>
                <line x1="12" y1="9" x2="12" y2="14" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"></line>
                <circle cx="12" cy="17.2" r="1.2" fill="#FFFFFF"></circle>
              </svg>
              <div><strong>Lưu ý:</strong> Kết quả phân loại dựa trên mô hình {html.escape(model_name)} và mang tính tham khảo học thuật, không thay thế việc xác minh pháp lý độc lập của doanh nghiệp trước khi ứng tuyển.</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------
# 2. KHÁM PHÁ TIN TUYỂN DỤNG (EMSCAD EXPLORER)
# -----------------------------------------------------------------
elif st.session_state.active_section == "explore":
    st.markdown(
        clean_html(
            render_page_header_html(
                "explore",
                "Khám phá tin tuyển dụng",
                f"Tra cứu và lọc {fmt_int(total_records)} bản ghi từ tập dữ liệu {dataset_filename}.",
            )
            + render_kpi_strip_html()
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        f_c1, f_c2, f_c3, f_c4 = st.columns([2.35, 1.5, 1.55, 1.2], gap="small")
        with f_c1:
            q_search = st.text_input(
                "Tìm kiếm:",
                placeholder="Tìm chức danh, công ty, kỹ năng, địa điểm...",
                label_visibility="collapsed",
                key="explore_search_kw",
                on_change=reset_explore_page,
            )
        with f_c2:
            label_opts = {
                "all": f"Tất cả ({fmt_int(total_records)})",
                "real": f"Tin thật ({fmt_int(real_records)})",
                "fake": f"Tin giả ({fmt_int(fake_records)})",
            }
            q_label = st.selectbox(
                "Loại tin:",
                list(label_opts.keys()),
                format_func=lambda k: label_opts[k],
                label_visibility="collapsed",
                key="explore_filter_label",
                on_change=reset_explore_page,
            )
        with f_c3:
            emp_unique = sorted([str(c) for c in df_raw["employment_type"].dropna().unique() if str(c).strip()])
            emp_opts = ["Tất cả hình thức"] + emp_unique
            q_emp = st.selectbox(
                "Hình thức:",
                emp_opts,
                format_func=lambda x: "Tất cả hình thức" if x == "Tất cả hình thức" else format_emp_label(x),
                label_visibility="collapsed",
                key="explore_filter_emp",
                on_change=reset_explore_page,
            )
        with f_c4:
            q_page_size = st.selectbox(
                "Số dòng:",
                list(PAGE_SIZE_OPTIONS),
                index=0,
                format_func=lambda x: f"{x} / trang",
                label_visibility="collapsed",
                key="explore_page_size",
                on_change=reset_explore_page,
            )

    filtered_df = filter_explore_df(resource_signature(RAW_DATA_PATH), q_search, q_label, q_emp)

    total_matches = len(filtered_df)
    total_pages = max(1, math.ceil(total_matches / q_page_size))
    if st.session_state.explore_page_num > total_pages:
        st.session_state.explore_page_num = 1
    current_page = st.session_state.explore_page_num
    start_idx = (current_page - 1) * q_page_size
    end_idx = min(start_idx + q_page_size, total_matches)
    page_data = filtered_df.iloc[start_idx:end_idx]

    col_mb1, col_mb2 = st.columns([3.5, 1.0])
    with col_mb1:
        visible_range = f"({fmt_int(start_idx + 1)}–{fmt_int(end_idx)})" if total_matches else ""
        st.markdown(
            f"<div style='font-size:13px; color:#475569; margin:4px 0 10px 0; font-variant-numeric:tabular-nums;'>"
            f"Tìm thấy <strong style='color:#1D4ED8;'>{fmt_int(total_matches)}</strong> bản ghi &middot; "
            f"Trang <strong>{fmt_int(current_page)}</strong>/{fmt_int(total_pages)} {visible_range}</div>",
            unsafe_allow_html=True,
        )
    with col_mb2:
        if q_search.strip() or q_label != "all" or q_emp != "Tất cả hình thức":
            st.button("Đặt lại bộ lọc", use_container_width=True, key="btn_reset_filters", on_click=reset_explore_filters)

    if total_matches > 0:
        compact_cols = [c for c in ["job_id", "title", "location", "employment_type", "fraudulent"] if c in page_data.columns]
        with st.expander("Bảng tóm tắt nhanh trang hiện tại (rút gọn cột)", expanded=False):
            st.dataframe(page_data[compact_cols], use_container_width=True, hide_index=True)

    if st.session_state.selected_explore_job is not None and total_matches > 0:
        sel_id = st.session_state.selected_explore_job
        matched_rows = df_raw[df_raw["job_id"] == sel_id]
        if not matched_rows.empty:
            jrow = matched_rows.iloc[0]
            jfraud = jrow.get("fraudulent") == 1
            with st.container(border=True):
                gt_badge = (
                    '<span style="background:#FEE2E2; color:#991B1B; border:1px solid #FCA5A5; font-size:12px; font-weight:700; padding:4px 10px; border-radius:6px;">Nhãn gốc: Tin giả (Class 1)</span>'
                    if jfraud
                    else '<span style="background:#DCFCE7; color:#166534; border:1px solid #86EFAC; font-size:12px; font-weight:700; padding:4px 10px; border-radius:6px;">Nhãn gốc: Tin thật (Class 0)</span>'
                )
                salary_txt = (
                    f" &middot; Lương: <strong>{html.escape(str(jrow.get('salary_range')))}</strong>"
                    if pd.notna(jrow.get("salary_range")) and clean_display_val(jrow.get("salary_range")) != "—"
                    else ""
                )
                st.markdown(
                    clean_html(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px; padding-bottom:12px; border-bottom:1px solid #E2E8F0; margin-bottom:12px;">
                          <div>
                            <span class="jg-record-badge">ID #{jrow.get('job_id')}</span>
                            <h3 style="font-size:18px; font-weight:700; color:#0F172A; margin:6px 0 4px 0;">{html.escape(clean_display_val(jrow.get('title'), 'Chưa có tiêu đề'))}</h3>
                            <div style="font-size:12.5px; color:#475569;">
                              {html.escape(format_location_val(jrow.get('location'), 'Chưa rõ địa điểm'))} &middot;
                              Ngành: <strong>{html.escape(clean_display_val(jrow.get('industry'), 'Chưa phân loại'))}</strong>{salary_txt}
                            </div>
                          </div>
                          <div>{gt_badge}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                det_left, det_right = st.columns([2.2, 1.0], gap="medium")
                with det_left:
                    st.markdown("<strong>Giới thiệu công ty:</strong>", unsafe_allow_html=True)
                    st.markdown(format_text_for_display(jrow.get("company_profile")), unsafe_allow_html=True)
                    st.markdown("<div style='height:8px;'></div><strong>Mô tả công việc:</strong>", unsafe_allow_html=True)
                    st.markdown(format_text_for_display(jrow.get("description")), unsafe_allow_html=True)
                    st.markdown("<div style='height:8px;'></div><strong>Yêu cầu ứng viên:</strong>", unsafe_allow_html=True)
                    st.markdown(format_text_for_display(jrow.get("requirements")), unsafe_allow_html=True)
                    st.markdown("<div style='height:8px;'></div><strong>Quyền lợi:</strong>", unsafe_allow_html=True)
                    st.markdown(format_text_for_display(jrow.get("benefits")), unsafe_allow_html=True)

                with det_right:
                    st.markdown(
                        clean_html(
                            f"""
                            <div class="jg-kv-well" style="margin-bottom:12px;">
                              <div class="jg-kv-row"><span class="jg-kv-k">Hình thức</span><span class="jg-kv-v">{html.escape(format_emp_label(jrow.get('employment_type')))}</span></div>
                              <div class="jg-kv-row"><span class="jg-kv-k">Kinh nghiệm</span><span class="jg-kv-v">{html.escape(clean_display_val(jrow.get('required_experience')))}</span></div>
                              <div class="jg-kv-row"><span class="jg-kv-k">Học vấn</span><span class="jg-kv-v">{html.escape(clean_display_val(jrow.get('required_education')))}</span></div>
                              <div class="jg-kv-row"><span class="jg-kv-k">Lĩnh vực</span><span class="jg-kv-v">{html.escape(clean_display_val(jrow.get('function')))}</span></div>
                              <div class="jg-kv-row"><span class="jg-kv-k">Logo</span><span class="jg-kv-v">{'Có' if jrow.get('has_company_logo') == 1 else 'Không'}</span></div>
                              <div class="jg-kv-row"><span class="jg-kv-k">Câu hỏi sàng lọc</span><span class="jg-kv-v">{'Có' if jrow.get('has_questions') == 1 else 'Không'}</span></div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Phân tích bằng AI",
                        type="primary",
                        use_container_width=True,
                        key="btn_load_det",
                        on_click=load_emscad_job_and_predict,
                        args=(int(jrow.get("job_id")),),
                    )
                    st.button(
                        "Đóng chi tiết",
                        use_container_width=True,
                        key="btn_close_det",
                        on_click=close_explore_detail,
                    )

    if total_matches == 0:
        st.info("Không có bản ghi phù hợp với bộ lọc hiện tại.")
    else:
        for _, row in page_data.iterrows():
            jid = row.get("job_id")
            jtitle = clean_display_val(row.get("title"), "Chưa có tiêu đề")
            jfraud = row.get("fraudulent") == 1
            raw_desc = clean_display_val(row.get("description"), "Chưa có mô tả chi tiết.")
            clean_desc = re.sub(r"\s+", " ", raw_desc).strip()
            if len(clean_desc) > 175:
                clean_desc = clean_desc[:175].rsplit(" ", 1)[0] + "..."

            accent_color = "#DC2626" if jfraud else "#16A34A"
            badge_html = (
                '<span style="background:#FEE2E2; color:#991B1B; border:1px solid #FCA5A5; font-size:11.5px; font-weight:700; padding:2px 8px; border-radius:4px;">Tin giả (Class 1)</span>'
                if jfraud
                else '<span style="background:#DCFCE7; color:#166534; border:1px solid #86EFAC; font-size:11.5px; font-weight:700; padding:2px 8px; border-radius:4px;">Tin thật (Class 0)</span>'
            )
            meta_parts = [format_emp_label(row.get("employment_type"))]
            ind_txt = clean_display_val(row.get("industry"), None)
            if ind_txt:
                meta_parts.append(ind_txt)
            loc_txt = format_location_val(row.get("location"), None)
            if loc_txt:
                meta_parts.append(loc_txt)
            meta_parts.append("Có logo" if row.get("has_company_logo") == 1 else "Thiếu logo")

            with st.container(border=True):
                c_left, c_right = st.columns([4.0, 1.15], gap="medium")
                with c_left:
                    st.markdown(
                        clean_html(
                            f"""
                            <div style="border-left:3.5px solid {accent_color}; padding-left:12px;">
                              <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px; flex-wrap:wrap;">
                                {badge_html}
                                <span style="font-family:monospace; font-size:11.5px; font-weight:700; color:#475569;">ID #{jid}</span>
                                <span style="font-size:12px; color:#64748B;">{' &middot; '.join(html.escape(p) for p in meta_parts)}</span>
                              </div>
                              <div style="font-size:15.5px; font-weight:700; color:#0F172A; margin-bottom:4px;">{html.escape(jtitle)}</div>
                              <div style="font-size:13px; color:#475569; line-height:1.45;">{html.escape(clean_desc)}</div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
                with c_right:
                    st.button(
                        "Xem chi tiết",
                        key=f"btn_v_{jid}",
                        use_container_width=True,
                        on_click=open_explore_detail,
                        args=(int(jid),),
                    )
                    st.button(
                        "Phân tích AI",
                        key=f"btn_c_{jid}",
                        type="primary",
                        use_container_width=True,
                        on_click=load_emscad_job_and_predict,
                        args=(int(jid),),
                    )

        if total_pages > 1:
            p_c1, p_c2, p_c3 = st.columns([1.2, 2.6, 1.2])
            with p_c1:
                if st.button("← Trang trước", disabled=(current_page <= 1), use_container_width=True, key="btn_prev_pg"):
                    st.session_state.explore_page_num = max(1, current_page - 1)
                    st.rerun()
            with p_c2:
                st.markdown(
                    f"<div style='text-align:center; font-size:13px; font-weight:600; color:#475569; padding-top:8px;'>"
                    f"Trang {fmt_int(current_page)} / {fmt_int(total_pages)}</div>",
                    unsafe_allow_html=True,
                )
            with p_c3:
                if st.button("Trang sau →", disabled=(current_page >= total_pages), use_container_width=True, key="btn_next_pg"):
                    st.session_state.explore_page_num = min(total_pages, current_page + 1)
                    st.rerun()

# -----------------------------------------------------------------
# 3. KIỂM TRA TIN TUYỂN DỤNG (2 TAB + KIỂM TRA KẾT QUẢ PARSE + RESULT VIEW)
# -----------------------------------------------------------------
elif st.session_state.active_section == "check":
    st.markdown(
        clean_html(
            render_page_header_html(
                "check",
                "Kiểm tra tin tuyển dụng",
                f"Hệ thống ứng dụng mô hình học máy {model_name} để hỗ trợ phân loại tin tuyển dụng dựa trên {n_text_cols} trường văn bản và {n_meta_cols} siêu dữ liệu.",
            )
        ),
        unsafe_allow_html=True,
    )

    if not st.session_state.last_prediction:
        with st.container(border=True):
            loaded_meta = st.session_state.get("loaded_ems_meta")
            if loaded_meta:
                st.caption(f"Đang xem bản ghi EMSCAD #{loaded_meta['job_id']}")

            tab_raw, tab_part = st.tabs(["Dán toàn bộ tin", "Nhập từng phần"])

            with tab_raw:
                st.session_state["input_mode"] = "Dán toàn bộ tin"
                if "raw_text_area" not in st.session_state:
                    st.session_state["raw_text_area"] = st.session_state.get("in_raw_text", "")
                raw_input_text = st.text_area(
                    "Nội dung tin tuyển dụng (nên dùng tiếng Anh để đạt độ chuẩn xác cao nhất)",
                    height=200,
                    placeholder=(
                        "Dán tiêu đề (dòng đầu) và nội dung mô tả công việc vào đây...\n\n"
                        "Ví dụ:\n"
                        "Position: Marketing Specialist\n"
                        "About Us: ...\n"
                        "Job Description: ..."
                    ),
                    key="raw_text_area",
                    on_change=on_raw_text_change,
                )
                if raw_input_text.strip() and detect_vietnamese(raw_input_text):
                    st.markdown(
                        '<div class="jg-notice-warn"><strong>Phát hiện tiếng Việt:</strong> Mô hình huấn luyện trên dữ liệu tiếng Anh (EMSCAD), bạn nên dịch nội dung sang tiếng Anh trước khi kiểm tra để kết quả chính xác hơn.</div>',
                        unsafe_allow_html=True,
                    )

                st.button(
                    "Phân tích nội dung tin",
                    key="btn_parse_raw_only",
                    on_click=on_raw_text_change,
                )

                parsed_job = st.session_state.get("pasted_job") or {}
                if parsed_job:
                    st.markdown("**Kiểm tra kết quả phân tích từ `parse_raw_job_posting()` trước khi dự đoán:**")
                    p_title = st.text_input(
                        "Tiêu đề đã bóc tách (Title)",
                        value=parsed_job.get("title", ""),
                        key="raw_parsed_title",
                    )
                    p_desc = st.text_area(
                        "Mô tả công việc đã bóc tách (Description)",
                        value=parsed_job.get("description", ""),
                        height=115,
                        key="raw_parsed_desc",
                    )
                    with st.expander("Xem & rà soát thêm các trường đã bóc tách (Profile / Requirements / Benefits)", expanded=False):
                        p_prof = st.text_area("Company Profile", value=parsed_job.get("company_profile", ""), height=75, key="raw_parsed_profile")
                        p_req = st.text_area("Requirements", value=parsed_job.get("requirements", ""), height=75, key="raw_parsed_req")
                        p_ben = st.text_area("Benefits", value=parsed_job.get("benefits", ""), height=75, key="raw_parsed_ben")

                    st.session_state["pasted_job"]["title"] = p_title
                    st.session_state["pasted_job"]["description"] = p_desc
                    st.session_state["pasted_job"]["company_profile"] = p_prof
                    st.session_state["pasted_job"]["requirements"] = p_req
                    st.session_state["pasted_job"]["benefits"] = p_ben

            with tab_part:
                st.session_state["input_mode"] = "Nhập từng phần"
                for cd_k, sk in TEXT_FIELD_BINDINGS:
                    if sk not in st.session_state:
                        st.session_state[sk] = st.session_state.check_data.get(cd_k, "")

                f_title = st.text_input(
                    "1. Tiêu đề công việc *",
                    placeholder="Ví dụ: Marketing Specialist, Software Engineer...",
                    key="in_title",
                )
                f_profile = st.text_area(
                    "2. Giới thiệu công ty",
                    placeholder="Thông tin doanh nghiệp, quy mô, địa chỉ, website...",
                    height=90,
                    key="in_profile",
                )
                f_desc = st.text_area(
                    "3. Mô tả công việc *",
                    placeholder="Chi tiết trách nhiệm, phạm vi công việc...",
                    height=125,
                    key="in_desc",
                )
                c_req, c_ben = st.columns(2, gap="small")
                with c_req:
                    f_req = st.text_area(
                        "4. Yêu cầu ứng viên",
                        placeholder="Kỹ năng, bằng cấp, kinh nghiệm...",
                        height=90,
                        key="in_req",
                    )
                with c_ben:
                    f_ben = st.text_area(
                        "5. Quyền lợi",
                        placeholder="Mức lương, bảo hiểm, đãi ngộ...",
                        height=90,
                        key="in_ben",
                    )

                st.session_state.check_data["title"] = f_title
                st.session_state.check_data["company_profile"] = f_profile
                st.session_state.check_data["description"] = f_desc
                st.session_state.check_data["requirements"] = f_req
                st.session_state.check_data["benefits"] = f_ben

                if loaded_meta and loaded_meta.get("sig") != (f_title.strip(), f_desc.strip()):
                    st.session_state["loaded_ems_meta"] = None

                if (f_title.strip() or f_desc.strip()) and (detect_vietnamese(f_title) or detect_vietnamese(f_desc)):
                    st.markdown(
                        '<div class="jg-notice-warn"><strong>Phát hiện tiếng Việt:</strong> Khuyến nghị dịch tiêu đề và mô tả sang tiếng Anh để mô hình phân tích từ khóa chính xác hơn.</div>',
                        unsafe_allow_html=True,
                    )

            with st.expander(f"Thông tin bổ sung ({n_meta_cols} siêu dữ liệu tùy chọn)", expanded=False):
                st.caption("Chỉ điền thêm những thông tin bạn biết; phần không rõ cứ giữ mặc định.")
                rid = st.session_state.get("check_run_id", 0)
                m_col1, m_col2 = st.columns(2, gap="small")
                with m_col1:
                    logo_opts = ["Không rõ / Chưa xác định", "Có logo công ty", "Không có logo công ty"]
                    _, def_logo = _normalize_binary_meta(
                        st.session_state.check_data.get("has_company_logo"),
                        "Có logo công ty",
                        "Không có logo công ty",
                    )
                    if st.session_state.get(f"in_logo_{rid}") not in logo_opts:
                        st.session_state[f"in_logo_{rid}"] = def_logo
                    st.radio("Logo công ty:", logo_opts, key=f"in_logo_{rid}")

                with m_col2:
                    quest_opts = ["Không rõ / Chưa xác định", "Có câu hỏi sàng lọc", "Không có câu hỏi sàng lọc"]
                    _, def_quest = _normalize_binary_meta(
                        st.session_state.check_data.get("has_questions"),
                        "Có câu hỏi sàng lọc",
                        "Không có câu hỏi sàng lọc",
                    )
                    if st.session_state.get(f"in_quest_{rid}") not in quest_opts:
                        st.session_state[f"in_quest_{rid}"] = def_quest
                    st.radio("Câu hỏi sàng lọc ứng viên:", quest_opts, key=f"in_quest_{rid}")

                active_cat_specs = [spec for spec in CATEGORICAL_META_SPECS if spec[0] in category_map]
                for idx, (cd_k, prefix, label) in enumerate(active_cat_specs):
                    target_col = m_col1 if idx % 2 == 0 else m_col2
                    with target_col:
                        opts = category_map[cd_k]
                        w_key = f"{prefix}_{rid}"
                        if st.session_state.get(w_key) not in opts:
                            st.session_state[w_key] = sanitize_cat(cd_k, st.session_state.check_data.get(cd_k))
                        st.session_state.check_data[cd_k] = st.selectbox(label, opts, key=w_key)

                st.button(
                    "Đặt lại thuộc tính về mặc định",
                    key="btn_reset_meta",
                    on_click=reset_meta_only,
                )

            if st.session_state.checker_error:
                st.error(st.session_state.checker_error)

            act_col1, act_col2 = st.columns([2.5, 1.0], gap="small")
            with act_col1:
                st.button(
                    "Kiểm tra tin",
                    type="primary",
                    use_container_width=True,
                    key="btn_analyze_job",
                    on_click=run_analysis_callback,
                )
            with act_col2:
                st.button(
                    "Xóa trắng",
                    type="secondary",
                    use_container_width=True,
                    key="btn_clear_checker",
                    on_click=reset_checker_state,
                )

    else:
        pred_res = st.session_state.last_prediction
        prediction = pred_res["prediction"]
        decision_score = pred_res["decision_score"]
        real_contribs = pred_res.get("real_contributions", [])
        fake_contribs = pred_res.get("fake_contributions", [])
        is_fake = prediction == 1

        job = st.session_state.check_data
        has_vietnamese = detect_vietnamese(
            " ".join(job.get(field, "") for field in ("title", "description", "company_profile", "requirements", "benefits"))
        )

        loaded_meta = st.session_state.get("loaded_ems_meta")
        if loaded_meta:
            gt_txt = "Tin giả (Class 1)" if loaded_meta["fraudulent"] == 1 else "Tin thật (Class 0)"
            st.caption(f"Đang đối chiếu bản ghi EMSCAD #{loaded_meta['job_id']} · Nhãn gốc: {gt_txt}")

        verdict_cls = "is-fake" if is_fake else "is-real"
        verdict_headline = (
            "Tin tuyển dụng có khả năng là GIẢ"
            if is_fake
            else "Tin tuyển dụng có khả năng là THẬT"
        )
        verdict_sub = (
            "Tin tuyển dụng xuất hiện nhiều dấu hiệu rủi ro giả mạo."
            if is_fake
            else "Tin tuyển dụng có dấu hiệu là tin thật."
        )
        circle_icon = (
            '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>'
            if is_fake
            else '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>'
        )
        shield_color = "#DC2626" if is_fake else "#16A34A"
        st.markdown(
            clean_html(
                f"""
                <div class="jg-verdict-banner {verdict_cls}">
                  <div class="jg-verdict-left">
                    <div class="jg-verdict-circle">{circle_icon}</div>
                    <div>
                      <div class="jg-verdict-kicker">KẾT QUẢ PHÂN LOẠI</div>
                      <div class="jg-verdict-headline">{verdict_headline}</div>
                      <div class="jg-verdict-sub">{verdict_sub}</div>
                    </div>
                  </div>
                  <div class="jg-verdict-shield-bg">
                    <svg width="64" height="64" viewBox="0 0 24 24" fill="{shield_color}">
                      <path d="M12 2L4 5.5v6c0 5.2 3.4 9.9 8 11.2 4.6-1.3 8-6 8-11.2v-6L12 2z"></path>
                      <polyline points="8.5 12 11 14.5 16 9.5" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"></polyline>
                    </svg>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        if has_vietnamese:
            st.markdown(
                '<div class="jg-notice-warn"><strong>Lưu ý ngôn ngữ:</strong> Nội dung có tiếng Việt nên từ khóa tiếng Anh không khớp hoàn toàn. Kết quả chỉ mang tính tham khảo bước đầu.</div>',
                unsafe_allow_html=True,
            )

        gauge_svg = render_gauge_svg(decision_score)
        st.markdown(
            clean_html(
                f"""
                <div class="jg-two-col-grid">
                  <div class="jg-panel-card">
                    <div class="jg-panel-card-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" stroke-width="2.2"><path d="M12 2a10 10 0 0 1 10 10h-2a8 8 0 0 0-16 0H2A10 10 0 0 1 12 2z"/><line x1="12" y1="12" x2="16" y2="8"/></svg>
                      <span>Mức độ rủi ro (theo Decision Score)</span>
                    </div>
                    {gauge_svg}
                  </div>
                  <div class="jg-panel-card">
                    <div class="jg-panel-card-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>
                      <span>Giải thích về Decision Score</span>
                    </div>
                    <ul class="jg-panel-list">
                      <li>Decision Score là giá trị đầu ra từ hàm quyết định của mô hình {html.escape(model_name)}, không phải xác suất.</li>
                      <li>Giá trị dương (&gt; 0) phản ánh mẫu nằm về phía lớp Tin giả (Lớp 1).</li>
                      <li>Giá trị âm (&lt; 0) phản ánh mẫu nằm về phía lớp Tin thật (Lớp 0).</li>
                    </ul>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        pos_rows_html = _build_factor_rows_html(real_contribs, skip_missing_meta=True)
        neg_rows_html = _build_factor_rows_html(fake_contribs, skip_missing_meta=False)
        st.markdown(
            clean_html(
                f"""
                <div class="jg-factors-wrap">
                  <div class="jg-panel-card-head" style="margin-bottom:12px;">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" stroke-width="2.2"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
                    <span>Các yếu tố ảnh hưởng đến kết quả dự đoán</span>
                  </div>
                  <div class="jg-factors-grid">
                    <div class="jg-factor-table-box">
                      <div class="jg-factor-head is-pos">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="#16A34A"><circle cx="12" cy="12" r="10"/><polyline points="8 12.5 11 15.5 16.5 9.5" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round"/></svg>
                        <span>Các yếu tố làm tăng độ tin cậy</span>
                      </div>
                      <table class="jg-factor-table is-pos">
                        <thead><tr><th>Đặc trưng</th><th>Đóng góp</th></tr></thead>
                        <tbody>{pos_rows_html}</tbody>
                      </table>
                    </div>
                    <div class="jg-factor-table-box">
                      <div class="jg-factor-head is-neg">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="#DC2626"><path d="M12 3L2 20h20L12 3z"/><line x1="12" y1="9" x2="12" y2="14" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"/><circle cx="12" cy="17.2" r="1.2" fill="#FFFFFF"/></svg>
                        <span>Các yếu tố làm tăng rủi ro</span>
                      </div>
                      <table class="jg-factor-table is-neg">
                        <thead><tr><th>Đặc trưng</th><th>Đóng góp</th></tr></thead>
                        <tbody>{neg_rows_html}</tbody>
                      </table>
                    </div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        pills_html = _build_highlight_pills_html(job, real_contribs, fake_contribs, has_vietnamese)
        quick_html = _build_quick_summary_html(job, real_contribs, fake_contribs, is_fake, has_vietnamese)
        st.markdown(
            clean_html(
                f"""
                <div class="jg-two-col-grid">
                  <div class="jg-panel-card">
                    <div class="jg-panel-card-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" stroke-width="2.2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>
                      <span>Nội dung nổi bật trong tin tuyển dụng</span>
                    </div>
                    {pills_html}
                  </div>
                  <div class="jg-panel-card">
                    <div class="jg-panel-card-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>
                      <span>Giải thích nhanh</span>
                    </div>
                    {quick_html}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            clean_html(
                f"""
                <div class="jg-disclaimer-bar">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="#D97706" style="flex-shrink:0;">
                    <path d="M12 3L2 20h20L12 3z"></path>
                    <line x1="12" y1="9" x2="12" y2="14" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"></line>
                    <circle cx="12" cy="17.2" r="1.2" fill="#FFFFFF"></circle>
                  </svg>
                  <div><strong>Lưu ý:</strong> Kết quả dựa trên mô hình {html.escape(model_name)} và chỉ mang tính tham khảo. Người dùng vẫn nên kiểm tra thông tin doanh nghiệp trước khi ứng tuyển.</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        act_res1, act_res2 = st.columns(2, gap="small")
        with act_res1:
            st.button(
                "Kiểm tra tin khác",
                type="primary",
                use_container_width=True,
                key="btn_clear_checker",
                on_click=reset_checker_state,
            )
        with act_res2:
            st.button(
                "Sửa nội dung đã nhập",
                use_container_width=True,
                key="btn_edit_checker",
                on_click=edit_checked_job,
            )

        with st.expander("Hướng dẫn xác minh an toàn khi ứng tuyển", expanded=False):
            st.markdown(clean_html(render_safety_checklist()), unsafe_allow_html=True)

# -----------------------------------------------------------------
# 4. HƯỚNG DẪN SỬ DỤNG
# -----------------------------------------------------------------
else:
    bias_str = f"{model_intercept:.5f}" if model_intercept is not None else "—"
    st.markdown(
        clean_html(
            f"""
            {render_page_header_html(
                "guide",
                "Hướng dẫn sử dụng",
                f"Quy trình kiểm tra tin tuyển dụng, các dấu hiệu lừa đảo cần cảnh giác và thông số thực tế từ mô hình {model_name}.",
            )}

            <div class="jg-fraud-grid">
              <div class="jg-fraud-card">
                <div class="jg-fraud-title">1. Yêu cầu nộp phí hoặc đặt cọc trước</div>
                <p class="jg-fraud-desc">Mọi yêu cầu đóng phí hồ sơ, tiền giữ chỗ, đồng phục hay mua tài liệu đào tạo đều là dấu hiệu lừa đảo điển hình.</p>
              </div>
              <div class="jg-fraud-card">
                <div class="jg-fraud-title">2. Lương cao bất thường so với yêu cầu</div>
                <p class="jg-fraud-desc">Các tin "việc nhẹ lương cao", nhập liệu tại nhà thu nhập cao không cần kinh nghiệm thường là bẫy tài chính.</p>
              </div>
              <div class="jg-fraud-card">
                <div class="jg-fraud-title">3. Email miễn phí &amp; kênh liên hệ ẩn danh</div>
                <p class="jg-fraud-desc">Doanh nghiệp chính thống thường dùng email theo tên miền riêng thay vì chỉ nhắn qua Telegram/Zalo hoặc Gmail cá nhân.</p>
              </div>
              <div class="jg-fraud-card">
                <div class="jg-fraud-title">4. Thiếu thông tin pháp nhân &amp; mô tả mơ hồ</div>
                <p class="jg-fraud-desc">Không có tên công ty, không có địa chỉ văn phòng, không logo và mô tả chung chung thiếu trách nhiệm công việc rõ ràng.</p>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    g_c1, g_c2 = st.columns(2, gap="medium")
    with g_c1:
        with st.container(border=True):
            st.markdown(
                f"""
                **Cách sử dụng Dashboard**
                - **Kiểm tra tin tuyển dụng:** Dán nội dung bài đăng bên ngoài (hoặc chọn **Nhập từng phần**) rồi bấm **Kiểm tra tin** để xem Decision Score và các yếu tố tác động.
                - **Siêu dữ liệu bổ sung:** Nếu không rõ logo, câu hỏi sàng lọc hoặc ngành nghề, giữ nguyên mặc định **Không rõ / Missing** để tránh làm lệch điểm.
                - **Khám phá tin tuyển dụng:** Tra cứu và lọc {fmt_int(total_records)} bản ghi từ `{dataset_filename}`, có thể bấm **Phân tích AI** trên từng bản ghi để đối chiếu với nhãn gốc.
                """
            )
    with g_c2:
        with st.container(border=True):
            st.markdown(
                f"""
                **Thông số đọc trực tiếp từ `{model_filename}`**
                - **Thuật toán:** `{model_name}` (`C={model_c}`, `class_weight={model_cw}`, `b = {bias_str}`).
                - **Không gian đặc trưng:** `{fmt_int(feature_dim)}` chiều (`{fmt_int(tfidf_dim)}` n-grams TF-IDF `{ngram_range[0]}–{ngram_range[1]}` từ `{n_text_cols}` trường văn bản + `{fmt_int(encoder_dim)}` biến One-Hot từ `{n_meta_cols}` siêu dữ liệu).
                - **Hàm quyết định:** $f(\\mathbf{{x}}) = \\mathbf{{w}}^T\\mathbf{{x}} + b$ — giá trị $> 0$ nghiêng về **Tin giả (Class 1)**, $< 0$ nghiêng về **Tin thật (Class 0)**.
                - **Tập dữ liệu đối chiếu:** `{dataset_filename}` gồm `{fmt_int(total_records)}` bản ghi (`{fmt_int(real_records)}` Class 0, `{fmt_int(fake_records)}` Class 1).
                """
            )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    st.markdown(clean_html(render_safety_checklist()), unsafe_allow_html=True)

inject_seo_meta(
    "JobGuard — Dashboard Sàng Lọc Tin Tuyển Dụng",
    f"Hệ thống ứng dụng mô hình {model_name} hỗ trợ phân loại tin tuyển dụng giả mạo.",
    "/",
)