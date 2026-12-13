"""Shared presentation helpers for the existing Streamlit interface."""
import html
import json
import math
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from .routes import canonical_route

APP_STYLES = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")


def clean_display_val(val, default="—"):
    """
    Format dataframe/dictionary value cleanly without raw 'nan', 'None', 'Missing', or HTML entities.
    """
    if val is None or pd.isna(val):
        return default
    s = html.unescape(str(val)).strip()
    s = re.sub(r'\s+', ' ', s)
    if s.lower() in ("nan", "none", "null", "missing", ""):
        return default
    return s

def format_location_val(val, default=None):
    """
    Clean comma-separated EMSCAD location strings (e.g. 'NZ, , Auckland' -> 'NZ, Auckland').
    """
    c = clean_display_val(val, default=None)
    if not c:
        return default
    parts = [p.strip() for p in c.split(",") if p.strip()]
    return ", ".join(parts) if parts else default

def format_emp_label(emp_val):
    """
    Translate employment type into clear, user-friendly bilingual label.
    """
    c = clean_display_val(emp_val, default="Chưa rõ")
    emp_map = {
        "Full-time": "Toàn thời gian (Full-time)",
        "Part-time": "Bán thời gian (Part-time)",
        "Contract": "Hợp đồng (Contract)",
        "Temporary": "Tạm thời (Temporary)",
        "Other": "Hình thức khác (Other)",
        "Internship": "Thực tập (Internship)"
    }
    return emp_map.get(c, c)

def clean_html(text: str) -> str:
    return re.sub(r'^[ \t]+', '', text, flags=re.MULTILINE)

def format_text_for_display(val):
    if pd.isna(val) or val is None or str(val).strip() == "" or str(val).strip().lower() == "nan":
        return '<span style="color:#94A3B8; font-style:italic;">Chưa cung cấp thông tin</span>'
    content = html.escape(html.unescape(str(val))).replace('\n', '<br>')
    return f'<div style="font-size:14px; line-height:1.65; color:#334155; max-height:220px; overflow-y:auto; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">{content}</div>'

def inject_seo_meta(title: str, desc: str, canonical_path: str):
    canonical_path = canonical_route(canonical_path)
    seo_key = (title, desc, canonical_path)
    if st.session_state.get("_last_seo_key") == seo_key:
        return
    st.session_state["_last_seo_key"] = seo_key
    schema_ld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": "JobGuard — Hệ thống nhận diện tin tuyển dụng giả mạo",
        "alternateName": "JobGuard",
        "applicationCategory": "SecurityApplication",
        "operatingSystem": "All modern browsers",
        "description": desc,
        "offers": {
            "@type": "Offer",
            "price": "0",
            "priceCurrency": "USD"
        },
        "author": {
            "@type": "Organization",
            "name": "JobGuard AI Research Team"
        }
    }
    schema_json = json.dumps(schema_ld, ensure_ascii=False)

    js_title = json.dumps(title, ensure_ascii=False).replace("<", "\\u003c")
    js_desc = json.dumps(desc, ensure_ascii=False).replace("<", "\\u003c")
    js_path = json.dumps(canonical_path).replace("<", "\\u003c")
    js_schema = json.dumps(schema_json).replace("<", "\\u003c")
    html_code = f"""
    <script>
      (function() {{
        try {{
          window.parent.document.title = {js_title};

          let metaDesc = window.parent.document.querySelector('meta[name="description"]');
          if (!metaDesc) {{
            metaDesc = window.parent.document.createElement('meta');
            metaDesc.name = 'description';
            window.parent.document.head.appendChild(metaDesc);
          }}
          metaDesc.content = {js_desc};

          let linkCan = window.parent.document.querySelector('link[rel="canonical"]');
          if (!linkCan) {{
            linkCan = window.parent.document.createElement('link');
            linkCan.rel = 'canonical';
            window.parent.document.head.appendChild(linkCan);
          }}
          linkCan.href = window.parent.location.origin + {js_path};

          let schemaText = {js_schema};
          let scriptLd = window.parent.document.getElementById('jobguard-schema-ld');
          if (!scriptLd) {{
            scriptLd = window.parent.document.createElement('script');
            scriptLd.id = 'jobguard-schema-ld';
            scriptLd.type = 'application/ld+json';
            window.parent.document.head.appendChild(scriptLd);
          }}
          scriptLd.textContent = schemaText;
        }} catch(e) {{
          console.debug('SEO inject notice:', e);
        }}
      }})();
    </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(html_code, height=1, width="stretch")
    else:
        from streamlit.components.v1 import html as iframe_html
        iframe_html(html_code, height=0, width=0)

def render_gauge_svg(score: float) -> str:
    clamped_score = max(-5.0, min(5.0, score))
    normalized = (clamped_score + 5.0) / 10.0
    needle_angle = -90.0 + (normalized * 180.0)
    angle_rad = math.radians(needle_angle)
    cx, cy, r = 160, 134, 82
    nx = cx + r * math.sin(angle_rad)
    ny = cy - r * math.cos(angle_rad)
    tx1, ty1 = 160, 16
    tx2, ty2 = 160, 32

    return f"""<div style="display:flex; justify-content:center; align-items:center; width:100%;"><svg width="310" height="205" viewBox="0 0 320 212" style="max-width:100%; height:auto;" fill="none" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="gaugeGrad" x1="40" y1="134" x2="280" y2="134" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#16A34A"/><stop offset="35%" stop-color="#84CC16"/><stop offset="52%" stop-color="#FACC15"/><stop offset="72%" stop-color="#F97316"/><stop offset="100%" stop-color="#DC2626"/></linearGradient></defs><path d="M 40 134 A 120 120 0 0 1 280 134" stroke="#E2E8F0" stroke-width="18" stroke-linecap="round"/><path d="M 40 134 A 120 120 0 0 1 280 134" stroke="url(#gaugeGrad)" stroke-width="18" stroke-linecap="round"/><line x1="{tx1}" y1="{ty1}" x2="{tx2}" y2="{ty2}" stroke="#0F172A" stroke-width="2" stroke-linecap="round"/><text x="34" y="154" text-anchor="middle" font-size="12" font-weight="700" fill="#15803D">Tin thật</text><text x="286" y="154" text-anchor="middle" font-size="12" font-weight="700" fill="#B91C1C">Tin giả</text><line x1="{cx}" y1="{cy}" x2="{nx:.2f}" y2="{ny:.2f}" stroke="#0F172A" stroke-width="3.5" stroke-linecap="round"/><circle cx="{cx}" cy="{cy}" r="7.5" fill="#0F172A"/><circle cx="{cx}" cy="{cy}" r="3" fill="#FFFFFF"/><text x="160" y="176" text-anchor="middle" font-size="26" font-weight="800" fill="#0F172A">{score:.4f}</text><text x="160" y="198" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">Decision Score</text></svg></div>"""

def render_contributions_html(items, is_fake=False):
    if not items:
        return "<p style='font-size:13.5px; color:#64748B; padding:10px 0;'>Không có đặc trưng đáng chú ý trong nhóm này.</p>"
    max_val = max(abs(x.get('contribution', 0.001)) for x in items) if items else 1.0
    if max_val < 0.0001:
        max_val = 1.0
    bar_color = "#EF4444" if is_fake else "#10B981"
    rows_html = ""
    for it in items[:6]:
        feat = it.get('display', it.get('feature', ''))
        f_type = it.get('type', 'text')
        contrib = it.get('contribution', 0.0)
        pct = min(100, int((abs(contrib) / max_val) * 100))
        tag_badge = '<span style="flex-shrink:0; background:#F1F5F9; color:#475569; font-size:10.5px; font-weight:700; padding:2px 6px; border-radius:4px; font-family:monospace; margin-right:6px;">Thông tin bổ sung</span>' if f_type == 'metadata' else '<span style="flex-shrink:0; background:#EFF6FF; color:#2563EB; font-size:10.5px; font-weight:700; padding:2px 6px; border-radius:4px; font-family:monospace; margin-right:6px;">Từ khóa</span>'
        rows_html += f"""<div style="margin-bottom:10px;"><div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:3px; font-size:13px;"><div style="display:flex; align-items:center; min-width:0; flex:1;">{tag_badge}<span style="font-weight:600; color:#1E293B; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; display:block; min-width:0;">{html.escape(str(feat))}</span></div><div style="flex-shrink:0; font-weight:700; font-family:monospace; color:{bar_color}; font-size:13px;">{contrib:+.4f}</div></div><div style="height:5px; background:#F1F5F9; border-radius:3px; overflow:hidden;"><div style="height:100%; width:{pct}%; background:{bar_color}; border-radius:3px;"></div></div></div>"""
    return f"""<div style="padding:6px 0;">{rows_html}</div>"""

def render_safety_checklist():
    steps = [
        ("Xác minh nhà tuyển dụng", "Tìm tin trên trang tuyển dụng chính thức của công ty hoặc gọi số liên hệ trên website của họ."),
        ("Tránh chuyển tiền", "Dừng lại nếu được yêu cầu đặt cọc giữ chỗ, đóng phí hồ sơ hoặc ứng tiền mua thiết bị."),
        ("Bảo vệ thông tin cá nhân", "Giữ kín mã OTP. Chỉ cung cấp giấy tờ tùy thân sau khi đã xác minh người nhận và mục đích sử dụng.")
    ]
    items_html = ""
    for title, desc in steps:
        items_html += f"""<div style="margin-bottom:12px; padding-left:12px; border-left:3px solid #2563EB;"><div style="font-weight:700; color:#0F172A; font-size:13.5px; margin-bottom:2px;">{title}</div><div style="font-size:12.5px; color:#475569; line-height:1.5;">{desc}</div></div>"""
    return f"""<div class="jg-card" style="margin-top:16px; border-left:4px solid #2563EB;"><div class="jg-card-title"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.5" style="margin-right:8px;"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path><polyline points="9 12 12 15 16 10"></polyline></svg>Tôi nên làm gì tiếp theo? — Các bước hành động xác minh cho người tìm việc</div>{items_html}</div>"""
