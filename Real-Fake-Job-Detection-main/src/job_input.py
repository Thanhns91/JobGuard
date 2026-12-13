"""Pure job-ad parsing and language checks; no model training."""
import re


def detect_vietnamese(text: str) -> bool:
    """
    Detect if the input text contains Vietnamese diacritics or common Vietnamese recruitment words.
    """
    if not text or not str(text).strip():
        return False
    vn_chars = re.compile(r'[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]', re.IGNORECASE)
    if len(vn_chars.findall(text)) >= 3:
        return True
    vn_keywords = {
        'tuyen', 'dung', 'nhan', 'vien', 'cong', 'viec', 'luong', 'kinh', 'nghiem',
        'yeu', 'cau', 'quyen', 'loi', 'tuyển', 'dụng', 'nhân', 'viên', 'việc', 'lương',
        'nghiệm', 'yêu', 'cầu', 'quyền', 'lợi', 'công', 'ty', 'thực', 'tập', 'chế', 'độ'
    }
    words = set(re.findall(r'\w+', text.lower()))
    return len(words.intersection(vn_keywords)) >= 2

def parse_raw_job_posting(raw_text: str, category_map: dict) -> dict:
    """
    Intelligent heuristic parser to extract fields from a single pasted job ad (Point 2).
    Extracts Title, Company Profile, Description, Requirements, Benefits,
    and infers metadata (Employment Type, Experience, Education, Industry, Function).
    """
    text = raw_text.strip()
    if not text:
        return {}

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return {}

    first_line = lines[0]
    cleaned_title = re.sub(
        r'^(?:Job\s*Title|Position|Title|Role|Vị\s*trí|Tuyển\s*dụng|Tiêu\s*đề)\s*[:\-]\s*',
        '',
        first_line,
        flags=re.IGNORECASE
    ).strip()
    if len(cleaned_title) > 120:
        cleaned_title = cleaned_title[:120]

    def _default_cat(col: str) -> str:
        opts = category_map.get(col, [])
        return 'Missing' if 'Missing' in opts else (opts[0] if opts else 'Missing')

    def _pick_supported_cat(col: str, candidate: str) -> str:
        opts = category_map.get(col, [])
        return candidate if not opts or candidate in opts else _default_cat(col)

    sections = {
        'title': cleaned_title,
        'company_profile': '',
        'description': '',
        'requirements': '',
        'benefits': '',
        'has_company_logo': 'Không rõ / Chưa xác định',
        'has_questions': 'Không rõ / Chưa xác định',
        'employment_type': _default_cat('employment_type'),
        'required_experience': _default_cat('required_experience'),
        'required_education': _default_cat('required_education'),
        'industry': _default_cat('industry'),
        'function': _default_cat('function'),
    }

    sec_patterns = [
        ('company_profile', r'(?:^|\n)\s*(?:about\s+(?:us|the\s+company|our\s+company)|company\s+profile|giới\s+thiệu\s+công\s+ty|về\s+chúng\s+tôi|thông\s+tin\s+công\s+ty)[ \t]*(?:[:\-][ \t]*|(?=\n|$))'),
        ('requirements', r'(?:^|\n)\s*(?:requirements|qualifications|what\s+we\s+are\s+looking\s+for|what\s+we\s+seek|yêu\s+cầu(?:\s+ứng\s+viên)?|tiêu\s+chuẩn|kỹ\s+năng(?:\s+cần\s+có)?)[ \t]*(?:[:\-][ \t]*|(?=\n|$))'),
        ('benefits', r'(?:^|\n)\s*(?:benefits|what\s+we\s+offer|perks|compensation|quyền\s+lợi(?:\s+được\s+hưởng)?|chế\s+độ|phúc\s+lợi|đãi\s+ngộ)[ \t]*(?:[:\-][ \t]*|(?=\n|$))'),
        ('description', r'(?:^|\n)\s*(?:job\s+description|description|responsibilities|duties|what\s+you\s+will\s+do|mô\s+tả\s+công\s+việc|trách\s+nhiệm|nhiệm\s+vụ)[ \t]*(?:[:\-][ \t]*|(?=\n|$))')
    ]

    matches = []
    for sec_name, pat in sec_patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            matches.append((m.start(), m.end(), sec_name))

    if matches:
        matches.sort(key=lambda x: x[0])
        first_match_start = matches[0][0]
        pre_text = text[:first_match_start].strip()
        pre_lines = [l.strip() for l in pre_text.splitlines() if l.strip()]
        if len(pre_lines) > 1:
            sections['description'] = '\n'.join(pre_lines[1:]).strip()

        for i, (start, end, sec_name) in enumerate(matches):
            next_start = matches[i + 1][0] if i + 1 < len(matches) else len(text)
            chunk = text[end:next_start].strip()
            if sections[sec_name]:
                sections[sec_name] += '\n\n' + chunk
            else:
                sections[sec_name] = chunk
    elif len(lines) > 1:
        sections['description'] = '\n'.join(lines[1:]).strip()

    # Metadata extraction constrained by fitted category_map values
    lower_text = text.lower()
    cat_rules = {
        'employment_type': [
            (r'\b(full[- ]?time|toàn\s*thời\s*gian)\b', 'Full-time'),
            (r'\b(part[- ]?time|bán\s*thời\s*gian)\b', 'Part-time'),
            (r'\b(contract|hợp\s*đồng)\b', 'Contract'),
            (r'\b(temporary|thời\s*vụ|tạm\s*thời)\b', 'Temporary'),
        ],
        'required_experience': [
            (r'\b(entry[- ]?level|fresh|mới\s*tốt\s*nghiệp|không\s*yêu\s*cầu\s*kinh\s*nghiệm)\b', 'Entry level'),
            (r'\b(director|giám\s*đốc|trưởng\s*bộ\s*phận)\b', 'Director'),
            (r'\b(executive|điều\s*hành)\b', 'Executive'),
            (r'\b(mid[- ]?senior|senior|lead|trưởng\s*nhóm|3[- ]?5\s*years|5\+\s*years)\b', 'Mid-Senior level'),
            (r'\b(associate)\b', 'Associate'),
        ],
        'required_education': [
            (r"\b(bachelor|b\.s|b\.a|cử\s*nhân|đại\s*học|university\s*degree)\b", "Bachelor's Degree"),
            (r'\b(master|m\.s|m\.a|thạc\s*sĩ|mba)\b', "Master's Degree"),
            (r'\b(doctorate|ph\.?d|tiến\s*sĩ)\b', 'Doctorate'),
            (r'\b(high\s*school|thpt|cấp\s*3|trung\s*học\s*phổ\s*thông)\b', 'High School or equivalent'),
            (r'\b(associate\s*degree|cao\s*đẳng)\b', 'Associate Degree'),
        ],
    }

    if re.search(r'\b(internship|intern|thực\s*tập|học\s*việc)\b', lower_text) and not re.search(r'\b(full[- ]?time)\b', lower_text):
        sections['required_experience'] = _pick_supported_cat('required_experience', 'Internship')

    for col, rules in cat_rules.items():
        if sections[col] != _default_cat(col):
            continue
        for pattern, candidate in rules:
            if re.search(pattern, lower_text):
                sections[col] = _pick_supported_cat(col, candidate)
                break

    for ind in category_map.get('industry', []):
        if ind != 'Missing' and len(ind) > 3 and ind.lower() in lower_text:
            sections['industry'] = ind
            break

    for func in category_map.get('function', []):
        if func != 'Missing' and len(func) > 3 and func.lower() in lower_text:
            sections['function'] = func
            break

    return sections
