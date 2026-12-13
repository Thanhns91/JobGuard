
import os
import re
import html
import joblib
import pandas as pd
import numpy as np
from threading import RLock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "fake_job_model.pkl")

COMMON_EXCLUDED_WORDS = {
    "of", "to", "on", "in", "is", "a", "the", "and", "for", "with"
}

_ARTIFACTS = None
_ARTIFACT_KEY = None
_ARTIFACT_LOCK = RLock()


def clean_text(value):
    if value is None or pd.isna(value):
        return ""
    text = str(value).lower()
    if text.strip() in ("", "nan"):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[([^\]]*)\]\(https?://[^)]*\)", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_artifacts(model_path=None):
    global _ARTIFACTS, _ARTIFACT_KEY

    path = os.path.realpath(model_path or DEFAULT_MODEL_PATH)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    stat = os.stat(path)
    key = (os.path.normcase(path), stat.st_mtime_ns, stat.st_size)

    with _ARTIFACT_LOCK:
        if _ARTIFACTS is None or _ARTIFACT_KEY != key:
            bundle = joblib.load(path)

            pipeline = bundle["model"]
            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps["model"]

            tfidf = preprocessor.named_transformers_["text"]
            encoder = preprocessor.named_transformers_["meta"]

            tfidf_names = tfidf.get_feature_names_out()
            encoder_names = encoder.get_feature_names_out(
                bundle["metadata_cols"]
            )

            _ARTIFACTS = {
                **bundle,
                "pipeline": pipeline,
                "preprocessor": preprocessor,
                "model": classifier,
                "tfidf": tfidf,
                "encoder": encoder,
                "tfidf_names": tfidf_names,
                "encoder_names": encoder_names,
                "tfidf_dim": len(tfidf_names),
                "encoder_dim": len(encoder_names),
                "feature_dim": len(tfidf_names) + len(encoder_names),
                "analyzer": tfidf.build_analyzer(),
                "coef": classifier.coef_[0]
            }
            _ARTIFACT_KEY = key

        return _ARTIFACTS


def format_metadata_display(feature_name, metadata_cols):
    for col in metadata_cols:
        prefix = col + "_"
        if feature_name.startswith(prefix):
            val = feature_name[len(prefix):]

            if col == "has_company_logo":
                return "Có logo công ty" if val == "1" else "Không có logo công ty"
            if col == "has_questions":
                return "Có câu hỏi sàng lọc ứng viên" if val == "1" else "Không có câu hỏi sàng lọc ứng viên"
            if col == "employment_type":
                return "Chưa cung cấp thông tin hình thức tuyển dụng" if val == "Missing" else f"Có sử dụng hình thức tuyển dụng {val}"
            if col == "required_experience":
                return "Chưa cung cấp thông tin kinh nghiệm" if val == "Missing" else f"Có yêu cầu kinh nghiệm {val}"
            if col == "required_education":
                return "Chưa cung cấp thông tin trình độ học vấn" if val == "Missing" else f"Có yêu cầu trình độ học vấn {val}"
            if col == "industry":
                return "Chưa cung cấp thông tin ngành nghề" if val == "Missing" else f"Ngành nghề: {val}"
            if col == "function":
                return "Chưa cung cấp thông tin lĩnh vực công việc" if val == "Missing" else f"Lĩnh vực công việc: {val}"

    return feature_name


def predict_job(job_data, model_path=None, artifacts=None):
    artifacts = artifacts or load_artifacts(model_path)

    text_cols = list(artifacts["text_cols"])
    metadata_cols = list(artifacts["metadata_cols"])

    cleaned = {
        col: clean_text(job_data.get(col, ""))
        for col in text_cols
    }

    combined_text = " ".join(
        cleaned[col] for col in text_cols if cleaned[col]
    )

    row = {"text": combined_text}

    for col in metadata_cols:
        val = job_data.get(col)
        if val is None or pd.isna(val) or str(val).strip() == "":
            row[col] = "Missing"
        elif isinstance(val, (int, float, np.integer, np.floating)):
            row[col] = str(int(val)) if float(val).is_integer() else str(val)
        else:
            row[col] = str(val).strip()

    input_df = pd.DataFrame(
        [row],
        columns=["text"] + metadata_cols
    )

    pipeline = artifacts["pipeline"]
    X = artifacts["preprocessor"].transform(input_df)

    prediction = int(pipeline.predict(input_df)[0])
    decision_score = float(pipeline.decision_function(input_df)[0])

    coef = artifacts["coef"]
    tfidf_dim = artifacts["tfidf_dim"]
    tfidf_names = artifacts["tfidf_names"]
    encoder_names = artifacts["encoder_names"]
    analyzer = artifacts["analyzer"]

    if hasattr(X, "getrow"):
        indices = X.getrow(0).indices
        values = X.getrow(0).data
    else:
        dense = np.asarray(X)[0]
        indices = np.flatnonzero(dense)
        values = dense[indices]

    field_ngrams = {
        col: set(analyzer(cleaned[col])) if cleaned[col] else set()
        for col in text_cols
    }

    real_contributions = []
    fake_contributions = []

    for idx, value in zip(indices, values):
        contribution = float(value * coef[idx])

        if contribution == 0:
            continue

        if idx < tfidf_dim:
            feature = str(tfidf_names[idx])
            is_bigram = " " in feature

            if not is_bigram and feature in COMMON_EXCLUDED_WORDS:
                continue

            display = (
                f"Cụm từ '{feature}'"
                if is_bigram else f"Từ đơn '{feature}'"
            )

            sources = [
                col for col in text_cols
                if feature in field_ngrams[col]
            ]

            item = {
                "type": "text",
                "feature": feature,
                "display": display,
                "contribution": contribution,
                "source_field": ", ".join(sources) if sources else None
            }

        else:
            meta_idx = idx - tfidf_dim
            feature = str(encoder_names[meta_idx])

            item = {
                "type": "metadata",
                "feature": feature,
                "display": format_metadata_display(
                    feature, metadata_cols
                ),
                "contribution": contribution,
                "source_field": None
            }

        if contribution > 0:
            fake_contributions.append(item)
        else:
            real_contributions.append(item)

    real_contributions.sort(
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )
    fake_contributions.sort(
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )

    return {
        "prediction": prediction,
        "decision_score": decision_score,
        "label": "Fake" if prediction == 1 else "Real",
        "feature_shape": X.shape,
        "real_contributions": real_contributions[:10],
        "fake_contributions": fake_contributions[:10]
    }
