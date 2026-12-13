from pathlib import Path

from fastapi import FastAPI
from streamlit import App, config

script_path = Path(__file__).resolve().parent / "Real-Fake-Job-Detection-main" / "app.py"
# Serve the packaged frontend when the Python host installs Streamlit in a vendor directory.
config.set_option("global.developmentMode", False)
streamlit_app = App(script_path)

app = FastAPI(lifespan=streamlit_app.lifespan(), docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/", streamlit_app)
