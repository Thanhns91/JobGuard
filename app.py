"""
JobGuard — Root Application Launcher
Allows running 'streamlit run app.py' directly from the root repository directory.
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(BASE_DIR, "Real-Fake-Job-Detection-main")

if os.path.isdir(APP_DIR):
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    os.chdir(APP_DIR)
    target_script = os.path.join(APP_DIR, "app.py")
    globals()["__file__"] = target_script
    with open(target_script, "r", encoding="utf-8") as f:
        code = compile(f.read(), target_script, "exec")
        exec(code, globals())
else:
    # If already inside the project directory
    import app
