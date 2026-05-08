"""
Entry point: python run_app.py
Equivalent to: streamlit run src/web_app/app.py
"""
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "src/web_app/app.py"],
        check=True,
    )
