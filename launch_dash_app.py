#!/usr/bin/env python3
"""
Simple launcher for the Dash evaluation app.
"""

import subprocess
import sys
import os

def main():
    """Launch the Dash evaluation app."""
    
    print("🚀 Starting Ellipse Detection Model Evaluator...")
    print("📊 Interactive web interface for model comparison")
    print("🌐 The app will open in your browser at http://localhost:8050")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 60)
    
    try:
        # Run the Dash app
        subprocess.run([
            sys.executable, "dash_evaluation_app.py",
            "--host", "127.0.0.1",
            "--port", "8050",
            "--debug"
        ])
    except KeyboardInterrupt:
        print("\n👋 Shutting down the evaluation app...")
    except Exception as e:
        print(f"❌ Error starting the app: {e}")
        print("💡 Make sure you have installed the requirements:")
        print("   pip install -r dash_requirements.txt")

if __name__ == "__main__":
    main()