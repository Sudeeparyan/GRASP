# Quick Verification Script
# Run: python verify_setup.py

import os
import sys


def check_file_exists(filepath, description):
    if os.path.exists(filepath):
        print(f"✅ {description}")
        return True
    else:
        print(f"❌ {description} - MISSING!")
        return False


def main():
    print("\n" + "=" * 60)
    print("  Research Demo - Setup Verification")
    print("=" * 60 + "\n")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    all_ok = True

    # Backend files
    print("📦 Backend Files:")
    backend_files = [
        ("backend/main.py", "FastAPI Main Application"),
        ("backend/config.py", "Configuration Module"),
        ("backend/requirements.txt", "Python Dependencies"),
        ("backend/.env.example", "Environment Template"),
        ("backend/services/unified_decision_service.py", "Unified Decision Service"),
        ("backend/services/llm_service.py", "LLM Service"),
        ("backend/services/isdt_service.py", "ISDT Service"),
        ("backend/services/mappo_service.py", "MAPPO Service"),
        ("backend/services/metrics_collector.py", "Metrics Collector"),
    ]

    for file, desc in backend_files:
        if not check_file_exists(os.path.join(base_dir, file), desc):
            all_ok = False

    print("\n📦 Frontend Files:")
    frontend_files = [
        ("frontend/package.json", "NPM Package Config"),
        ("frontend/vite.config.ts", "Vite Configuration"),
        ("frontend/tailwind.config.js", "Tailwind CSS Config"),
        ("frontend/tsconfig.json", "TypeScript Config"),
        ("frontend/index.html", "HTML Entry Point"),
        ("frontend/src/App.tsx", "Main React App"),
        ("frontend/src/types.ts", "TypeScript Types"),
        ("frontend/src/index.tsx", "React Entry Point"),
        ("frontend/src/index.css", "Global Styles"),
        ("frontend/src/components/ModelSelector.tsx", "Model Selection Component"),
        ("frontend/src/components/ControlPanel.tsx", "Control Panel Component"),
        ("frontend/src/components/SimulationCanvas.tsx", "Simulation Canvas"),
        ("frontend/src/components/MetricsPanel.tsx", "Metrics Panel"),
        ("frontend/src/components/ComparisonPanel.tsx", "Comparison Panel"),
        ("frontend/src/hooks/useResearchSimulation.ts", "Simulation Hook"),
    ]

    for file, desc in frontend_files:
        if not check_file_exists(os.path.join(base_dir, file), desc):
            all_ok = False

    print("\n📦 Startup Scripts:")
    scripts = [
        ("start_demo.bat", "Main Launcher"),
        ("backend/start_backend.bat", "Backend Launcher"),
        ("frontend/start_frontend.bat", "Frontend Launcher"),
    ]

    for file, desc in scripts:
        if not check_file_exists(os.path.join(base_dir, file), desc):
            all_ok = False

    print("\n" + "=" * 60)
    if all_ok:
        print("✅ All files present! Ready to run.")
        print("\nTo start the demo:")
        print("  1. Double-click: start_demo.bat")
        print("  2. Or run manually:")
        print("     - Backend: cd backend && start_backend.bat")
        print("     - Frontend: cd frontend && start_frontend.bat")
        print("  3. Open: http://localhost:3000")
    else:
        print("❌ Some files are missing. Check the output above.")
    print("=" * 60 + "\n")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
