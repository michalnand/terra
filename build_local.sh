
#!/usr/bin/env bash

set -euo pipefail

APP_NAME="Terra"
ENTRY_POINT="src/main.py"

echo "=================================="
echo " Building ${APP_NAME} for macOS"
echo "=================================="

# 1. Check Python environment
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "ERROR: Activate your virtual environment first."
    echo "Run: source .venv/bin/activate"
    exit 1
fi

# 2. Clean previous builds
echo ""
echo "[1/4] Cleaning previous builds..."

rm -rf build/
rm -rf dist/

# Remove old PyInstaller spec-generated cache
rm -f "${APP_NAME}.spec"

# 3. Install dependencies
echo ""
echo "[2/4] Installing dependencies..."

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Build application
echo ""
echo "[3/4] Running PyInstaller..."



python -m PyInstaller \
    --noconfirm \
    --clean \
    --windowed \
    --onedir \
    --name "${APP_NAME}" \
    --strip \
    "${ENTRY_POINT}"

# 5. Show result
echo ""
echo "[4/4] Build completed!"

du -sh "dist/${APP_NAME}.app"

echo ""
echo "Application:"
echo "dist/${APP_NAME}.app"

echo ""
echo "To launch:"
echo "open dist/${APP_NAME}.app"

echo ""
echo "=================================="
echo " BUILD SUCCESSFUL"
echo "=================================="
