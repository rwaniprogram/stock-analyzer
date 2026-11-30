@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 가상환경 만드는 중...
python -m venv .venv || (echo Python이 설치되어 있지 않아요. https://www.python.org/downloads/ 에서 설치하고 "Add python.exe to PATH" 를 체크하세요. & pause & exit /b 1)
echo [2/2] 필요한 패키지 설치 중... (몇 분 걸려요)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
echo 설치 완료! 이제 start.bat 을 실행하세요.
pause
