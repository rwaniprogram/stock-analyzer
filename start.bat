@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo 먼저 install.bat 을 실행하세요. & pause & exit /b 1)
echo 자동 갱신 프로그램을 새 창에서 시작합니다. 그 창은 닫지 말고 켜두세요.
start "주식 자동 갱신" .venv\Scripts\python run_updater.py
echo.
echo  PC에서 보기:     http://localhost:8501
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' }).IPAddress"`) do echo  휴대폰에서 보기: http://%%i:8501
echo  (휴대폰이 같은 와이파이에 있어야 해요. 밖에서는 Tailscale 주소 100.x.x.x 를 쓰세요)
echo  처음 실행 때 Windows 방화벽 창이 뜨면 "허용"을 눌러주세요.
echo.
.venv\Scripts\python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
