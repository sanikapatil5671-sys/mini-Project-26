# Face Recognition Attendance System - Fixed ZIP

This version fixes the `matplotlib ft2font` error by removing the `matplotlib` import. Chart visualization is now generated with safe SVG/JavaScript, so the app starts cleanly.

## Run in VS Code Terminal

```powershell
cd Face_Attendance_System
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Use steps
1. Start Camera
2. Enter student name, roll no, class
3. Click **Register + Capture 20 Faces**
4. Click **Train Face Model**
5. Click **Start Attendance**
6. Export CSV or Show Chart

## Tech Used
Python, Flask, OpenCV, NumPy, Pandas, SQLite, Tkinter, HTML, CSS, JavaScript.

## Important Fix
Do not install/import matplotlib for this project. Your error was from matplotlib:
`cannot import name 'ft2font'`.
This ZIP does not need matplotlib.
