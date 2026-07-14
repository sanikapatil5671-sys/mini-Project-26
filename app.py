# Attendance System using Face Recognition - Single File Flask App
# Fixed version: no matplotlib import, so Python 3.14 ft2font error will not stop app.
# Tech: Python, Flask, OpenCV, NumPy, Pandas, SQLite, Tkinter, HTML, CSS, JavaScript
import os, base64, sqlite3, datetime, threading, webbrowser, argparse
import cv2
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string, send_file, Response

APP_NAME = "Face Recognition Attendance System"
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FACE_DIR = os.path.join(DATA_DIR, "faces")
MODEL_PATH = os.path.join(DATA_DIR, "trainer.yml")
DB_PATH = os.path.join(DATA_DIR, "attendance.db")
CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
THRESHOLD = 75
os.makedirs(FACE_DIR, exist_ok=True)

app = Flask(__name__)
model_cache = {"model": None}

HTML = r"""
<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Face Attendance System</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Arial;background:#0f172a;color:#e5e7eb}
header{padding:24px;text-align:center;background:linear-gradient(135deg,#2563eb,#7c3aed)}
header h1{margin:0;font-size:32px}header p{margin:8px 0 0;color:#dbeafe}.container{max-width:1180px;margin:24px auto;padding:0 16px}
.grid{display:grid;grid-template-columns:1.1fr .9fr;gap:18px}.card{background:#111827;border:1px solid #243041;border-radius:18px;padding:18px;box-shadow:0 10px 25px #0005}
.video-wrap{position:relative;border-radius:14px;overflow:hidden;background:#000}video,canvas{width:100%;display:block}canvas{display:none}.badge{position:absolute;left:12px;top:12px;background:#16a34a;padding:8px 12px;border-radius:999px;font-size:13px}.badge.off{background:#dc2626}
.form{display:grid;gap:10px}.form input{padding:12px;border-radius:12px;border:1px solid #334155;background:#020617;color:#fff}button{border:0;border-radius:12px;padding:12px 14px;font-weight:700;cursor:pointer;background:#2563eb;color:#fff;margin:4px 4px 4px 0}button:hover{filter:brightness(1.1)}button.green{background:#16a34a}button.red{background:#dc2626}button.purple{background:#7c3aed}button.gray{background:#475569}
.status{margin-top:10px;padding:12px;border-radius:12px;background:#020617;color:#bfdbfe;min-height:44px}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}.table-wrap{overflow:auto;max-height:320px;border-radius:12px;border:1px solid #243041}table{width:100%;border-collapse:collapse;min-width:650px}th,td{padding:10px;border-bottom:1px solid #243041;text-align:left}th{background:#1e293b;color:#93c5fd;position:sticky;top:0}small{color:#94a3b8}.two{display:grid;grid-template-columns:1fr 1fr;gap:10px}.chart{width:100%;border-radius:12px;background:#fff;margin-top:10px;display:none}@media(max-width:900px){.grid,.two{grid-template-columns:1fr}header h1{font-size:25px}}
</style></head><body>
<header><h1>🎯 Face Recognition Attendance System</h1><p>Python + OpenCV + Flask + SQLite + HTML CSS JavaScript</p></header>
<div class="container"><div class="grid"><div class="card"><h2>Live Camera</h2>
<div class="video-wrap"><video id="video" autoplay playsinline></video><canvas id="canvas"></canvas><div id="camBadge" class="badge off">Camera Off</div></div>
<div class="status" id="status">Start camera, register student, train model, then mark attendance.</div>
<button onclick="startCamera()">Start Camera</button><button class="red" onclick="stopCamera()">Stop Camera</button>
<button class="green" onclick="startAttendance()">Start Attendance</button><button class="red" onclick="stopAttendance()">Stop Attendance</button>
</div><div class="card"><h2>Register Student</h2><div class="form">
<input id="name" placeholder="Student Name e.g. Vrushabh Mali"><input id="roll" placeholder="Roll No e.g. 23"><input id="class_name" placeholder="Class e.g. CO-5th Sem">
</div><button class="purple" onclick="registerStudent()">Register + Capture 20 Faces</button><button class="green" onclick="trainModel()">Train Face Model</button>
<p><small>Tip: चेहरा camera समोर clearly ठेवा. Capture दरम्यान थोडे left-right हलवा.</small></p>
<div class="two"><button class="gray" onclick="loadStudents()">Refresh Students</button><button class="gray" onclick="loadAttendance()">Refresh Attendance</button></div>
</div></div>
<div class="grid" style="margin-top:18px"><div class="card"><h2>Students</h2><div class="table-wrap"><table><thead><tr><th>ID</th><th>Name</th><th>Roll</th><th>Class</th><th>Created</th></tr></thead><tbody id="studentsBody"></tbody></table></div></div>
<div class="card"><h2>Attendance</h2><div class="tabs"><button onclick="loadAttendance()">Load</button><button onclick="exportCSV()">Export CSV</button><button onclick="showChart()">Show Chart</button></div>
<div class="table-wrap"><table><thead><tr><th>Name</th><th>Roll</th><th>Class</th><th>Date</th><th>Time</th></tr></thead><tbody id="attendanceBody"></tbody></table></div><img id="chart" class="chart"></div></div></div>
<script>
let stream=null, attendanceTimer=null;
const video=document.getElementById('video'), canvas=document.getElementById('canvas'), statusBox=document.getElementById('status'), badge=document.getElementById('camBadge');
function setStatus(msg){statusBox.innerHTML=msg}
async function startCamera(){try{stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});video.srcObject=stream;badge.textContent='Camera On';badge.classList.remove('off');setStatus('Camera started successfully.');}catch(e){setStatus('Camera error: '+e.message)}}
function stopCamera(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}badge.textContent='Camera Off';badge.classList.add('off');stopAttendance();}
function frame(){canvas.width=video.videoWidth||640;canvas.height=video.videoHeight||480;canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);return canvas.toDataURL('image/jpeg',0.88)}
async function post(url,data){let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});return await r.json()}
async function registerStudent(){if(!stream) await startCamera();let name=document.getElementById('name').value.trim(),roll=document.getElementById('roll').value.trim(),cls=document.getElementById('class_name').value.trim();if(!name||!roll||!cls){setStatus('Please enter name, roll and class.');return}let s=await post('/api/register_student',{name,roll,class_name:cls});if(!s.ok){setStatus(s.error);return}let ok=0;for(let i=1;i<=20;i++){await new Promise(res=>setTimeout(res,220));let c=await post('/api/capture_face',{student_id:s.student_id,image:frame()});if(c.ok) ok++;setStatus('Capturing faces: '+ok+'/20 saved. '+(c.error||''));}setStatus('Student registered. '+ok+' face samples saved. Now click Train Face Model.');loadStudents();}
async function trainModel(){let r=await post('/api/train_model',{});setStatus(r.ok?'Model trained with '+r.faces+' face images.':'Training error: '+r.error)}
async function startAttendance(){if(attendanceTimer){setStatus('Attendance already running.');return}if(!stream) await startCamera();attendanceTimer=setInterval(async()=>{let r=await post('/api/recognize_attendance',{image:frame()});if(r.ok){setStatus('✅ '+r.message);loadAttendance();}else{setStatus('Scanning... '+(r.error||'No face recognized'));}},1600)}
function stopAttendance(){if(attendanceTimer){clearInterval(attendanceTimer);attendanceTimer=null;setStatus('Attendance stopped.')}}
async function loadStudents(){let r=await fetch('/api/students');let data=await r.json();studentsBody.innerHTML=data.map(x=>`<tr><td>${x.id}</td><td>${x.name}</td><td>${x.roll}</td><td>${x.class_name}</td><td>${x.created_at}</td></tr>`).join('')||'<tr><td colspan="5">No students yet</td></tr>'}
async function loadAttendance(){let r=await fetch('/api/attendance');let data=await r.json();attendanceBody.innerHTML=data.map(x=>`<tr><td>${x.name}</td><td>${x.roll}</td><td>${x.class_name}</td><td>${x.date}</td><td>${x.time}</td></tr>`).join('')||'<tr><td colspan="5">No attendance yet</td></tr>'}
function exportCSV(){window.location='/api/export_csv'}function showChart(){let img=document.getElementById('chart');img.src='/api/chart?t='+Date.now();img.style.display='block'}loadStudents();loadAttendance();
</script></body></html>
"""

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS students(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,roll TEXT NOT NULL,class_name TEXT NOT NULL,created_at TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS attendance(id INTEGER PRIMARY KEY AUTOINCREMENT,student_id INTEGER NOT NULL,date TEXT NOT NULL,time TEXT NOT NULL,UNIQUE(student_id,date),FOREIGN KEY(student_id) REFERENCES students(id))""")

def decode_image(data_url):
    if not data_url or ',' not in data_url: raise ValueError("Invalid image data")
    raw = base64.b64decode(data_url.split(',', 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Cannot decode image")
    return img

def get_face(gray):
    detector = cv2.CascadeClassifier(CASCADE)
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0: return None, None
    x, y, w, h = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[0]
    face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
    return cv2.equalizeHist(face), (int(x), int(y), int(w), int(h))

def create_recognizer():
    if not hasattr(cv2, 'face'):
        raise RuntimeError("Install correct package: pip uninstall opencv-python -y && pip install opencv-contrib-python")
    return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)

def load_model():
    if model_cache["model"] is None and os.path.exists(MODEL_PATH):
        rec = create_recognizer(); rec.read(MODEL_PATH); model_cache["model"] = rec
    return model_cache["model"]

@app.route('/')
def home(): return render_template_string(HTML)

@app.route('/api/register_student', methods=['POST'])
def register_student():
    data = request.get_json(force=True)
    name, roll, cls = data.get('name','').strip(), data.get('roll','').strip(), data.get('class_name','').strip()
    if not name or not roll or not cls: return jsonify(ok=False, error="Name, roll and class required")
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with db() as con:
        sid = con.execute("INSERT INTO students(name,roll,class_name,created_at) VALUES(?,?,?,?)", (name, roll, cls, now)).lastrowid
    return jsonify(ok=True, student_id=sid)

@app.route('/api/capture_face', methods=['POST'])
def capture_face():
    try:
        data = request.get_json(force=True); sid = int(data.get('student_id'))
        gray = cv2.cvtColor(decode_image(data.get('image')), cv2.COLOR_BGR2GRAY)
        face, box = get_face(gray)
        if face is None: return jsonify(ok=False, error="No face found")
        count = len([f for f in os.listdir(FACE_DIR) if f.startswith(f"{sid}_")]) + 1
        cv2.imwrite(os.path.join(FACE_DIR, f"{sid}_{count}.jpg"), face)
        return jsonify(ok=True, count=count, box=box)
    except Exception as e: return jsonify(ok=False, error=str(e))

@app.route('/api/train_model', methods=['POST'])
def train_model():
    try:
        images, labels = [], []
        for file in os.listdir(FACE_DIR):
            if file.lower().endswith(('.jpg','.png','.jpeg')):
                img = cv2.imread(os.path.join(FACE_DIR, file), cv2.IMREAD_GRAYSCALE)
                if img is not None: images.append(img); labels.append(int(file.split('_')[0]))
        if len(images) < 5: return jsonify(ok=False, error="Need at least 5 face images. Register a student first.")
        rec = create_recognizer(); rec.train(images, np.array(labels)); rec.save(MODEL_PATH); model_cache["model"] = rec
        return jsonify(ok=True, faces=len(images))
    except Exception as e: return jsonify(ok=False, error=str(e))

@app.route('/api/recognize_attendance', methods=['POST'])
def recognize_attendance():
    try:
        rec = load_model()
        if rec is None: return jsonify(ok=False, error="Model not trained")
        gray = cv2.cvtColor(decode_image(request.get_json(force=True).get('image')), cv2.COLOR_BGR2GRAY)
        face, box = get_face(gray)
        if face is None: return jsonify(ok=False, error="No face detected")
        label, confidence = rec.predict(face)
        if confidence > THRESHOLD: return jsonify(ok=False, error=f"Unknown face confidence {confidence:.1f}")
        today, now = datetime.date.today().isoformat(), datetime.datetime.now().strftime('%H:%M:%S')
        with db() as con:
            stu = con.execute("SELECT * FROM students WHERE id=?", (int(label),)).fetchone()
            if not stu: return jsonify(ok=False, error="Student not found")
            con.execute("INSERT OR IGNORE INTO attendance(student_id,date,time) VALUES(?,?,?)", (int(label), today, now))
        return jsonify(ok=True, message=f"Attendance marked for {stu['name']} ({confidence:.1f})", box=box)
    except Exception as e: return jsonify(ok=False, error=str(e))

@app.route('/api/students')
def students():
    with db() as con: rows = con.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route('/api/attendance')
def attendance():
    q = """SELECT s.name,s.roll,s.class_name,a.date,a.time FROM attendance a JOIN students s ON s.id=a.student_id ORDER BY a.date DESC,a.time DESC"""
    with db() as con: rows = con.execute(q).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route('/api/export_csv')
def export_csv():
    q = """SELECT s.name,s.roll,s.class_name,a.date,a.time FROM attendance a JOIN students s ON s.id=a.student_id ORDER BY a.date DESC,a.time DESC"""
    with db() as con: df = pd.read_sql_query(q, con)
    path = os.path.join(DATA_DIR, "attendance_export.csv"); df.to_csv(path, index=False)
    return send_file(path, as_attachment=True)

@app.route('/api/chart')
def chart():
    with db() as con: df = pd.read_sql_query("SELECT date, COUNT(*) total FROM attendance GROUP BY date ORDER BY date", con)
    labels = df['date'].tolist() if not df.empty else ['No Data']; values = df['total'].tolist() if not df.empty else [0]
    mx = max(values) if max(values) > 0 else 1
    bars = []
    for i, (lab, val) in enumerate(zip(labels[-8:], values[-8:])):
        x = 60 + i*80; h = int((val/mx)*180); y = 240-h
        bars.append(f"<rect x='{x}' y='{y}' width='45' height='{h}' fill='#2563eb' rx='5'/><text x='{x+22}' y='{y-8}' text-anchor='middle' font-size='13'>{val}</text><text x='{x+22}' y='265' text-anchor='middle' font-size='10' transform='rotate(25 {x+22},265)'>{lab}</text>")
    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' width='760' height='320'><rect width='100%' height='100%' fill='white'/><text x='380' y='35' text-anchor='middle' font-size='22' fill='#0f172a'>Daily Attendance Count</text><line x1='45' y1='240' x2='720' y2='240' stroke='#333'/><line x1='45' y1='55' x2='45' y2='240' stroke='#333'/>{''.join(bars)}</svg>"""
    return Response(svg, mimetype='image/svg+xml')

def open_gui():
    import tkinter as tk
    from tkinter import messagebox
    def start():
        threading.Thread(target=lambda: app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False), daemon=True).start()
        webbrowser.open('http://127.0.0.1:5000')
    root = tk.Tk(); root.title(APP_NAME); root.geometry('420x240'); root.configure(bg='#0f172a')
    tk.Label(root, text=APP_NAME, fg='white', bg='#0f172a', font=('Segoe UI', 16, 'bold')).pack(pady=20)
    tk.Label(root, text='Click Start to open the Flask web app in browser.', fg='#bfdbfe', bg='#0f172a').pack(pady=8)
    tk.Button(root, text='Start Web App', command=start, width=22, height=2, bg='#2563eb', fg='white').pack(pady=12)
    tk.Button(root, text='Help', command=lambda: messagebox.showinfo('Run Help', 'Normal: python app.py\nGUI: python app.py --gui'), width=22).pack()
    root.mainloop()

if __name__ == '__main__':
    init_db()
    parser = argparse.ArgumentParser(); parser.add_argument('--gui', action='store_true')
    args = parser.parse_args()
    if args.gui: open_gui()
    else:
        print('Open this URL in browser: http://127.0.0.1:5000')
        app.run(host='127.0.0.1', port=5000, debug=False)
