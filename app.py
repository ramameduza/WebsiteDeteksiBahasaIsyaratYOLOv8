from flask import Flask, render_template, request, redirect, url_for, Response
import os
import cv2
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from collections import deque, defaultdict
import uuid

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
FRAME_FOLDER = 'static/frames'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['FRAME_FOLDER'] = FRAME_FOLDER

model = YOLO('best.pt')  # Ganti path model sesuai kebutuhan

# Untuk menyimpan 10 gambar deteksi terakhir
frame_history = deque(maxlen=10)
# Untuk menyimpan jumlah label yang terdeteksi
detection_counts = defaultdict(int)
# Kontrol kamera
stop_camera = False

# Home page
@app.route('/')
def index():
    return render_template('index.html')

# Upload Gambar
@app.route('/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return redirect(request.url)
    file = request.files['image']
    if file.filename == '':
        return redirect(request.url)

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    results = model(filepath)
    result_path = "static/uploads/detected_" + filename
    results[0].save(filename=result_path)

    return render_template('result.html', 
                           uploaded_image=filepath,
                           result_image=result_path)

# Route untuk membuka halaman real-time
@app.route('/realtime')
def realtime():
    global stop_camera
    stop_camera = False
    return render_template('realtime.html',
                           frames=list(frame_history),
                           counts=dict(detection_counts))

# Route untuk menghentikan kamera dan reset semua
@app.route('/stop_camera')
def stop_cam():
    global stop_camera, frame_history, detection_counts
    stop_camera = True

    # Hapus file gambar di frame_history
    for filename in list(frame_history):
        try:
            os.remove(os.path.join(FRAME_FOLDER, filename))
        except:
            pass
    frame_history.clear()
    detection_counts.clear()

    return redirect(url_for('index'))

# Fungsi generator frame video
def generate_frames():
    global stop_camera
    cap = cv2.VideoCapture(0)

    while cap.isOpened() and not stop_camera:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)
        annotated_frame = results[0].plot()

        # Simpan frame
        filename = str(uuid.uuid4()) + ".jpg"
        filepath = os.path.join(app.config['FRAME_FOLDER'], filename)
        cv2.imwrite(filepath, annotated_frame)

        frame_history.append(filename)

        # Hitung jumlah label
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                detection_counts[label] += 1

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

# Video streaming route
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Halaman deteksi manual (upload)
@app.route('/deteksi')
def deteksi():
    return render_template('deteksi.html')

# Halaman kontak
@app.route('/kontak')
def kontak():
    return render_template('kontak.html')

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(FRAME_FOLDER, exist_ok=True)
    app.run(debug=True)