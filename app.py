import os
import time
import cv2
import pandas as pd
from flask import Flask, render_template, Response, jsonify, request, send_from_directory

# Konfigurasi agar app.py, index.html, dan style.css dapat diletakkan di direktori yang sama
app = Flask(__name__, template_folder='.', static_folder='.')

# Folder Konfigurasi Output
UPLOAD_FOLDER = 'uploads'
LOG_FOLDER = 'logs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

# ------------------------------------------------------------------
# Penanganan Path Model Cascade (Aman dari AttributeError / FileNotFoundError)
# ------------------------------------------------------------------
frontal_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
profile_path = cv2.data.haarcascades + 'haarcascade_profileface.xml'

# Fallback path jika cv2.data.haarcascades tidak terdeteksi otomatis
if not os.path.exists(frontal_path):
    frontal_path = os.path.join(cv2.__path__[0], 'data', 'haarcascade_frontalface_default.xml')
if not os.path.exists(profile_path):
    profile_path = os.path.join(cv2.__path__[0], 'data', 'haarcascade_profileface.xml')

# Inisialisasi Classifier
FRONTAL_CASCADE = cv2.CascadeClassifier(frontal_path)
PROFILE_CASCADE = cv2.CascadeClassifier(profile_path)

# Verifikasi keberhasilan pemuatan file XML
if FRONTAL_CASCADE.empty():
    raise FileNotFoundError(f"Gagal memuat XML Frontal Cascade dari path: {frontal_path}")
if PROFILE_CASCADE.empty():
    raise FileNotFoundError(f"Gagal memuat XML Profile Cascade dari path: {profile_path}")

# Inisialisasi Preprocessing CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Variabel Global Laporan
CURRENT_VIDEO_PATH = None
TEST_SUMMARY_LOGS = []

# Konfigurasi 5 Kombinasi Parameter Pengujian
PARAMETER_SETS = [
    {"test_id": 1, "name": "Param 1", "scale_factor": 1.1, "min_neighbors": 3, "min_size": (30, 30)},
    {"test_id": 2, "name": "Param 2", "scale_factor": 1.1, "min_neighbors": 5, "min_size": (30, 30)},
    {"test_id": 3, "name": "Param 3", "scale_factor": 1.2, "min_neighbors": 3, "min_size": (30, 30)},
    {"test_id": 4, "name": "Param 4", "scale_factor": 1.2, "min_neighbors": 5, "min_size": (30, 30)},
    {"test_id": 5, "name": "Param 5", "scale_factor": 1.1, "min_neighbors": 5, "min_size": (50, 50)},
]


def process_video_stream():
    global CURRENT_VIDEO_PATH, TEST_SUMMARY_LOGS
    if not CURRENT_VIDEO_PATH or not os.path.exists(CURRENT_VIDEO_PATH):
        return

    TEST_SUMMARY_LOGS = []

    for param in PARAMETER_SETS:
        test_id = param["test_id"]
        param_name = param["name"]
        scale_factor = param["scale_factor"]
        min_neighbors = param["min_neighbors"]
        min_size = param["min_size"]

        cap = cv2.VideoCapture(CURRENT_VIDEO_PATH)
        frame_count = 0
        raw_detected_count = 0

        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 1. Preprocessing Citra (Grayscale + Gaussian Blur + CLAHE)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
            processed_gray = clahe.apply(blurred)

            # 2. Deteksi Wajah Utama (Frontal Cascade)
            faces = FRONTAL_CASCADE.detectMultiScale(
                processed_gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size
            )

            # 3. Fallback jika Frontal Gagal (Profile Cascade)
            if len(faces) == 0:
                faces = PROFILE_CASCADE.detectMultiScale(
                    processed_gray,
                    scaleFactor=scale_factor,
                    minNeighbors=min_neighbors,
                    minSize=min_size
                )

            is_detected = len(faces) > 0

            if is_detected:
                raw_detected_count += 1
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Overlay Teks pada Frame Video
            cv2.putText(frame, f"UJI #{test_id}: {param_name}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            status_text = f"Wajah Terdeteksi: {len(faces)}" if is_detected else "Wajah: Tidak Terdeteksi"
            status_color = (0, 255, 0) if is_detected else (0, 0, 255)
            cv2.putText(frame, status_text, (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        cap.release()

        elapsed = time.time() - start_time
        fps = round(frame_count / elapsed, 2) if elapsed > 0 else 0

        # Disamakan Metrik Akurasi dengan Deteksi Rate Murni
        accuracy_rate = round((raw_detected_count / frame_count) * 100, 2) if frame_count > 0 else 0

        TEST_SUMMARY_LOGS.append({
            "Test_ID": test_id,
            "Parameter": param_name,
            "Scale_Factor": scale_factor,
            "Min_Neighbors": min_neighbors,
            "Min_Size": f"{min_size[0]}x{min_size[1]}",
            "Total_Frame": frame_count,
            "Frame_Terdeteksi": raw_detected_count,
            "Deteksi_Rate (%)": f"{accuracy_rate}%",
            "Akurasi (%)": f"{accuracy_rate}%",
            "FPS_Rata2": fps
        })

    # Simpan Hasil ke Berkas CSV
    df = pd.DataFrame(TEST_SUMMARY_LOGS)
    df.to_csv(os.path.join(LOG_FOLDER, "hasil_pengujian_5_parameter.csv"), index=False)


@app.route('/')
def index():
    return render_template('index.html')


# Endpoint khusus untuk melayani file CSS (mencegah error url_for('serve_css'))
@app.route('/style.css')
def serve_css():
    return send_from_directory('.', 'style.css')


@app.route('/upload', methods=['POST'])
def upload_file():
    global CURRENT_VIDEO_PATH
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "File tidak ditemukan"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "Nama file kosong"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    CURRENT_VIDEO_PATH = filepath

    return jsonify({"status": "success", "message": "File video berhasil diunggah", "path": filepath})


@app.route('/video_feed')
def video_feed():
    return Response(process_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/get_summary')
def get_summary():
    return jsonify(TEST_SUMMARY_LOGS)


@app.route('/download_csv')
def download_csv():
    return send_from_directory(LOG_FOLDER, "hasil_pengujian_5_parameter.csv", as_attachment=True)


if __name__ == '__main__':
    app.run(debug=True, port=5000)