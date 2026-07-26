import os, sqlite3, hashlib, re, glob
import webbrowser
import threading
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename
import os, sqlite3, hashlib, re, glob
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename

import numpy as np
from PIL import Image

# ─── TensorFlow / Keras ───────────────────────────────────────────────────────
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'          # suppress TF info logs
import tensorflow as tf
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.secret_key = 'cifar10_secret_key_2024'

UPLOAD_FOLDER  = 'static/uploads'
ALLOWED_EXT    = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
app.config['UPLOAD_FOLDER']       = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH']  = 16 * 1024 * 1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─── CLASS NAMES (exact order from training notebook) ─────────────────────────
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

CLASS_EMOJIS = {
    'airplane':   '✈️',
    'automobile': '🚗',
    'bird':       '🐦',
    'cat':        '🐱',
    'deer':       '🦌',
    'dog':        '🐶',
    'frog':       '🐸',
    'horse':      '🐴',
    'ship':       '🚢',
    'truck':      '🚛',
}

# ─── MODEL INPUT SIZE (IMG_SIZE_MN = (96,96) from notebook Section 2) ────────
MODEL_INPUT_SIZE = (96, 96)

# ─── LOAD MODEL AT STARTUP ───────────────────────────────────────────────────
def find_model():
    """
    Search for the best saved MobileNetV2 model.
    Priority:
      1. saved_models_cnn_mn/mobilenet_best.h5       <- ModelCheckpoint output
      2. saved_models_cnn_mn/mobilenet_*.h5          <- timestamped final save (newest)
      3. mobilenet_best.h5                            <- root fallback
      4. model.h5 / best_model.h5                    <- generic fallback
    """
    candidates = [
        os.path.join('saved_models_cnn_mn', 'results\saved_models_cnn_mn\mobilenet_best.h5'),
        os.path.join('results\saved_models_cnn_mn\mobilenet_best.h5'),
    ]
    # pick newest timestamped file
    timestamped = sorted(
        glob.glob(os.path.join('saved_models_cnn_mn', 'mobilenet_*.h5'))
        + glob.glob(os.path.join('saved_models_cnn_mn', 'mobilenet_*.keras')),
        key=os.path.getmtime, reverse=True
    )
    candidates.extend(timestamped)
    candidates += ['mobilenet_best.h5', 'mobilenet_best.keras',
                   'model.h5', 'best_model.h5']
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None

MODEL      = None
MODEL_PATH = None

model_file = find_model()
if model_file:
    print(f'\n[✔] Loading model: {model_file}')
    try:
        MODEL      = load_model(model_file)
        MODEL_PATH = model_file
        # warm-up pass
        dummy = np.zeros((1, *MODEL_INPUT_SIZE, 3), dtype=np.float32)
        MODEL.predict(dummy, verbose=0)
        print(f'[✔] Model ready  |  input {MODEL_INPUT_SIZE}  |  {len(CLASS_NAMES)} classes')
    except Exception as e:
        print(f'[✗] Model load failed: {e}')
        MODEL = None
else:
    print('\n[!] No model file found.')
    print('    Place  saved_models_cnn_mn/mobilenet_best.h5  next to app.py and restart.\n')

# ─── PREPROCESSING — mirrors notebook ImageDataGenerator(rescale=1./255) ─────
def preprocess_image(image_path: str) -> np.ndarray:
    """
    Steps match the notebook exactly:
      - Load as RGB
      - Resize to MODEL_INPUT_SIZE (96x96) using LANCZOS
      - Divide by 255.0  (rescale=1./255)
      - Add batch dim  ->  shape (1, 96, 96, 3)  dtype float32
    """
    img = Image.open(image_path).convert('RGB')
    img = img.resize(MODEL_INPUT_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 96, 96, 3)

# ─── REAL PREDICTION ─────────────────────────────────────────────────────────
def run_predict(image_path: str):
    if MODEL is None:
        raise RuntimeError(
            'Model not loaded. Place mobilenet_best.h5 in saved_models_cnn_mn/ and restart.')

    arr   = preprocess_image(image_path)           # (1, 96, 96, 3)
    probs = MODEL.predict(arr, verbose=0)[0]       # (10,) softmax probabilities

    top_idx   = int(np.argmax(probs))
    top_class = CLASS_NAMES[top_idx]
    top_conf  = float(probs[top_idx])

    all_probs = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    all_probs = dict(sorted(all_probs.items(), key=lambda x: -x[1]))

    return top_class, top_conf, all_probs

# ─── DATABASE ────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name  TEXT NOT NULL,
            email      TEXT UNIQUE NOT NULL,
            username   TEXT UNIQUE NOT NULL,
            password   TEXT NOT NULL,
            created_at TEXT NOT NULL
        )''')
        conn.execute('''CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            filename    TEXT NOT NULL,
            model_used  TEXT NOT NULL,
            prediction  TEXT NOT NULL,
            confidence  REAL NOT NULL,
            created_at  TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )''')
        conn.commit()

def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

# ─── ROUTES ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return redirect(url_for('home'))

@app.route('/home')
def home():
    return render_template('home.html', user=session.get('user'))

@app.route('/about')
def about():
    return render_template('about.html', user=session.get('user'))

@app.route('/algo')
def algo():
    return render_template('algo.html', user=session.get('user'))

# ── Register ──────────────────────────────────────────────────────────────────
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email     = request.form.get('email', '').strip().lower()
        username  = request.form.get('username', '').strip()
        password  = request.form.get('password', '').strip()

        errors = []
        if not full_name:
            errors.append('Full name is required.')
        if not re.match(r'^[\w\.\-]+@[\w\.\-]+\.\w+$', email):
            errors.append('Invalid email address.')
        if len(username) < 3:
            errors.append('Username must be at least 3 characters.')
        if len(password) < 6:
            errors.append('Password must be at least 6 characters.')

        if not errors:
            try:
                with get_db() as conn:
                    conn.execute(
                        'INSERT INTO users (full_name,email,username,password,created_at) '
                        'VALUES (?,?,?,?,?)',
                        (full_name, email, username,
                         hash_password(password), datetime.now().isoformat())
                    )
                    conn.commit()
                return jsonify({'success': True, 'message': 'Account created! Redirecting to login…'})
            except sqlite3.IntegrityError as e:
                errors.append('Email already registered.' if 'email' in str(e) else 'Username already taken.')

        return jsonify({'success': False, 'errors': errors})
    return render_template('register.html')

# ── Login ─────────────────────────────────────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '').strip()
        with get_db() as conn:
            user = conn.execute(
                'SELECT * FROM users WHERE email=? AND password=?',
                (email, hash_password(password))
            ).fetchone()
        if user:
            session['user'] = {
                'id':       user['id'],
                'name':     user['full_name'],
                'username': user['username'],
            }
            return jsonify({'success': True})
        return jsonify({'success': False, 'message': 'Invalid email or password.'})
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# ── Predict ───────────────────────────────────────────────────────────────────
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if not session.get('user'):
        return redirect(url_for('login'))

    if request.method == 'POST':
        if 'image' not in request.files:
            return jsonify({'success': False, 'message': 'No file part in request.'})
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected.'})
        if not allowed_file(file.filename):
            return jsonify({'success': False,
                            'message': 'Unsupported file type. Use JPG, PNG, WebP, GIF or BMP.'})

        # Save file
        ts_name  = datetime.now().strftime('%Y%m%d%H%M%S%f')
        ext      = file.filename.rsplit('.', 1)[1].lower()
        filename = secure_filename(f'{ts_name}.{ext}')
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Run real prediction
        try:
            top_class, top_conf, all_probs = run_predict(filepath)
        except RuntimeError as e:
            return jsonify({'success': False, 'message': str(e)})
        except Exception as e:
            return jsonify({'success': False, 'message': f'Prediction error: {str(e)}'})

        # Save to DB
        with get_db() as conn:
            conn.execute(
                'INSERT INTO predictions '
                '(user_id,filename,model_used,prediction,confidence,created_at) '
                'VALUES (?,?,?,?,?,?)',
                (session['user']['id'], filename, 'MobileNetV2',
                 top_class, top_conf, datetime.now().isoformat())
            )
            conn.commit()

        top5 = {k: round(v * 100, 2) for k, v in list(all_probs.items())[:5]}

        return jsonify({
            'success':    True,
            'prediction': top_class,
            'emoji':      CLASS_EMOJIS.get(top_class, '🔍'),
            'confidence': round(top_conf * 100, 2),
            'model':      'MobileNetV2 (96×96)',
            'all_probs':  top5,
            'image_url':  f'/static/uploads/{filename}',
        })

    # GET request — fetch history
    with get_db() as conn:
        history = conn.execute(
            'SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 6',
            (session['user']['id'],)
        ).fetchall()

    model_status = {'loaded': MODEL is not None, 'path': MODEL_PATH or 'Not found'}
    return render_template('predict.html',
                           user=session.get('user'),
                           history=history,
                           model_status=model_status)

# ── APIs ──────────────────────────────────────────────────────────────────────
@app.route('/api/history')
def api_history():
    if not session.get('user'):
        return jsonify({'success': False})
    with get_db() as conn:
        rows = conn.execute(
            'SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 20',
            (session['user']['id'],)
        ).fetchall()
    return jsonify({'success': True, 'data': [dict(r) for r in rows]})

@app.route('/api/model-status')
def api_model_status():
    return jsonify({
        'loaded':     MODEL is not None,
        'path':       MODEL_PATH,
        'input_size': MODEL_INPUT_SIZE,
        'classes':    CLASS_NAMES,
    })

# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
 # ─── ENTRY POINT ─────────────────────────────────────────────────────────────

def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == '__main__':
    init_db()

    threading.Timer(1.5, open_browser).start()

    app.run(debug=True, port=5000)