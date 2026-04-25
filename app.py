"""
EG Physio CDPR — Flask Backend  (Fuzzy EMG Edition)
=====================================================
EMG fuzzy logic: the same five membership functions used on the ESP32
are also run server-side on the stored envelope data, producing a full
fuzzy summary (membership distributions, weighted activation) stored as
JSON in the emg_metrics column. This allows PDF reports and session review
to show the fuzzy analysis even for older sessions.
"""

import os, json, io, re, secrets, time, hashlib, csv
from datetime import datetime
from functools import wraps

from flask import (Flask, render_template, request, jsonify,
                   send_file, redirect, url_for, session, abort)
from flask_socketio import SocketIO, emit
from werkzeug.security import generate_password_hash, check_password_hash

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                 Paragraph, Spacer, Image)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY']              = os.environ.get('FLASK_SECRET_KEY', secrets.token_hex(32))
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE']   = os.environ.get('HTTPS', 'false') == 'true'
app.config['PERMANENT_SESSION_LIFETIME'] = 3600

socketio = SocketIO(app, cors_allowed_origins='*')

# ── Auto CSV save ─────────────────────────────────────────────────────────────
# Every completed session is automatically saved as a CSV to this local folder.
# Change the path below if you want a different drive / sub-folder.
EMG_CSV_DIR = r'D:\EMG_Data'

def _auto_save_emg_csv(session_id, patient_name, national_id,
                        session_date, session_time, vr_game,
                        emg_clean, mvc_ref_mv, emg_metrics):
    """
    Write one CSV file per session to EMG_CSV_DIR automatically.
    Two columns only (MATLAB-ready): time_s, emg_mv
    Filename: EMG_<session_id>_<national_id>_<date>.csv
    """
    try:
        os.makedirs(EMG_CSV_DIR, exist_ok=True)

        safe_id  = re.sub(r'[^\w\-]', '_', str(national_id))
        filename = f'EMG_{session_id}_{safe_id}_{session_date}.csv'
        filepath = os.path.join(EMG_CSV_DIR, filename)

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['time_s', 'emg_mv'])
            for i, val in enumerate(emg_clean):
                w.writerow([round(i / 50.0, 3), round(val, 2)])

        app.logger.info('EMG CSV auto-saved: %s', filepath)

    except Exception as ex:
        app.logger.warning('Auto CSV save failed: %s', ex)

@app.after_request
def set_security_headers(response):
    response.headers['X-Content-Type-Options']  = 'nosniff'
    response.headers['X-Frame-Options']         = 'SAMEORIGIN'
    response.headers['X-XSS-Protection']        = '1; mode=block'
    response.headers['Referrer-Policy']         = 'strict-origin-when-cross-origin'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdn.socket.io; "
        "style-src  'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
        "font-src   'self' https://cdnjs.cloudflare.com; "
        "img-src    'self' data:;"
    )
    return response

# ── Database ──────────────────────────────────────────────────────────────────
USE_MYSQL = False
SQLITE_DB = 'cdpr_rehabilitation.db'
MYSQL_CONFIG = {
    'host':     os.environ.get('MYSQL_HOST',     'localhost'),
    'port':     int(os.environ.get('MYSQL_PORT', '3306')),
    'user':     os.environ.get('MYSQL_USER',     ''),
    'password': os.environ.get('MYSQL_PASSWORD', ''),
    'db':       os.environ.get('MYSQL_DB',       'cdpr_rehabilitation'),
    'charset':  'utf8mb4',
}

def get_connection():
    if USE_MYSQL:
        import pymysql
        return pymysql.connect(
            host=MYSQL_CONFIG['host'], port=MYSQL_CONFIG['port'],
            user=MYSQL_CONFIG['user'], password=MYSQL_CONFIG['password'],
            database=MYSQL_CONFIG['db'], charset=MYSQL_CONFIG['charset'],
            ssl={'ssl': {}}, cursorclass=pymysql.cursors.Cursor,
        )
    import sqlite3
    return sqlite3.connect(SQLITE_DB)

def ph(): return '%s' if USE_MYSQL else '?'

# ── Brute-force lockout ───────────────────────────────────────────────────────
_login_attempts: dict = {}
MAX_ATTEMPTS    = 5
LOCKOUT_SECONDS = 60

def _check_lockout(u):
    e = _login_attempts.get(u)
    if not e: return 0
    if e['attempts'] >= MAX_ATTEMPTS:
        r = int(e['locked_until'] - time.time())
        if r > 0: return r
        _login_attempts.pop(u, None)
    return 0

def _record_failed(u):
    e = _login_attempts.setdefault(u, {'attempts': 0, 'locked_until': 0})
    e['attempts'] += 1
    if e['attempts'] >= MAX_ATTEMPTS:
        e['locked_until'] = time.time() + LOCKOUT_SECONDS

def _clear_attempts(u): _login_attempts.pop(u, None)

# ── DB init ───────────────────────────────────────────────────────────────────
def init_db():
    conn = get_connection(); c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
                  full_name TEXT, role TEXT NOT NULL DEFAULT 'therapist',
                  created_at TEXT NOT NULL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS password_reset_tokens (
                  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
                  token_hash TEXT NOT NULL UNIQUE, expires_at REAL NOT NULL,
                  used INTEGER NOT NULL DEFAULT 0,
                  FOREIGN KEY (user_id) REFERENCES users(id))''')
    c.execute('''CREATE TABLE IF NOT EXISTS patients (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  full_name TEXT NOT NULL, national_id TEXT NOT NULL UNIQUE,
                  date_of_birth TEXT NOT NULL, gender TEXT NOT NULL,
                  address TEXT, phone_number TEXT, height REAL, weight REAL,
                  date_of_referral TEXT, referring_physician TEXT,
                  medical_diagnosis TEXT, previous_surgical_care TEXT,
                  recent_physical_condition TEXT, registration_date TEXT NOT NULL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS sessions_data (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  patient_id INTEGER NOT NULL,
                  session_date TEXT NOT NULL, session_time TEXT NOT NULL,
                  duration_minutes INTEGER, vr_game TEXT,
                  emg_data TEXT, notes TEXT,
                  FOREIGN KEY (patient_id) REFERENCES patients(id))''')
    # Migration: add emg_metrics column if missing
    try:
        c.execute('ALTER TABLE sessions_data ADD COLUMN emg_metrics TEXT')
        app.logger.info('DB migration: emg_metrics column added.')
    except Exception:
        pass
    conn.commit()

    c.execute('SELECT COUNT(*) FROM users')
    if c.fetchone()[0] == 0:
        pw = secrets.token_urlsafe(12)
        c.execute(f'INSERT INTO users (username,password_hash,full_name,role,created_at) VALUES ({ph()},{ph()},{ph()},{ph()},{ph()})',
                  ('admin', generate_password_hash(pw,'pbkdf2:sha256:600000'), 'System Administrator', 'admin',
                   datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        conn.commit()
        print(f'\n{"="*55}\n  ADMIN: username=admin  password={pw}\n{"="*55}\n')
    conn.close()

# ── CSRF ──────────────────────────────────────────────────────────────────────
def generate_csrf():
    if '_csrf' not in session: session['_csrf'] = secrets.token_hex(32)
    return session['_csrf']

def validate_csrf(token):
    return secrets.compare_digest(session.get('_csrf',''), token or '')

# ── Decorators ────────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def d(*a,**k):
        if 'user_id' not in session: return redirect(url_for('login',next=request.path))
        return f(*a,**k)
    return d

def admin_required(f):
    @wraps(f)
    def d(*a,**k):
        if 'user_id' not in session: return redirect(url_for('login'))
        if session.get('role')!='admin': abort(403)
        return f(*a,**k)
    return d

def api_login_required(f):
    @wraps(f)
    def d(*a,**k):
        if 'user_id' not in session: return jsonify({'success':False,'message':'Authentication required.'}),401
        t=(request.json or {}).get('csrf_token') or request.headers.get('X-CSRF-Token','')
        if not validate_csrf(t): return jsonify({'success':False,'message':'Invalid CSRF token.'}),403
        return f(*a,**k)
    return d

def api_admin_required(f):
    @wraps(f)
    def d(*a,**k):
        if 'user_id' not in session: return jsonify({'success':False,'message':'Authentication required.'}),401
        if session.get('role')!='admin': return jsonify({'success':False,'message':'Admin access required.'}),403
        t=(request.json or {}).get('csrf_token') or request.headers.get('X-CSRF-Token','')
        if not validate_csrf(t): return jsonify({'success':False,'message':'Invalid CSRF token.'}),403
        return f(*a,**k)
    return d

# ── Input helpers ─────────────────────────────────────────────────────────────
_DATE_RE  = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_PHONE_RE = re.compile(r'^[\d\s\+\-\(\)]{0,30}$')
_NATID_RE = re.compile(r'^[A-Za-z0-9\-]{1,50}$')
_USER_RE  = re.compile(r'^[A-Za-z0-9_\.\-]{3,100}$')
ALLOWED_GENDERS  = {'Male','Female'}
ALLOWED_VR_GAMES = {
    # Standard exercise names
    'Reach and Grasp Training', 'Balance Challenge',
    'Range of Motion Exercise', 'Strength Building', 'Functional Task Simulation',
    # Short names used by the demo and control page
    'Reach & Grasp', 'Ball Throw', 'Fruit Slice',
}

def _s(v,n=500): return str(v or '')[:n]

def validate_patient(data):
    e=[]
    if not _s(data.get('full_name'),200).strip(): e.append('Full name is required.')
    if not _NATID_RE.match(_s(data.get('national_id'),50)): e.append('National ID invalid.')
    if not _DATE_RE.match(_s(data.get('date_of_birth'),10)): e.append('Date of birth must be YYYY-MM-DD.')
    if data.get('gender') not in ALLOWED_GENDERS: e.append('Gender must be Male or Female.')
    if data.get('phone_number') and not _PHONE_RE.match(_s(data.get('phone_number'),30)): e.append('Phone invalid.')
    if data.get('date_of_referral') and not _DATE_RE.match(_s(data.get('date_of_referral'),10)): e.append('Referral date must be YYYY-MM-DD.')
    return e

def validate_password(pw):
    e=[]
    if len(pw)<8: e.append('At least 8 characters.')
    if not re.search(r'[A-Z]',pw): e.append('One uppercase letter.')
    if not re.search(r'[a-z]',pw): e.append('One lowercase letter.')
    if not re.search(r'[0-9]',pw): e.append('One number.')
    return e

# =============================================================================
#  FUZZY EMG ENGINE  (Python — mirrors the ESP32 C++ implementation exactly)
#  Used server-side to compute session summary metrics from stored envelope data.
# =============================================================================

# ── Membership functions — exact match to PDF / ESP32 firmware ────────────────
# Universe of discourse: [0, 110] %MVC
# Left-shoulder (Very Low / REST): full membership ≤10, drops to 0 at 25
def _mu_rest(p):
    if p <= 10: return 1.0
    if p <= 25: return (25.0 - p) / 15.0
    return 0.0

# Triangular (Low): support (10, 45), peak at 27.5
def _mu_low(p):
    if p <= 10 or p >= 45:  return 0.0
    if p <= 27.5: return (p - 10.0) / 17.5
    return (45.0 - p) / 17.5

# Triangular (Medium / Moderate): support (30, 70), peak at 50
def _mu_moderate(p):
    if p <= 30 or p >= 70: return 0.0
    if p <= 50: return (p - 30.0) / 20.0
    return (70.0 - p) / 20.0

# Triangular (High): support (55, 90), peak at 72.5
def _mu_high(p):
    if p <= 55 or p >= 90: return 0.0
    if p <= 72.5: return (p - 55.0) / 17.5
    return (90.0 - p) / 17.5

# Right-shoulder (Very High / Maximal): rises from 75, full membership ≥90
def _mu_maximal(p):
    if p <= 75: return 0.0
    if p >= 90: return 1.0
    return (p - 75.0) / 15.0

FUZZY_LABELS  = ['REST', 'LOW', 'MODERATE', 'HIGH', 'MAXIMAL']
FUZZY_FNS     = [_mu_rest, _mu_low, _mu_moderate, _mu_high, _mu_maximal]
FUZZY_COLORS  = ['#a0aec0', '#68d391', '#f6ad55', '#f56565', '#9b2c2c']

def classify_sample_fuzzy(pct):
    """Return (dominant_label, {label: degree}) for one %MVC value."""
    degrees = {lbl: fn(pct) for lbl, fn in zip(FUZZY_LABELS, FUZZY_FNS)}
    dominant = max(degrees, key=degrees.get)
    return dominant, degrees

def compute_emg_metrics(emg_values, mvc_ref_mv):
    """
    Compute full fuzzy clinical summary from saved EMG envelope data.
    emg_values  — list of floats (smoothed mV, voltage-divider corrected)
    mvc_ref_mv  — MVC reference in mV (7400 default if uncalibrated)
    """
    if not emg_values or mvc_ref_mv <= 0:
        return {}

    mvc_ref = float(mvc_ref_mv)
    total   = len(emg_values)

    # Convert to %MVC, capped at 200%
    pct_values = [min(v / mvc_ref * 100.0, 200.0) for v in emg_values]

    # Per-sample fuzzy classification
    dominant_counts  = {lbl: 0 for lbl in FUZZY_LABELS}
    # Mean membership degree per label (averaged over all samples)
    mean_memberships = {lbl: 0.0 for lbl in FUZZY_LABELS}
    active_samples   = 0    # samples where REST < 0.5

    for pct in pct_values:
        dom, deg = classify_sample_fuzzy(pct)
        dominant_counts[dom] += 1
        for lbl in FUZZY_LABELS:
            mean_memberships[lbl] += deg[lbl]
        if deg['REST'] < 0.5:
            active_samples += 1

    for lbl in FUZZY_LABELS:
        mean_memberships[lbl] = round(mean_memberships[lbl] / total, 3)

    # Overall dominant label (label that was dominant in most samples)
    overall_dominant = max(dominant_counts, key=dominant_counts.get)

    # Weighted activation score:  Σ(w_i * μ_i) where w = [0, 0.25, 0.5, 0.75, 1.0]
    weights = {'REST': 0.0, 'LOW': 0.25, 'MODERATE': 0.5, 'HIGH': 0.75, 'MAXIMAL': 1.0}
    weighted_activation = sum(mean_memberships[lbl] * weights[lbl] for lbl in FUZZY_LABELS)

    peak_pct   = max(pct_values)
    mean_pct   = sum(pct_values) / total
    peak_mv    = max(emg_values)
    mean_mv    = sum(emg_values) / total

    dominant_pct = {lbl: round(dominant_counts[lbl]/total*100, 1) for lbl in FUZZY_LABELS}
    active_ratio = round(active_samples/total*100, 1)
    active_dur_s = round(active_samples/50.0, 1)  # 50 Hz streaming rate

    return {
        'mvc_ref_mv':          round(mvc_ref, 1),
        'mvc_calibrated':      mvc_ref < 7400.0,
        'peak_mv':             round(peak_mv, 1),
        'mean_mv':             round(mean_mv, 1),
        'peak_pct_mvc':        round(peak_pct, 1),
        'mean_pct_mvc':        round(mean_pct, 1),
        'active_samples':      active_samples,
        'total_samples':       total,
        'active_pct':          active_ratio,
        'active_duration_s':   active_dur_s,
        # Fuzzy-specific
        'mean_memberships':    mean_memberships,       # avg degree per label
        'dominant_counts':     dominant_pct,           # % time each label dominated
        'overall_dominant':    overall_dominant,
        'weighted_activation': round(weighted_activation, 3),  # 0=no activity, 1=maximal
    }

# ── 403 ───────────────────────────────────────────────────────────────────────
@app.errorhandler(403)
def forbidden(e): return render_template('403.html'), 403

# =============================================================================
#  AUTH ROUTES
# =============================================================================

@app.route('/login', methods=['GET','POST'])
def login():
    if 'user_id' in session: return redirect(url_for('index'))
    csrf_token=generate_csrf(); error=None; lockout_remaining=0
    if request.method=='POST':
        if not validate_csrf(request.form.get('csrf_token')):
            return render_template('login.html',error='Session expired.',csrf_token=generate_csrf(),lockout_remaining=0)
        username=_s(request.form.get('username',''),100).strip().lower()
        password=request.form.get('password','')
        lockout_remaining=_check_lockout(username)
        if lockout_remaining:
            return render_template('login.html',error=None,csrf_token=csrf_token,lockout_remaining=lockout_remaining)
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT id,password_hash,full_name,role FROM users WHERE username={ph()}',(username,))
        user=c.fetchone();conn.close()
        dummy=generate_password_hash('dummy_timing_prevention')
        valid=check_password_hash(user[1] if user else dummy,password) if user else False
        if not user or not valid:
            _record_failed(username)
            remaining=_check_lockout(username)
            if remaining: lockout_remaining=remaining;error=None
            else: error='Invalid username or password.'
            return render_template('login.html',error=error,csrf_token=csrf_token,lockout_remaining=lockout_remaining)
        _clear_attempts(username)
        session.permanent=True
        session.update({'user_id':user[0],'username':username,'full_name':user[2],'role':user[3]})
        session.pop('_csrf',None)
        next_url=request.args.get('next','/')
        return redirect(next_url if next_url.startswith('/') else '/')
    return render_template('login.html',error=error,csrf_token=csrf_token,lockout_remaining=0)

@app.route('/logout')
def logout(): session.clear();return redirect(url_for('login'))

@app.route('/create-account')
def create_account_blocked(): abort(404)

@app.route('/forgot-password',methods=['GET','POST'])
def forgot_password():
    csrf_token=generate_csrf();error=None;success=False
    if request.method=='POST':
        if not validate_csrf(request.form.get('csrf_token')):
            return render_template('reset_password.html',mode='request',error='Session expired.',csrf_token=generate_csrf(),success=False)
        username=_s(request.form.get('username',''),100).strip().lower()
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT id FROM users WHERE username={ph()}',(username,))
        user=c.fetchone()
        if user:
            c.execute(f'DELETE FROM password_reset_tokens WHERE user_id={ph()}',(user[0],))
            raw=secrets.token_urlsafe(32)
            h=hashlib.sha256(raw.encode()).hexdigest()
            c.execute(f'INSERT INTO password_reset_tokens (user_id,token_hash,expires_at) VALUES ({ph()},{ph()},{ph()})',(user[0],h,time.time()+1800))
            conn.commit()
            reset_url=request.host_url.rstrip('/')+url_for('reset_password',token=raw)
            print(f'\n{"="*60}\n  RESET URL: {reset_url}\n{"="*60}\n')
        conn.close();success=True
    return render_template('reset_password.html',mode='request',csrf_token=csrf_token,error=error,success=success)

@app.route('/reset-password',methods=['GET','POST'])
def reset_password():
    csrf_token=generate_csrf()
    raw=request.args.get('token') or request.form.get('token','')
    h=hashlib.sha256(raw.encode()).hexdigest() if raw else ''
    conn=get_connection();c=conn.cursor()
    c.execute(f'SELECT id,user_id FROM password_reset_tokens WHERE token_hash={ph()} AND used=0 AND expires_at>{ph()}',(h,time.time()))
    row=c.fetchone();conn.close()
    if not row:
        return render_template('reset_password.html',mode='reset',csrf_token=csrf_token,token='',success=False,
                               error='Invalid or expired reset link.')
    error=None;success=False
    if request.method=='POST':
        if not validate_csrf(request.form.get('csrf_token')):
            return render_template('reset_password.html',mode='reset',token=raw,error='Session expired.',csrf_token=generate_csrf(),success=False)
        pw=request.form.get('password','');conf=request.form.get('confirm_password','')
        if pw!=conf: error='Passwords do not match.'
        else:
            e=validate_password(pw)
            if e: error=e[0]
        if not error:
            conn=get_connection();c=conn.cursor()
            c.execute(f'UPDATE users SET password_hash={ph()} WHERE id={ph()}',(generate_password_hash(pw,'pbkdf2:sha256:600000'),row[1]))
            c.execute(f'UPDATE password_reset_tokens SET used=1 WHERE id={ph()}',(row[0],))
            conn.commit();conn.close();success=True
    return render_template('reset_password.html',mode='reset',csrf_token=csrf_token,token=raw,error=error,success=success)

# =============================================================================
#  ADMIN ROUTES
# =============================================================================

@app.route('/admin/users')
@admin_required
def manage_users():
    conn=get_connection();c=conn.cursor()
    c.execute('SELECT id,username,full_name,role,created_at FROM users ORDER BY created_at')
    users=c.fetchall();conn.close()
    return render_template('manage_users.html',users=users,current_user_id=session['user_id'],csrf_token=generate_csrf())

@app.route('/admin/create-user',methods=['POST'])
@api_admin_required
def admin_create_user():
    data=request.get_json(silent=True) or {}
    full_name=_s(data.get('full_name',''),200).strip()
    username=_s(data.get('username',''),100).strip().lower()
    password=data.get('password',''); role=data.get('role','therapist')
    if not _USER_RE.match(username): return jsonify({'success':False,'message':'Invalid username.'}),422
    if not full_name: return jsonify({'success':False,'message':'Full name required.'}),422
    if role not in ('admin','therapist'): return jsonify({'success':False,'message':'Invalid role.'}),422
    e=validate_password(password)
    if e: return jsonify({'success':False,'message':e[0]}),422
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'INSERT INTO users (username,password_hash,full_name,role,created_at) VALUES ({ph()},{ph()},{ph()},{ph()},{ph()})',
                  (username,generate_password_hash(password,'pbkdf2:sha256:600000'),full_name,role,datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        uid=c.lastrowid;conn.commit();conn.close()
        return jsonify({'success':True,'user_id':uid})
    except Exception as ex:
        if 'UNIQUE' in str(ex) or 'Duplicate' in str(ex): return jsonify({'success':False,'message':'Username taken.'}),409
        return jsonify({'success':False,'message':'Could not create account.'}),500

@app.route('/admin/delete-user/<int:uid>',methods=['DELETE'])
@api_admin_required
def admin_delete_user(uid):
    if uid==session['user_id']: return jsonify({'success':False,'message':'Cannot delete own account.'}),400
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT id FROM users WHERE id={ph()}',(uid,))
        if not c.fetchone(): conn.close();return jsonify({'success':False,'message':'Not found.'}),404
        c.execute(f'DELETE FROM password_reset_tokens WHERE user_id={ph()}',(uid,))
        c.execute(f'DELETE FROM users WHERE id={ph()}',(uid,))
        conn.commit();conn.close()
        return jsonify({'success':True})
    except Exception as ex:
        return jsonify({'success':False,'message':'Could not delete.'}),500

@app.route('/admin/generate-reset/<int:uid>',methods=['POST'])
@api_admin_required
def admin_generate_reset(uid):
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT username FROM users WHERE id={ph()}',(uid,))
        user=c.fetchone()
        if not user: conn.close();return jsonify({'success':False,'message':'Not found.'}),404
        c.execute(f'DELETE FROM password_reset_tokens WHERE user_id={ph()}',(uid,))
        raw=secrets.token_urlsafe(32);h=hashlib.sha256(raw.encode()).hexdigest()
        c.execute(f'INSERT INTO password_reset_tokens (user_id,token_hash,expires_at) VALUES ({ph()},{ph()},{ph()})',(uid,h,time.time()+1800))
        conn.commit();conn.close()
        return jsonify({'success':True,'reset_url':request.host_url.rstrip('/')+url_for('reset_password',token=raw)})
    except Exception: return jsonify({'success':False,'message':'Could not generate link.'}),500

# =============================================================================
#  PAGE ROUTES
# =============================================================================

@app.route('/')
@login_required
def index():
    return render_template('index.html',user=session.get('full_name'),
                           is_admin=(session.get('role')=='admin'),csrf_token=generate_csrf())

@app.route('/register')
@login_required
def register(): return render_template('register.html',csrf_token=generate_csrf())

@app.route('/patients')
@login_required
def patients():
    conn=get_connection();c=conn.cursor()
    c.execute('SELECT id,full_name,national_id,date_of_birth,gender FROM patients ORDER BY full_name')
    pl=c.fetchall();conn.close()
    return render_template('patients.html',patients=pl,csrf_token=generate_csrf())

@app.route('/patient/<int:pid>')
@login_required
def patient_sessions(pid):
    conn=get_connection();c=conn.cursor()
    c.execute(f'SELECT * FROM patients WHERE id={ph()}',(pid,))
    patient=c.fetchone()
    if not patient: conn.close();abort(404)
    c.execute(f'SELECT id,session_date,session_time,duration_minutes,vr_game FROM sessions_data WHERE patient_id={ph()} ORDER BY session_date DESC,session_time DESC',(pid,))
    sessions=c.fetchall();conn.close()
    return render_template('patient_sessions.html',patient=patient,sessions=sessions,csrf_token=generate_csrf())

@app.route('/session/<int:sid>')
@login_required
def session_details(sid):
    conn=get_connection();c=conn.cursor()
    c.execute(f'SELECT s.*,p.full_name,p.national_id FROM sessions_data s JOIN patients p ON s.patient_id=p.id WHERE s.id={ph()}',(sid,))
    sess=c.fetchone();conn.close()
    if not sess: abort(404)
    emg_metrics=None
    try:
        if sess[8]: emg_metrics=json.loads(sess[8])
    except Exception: pass
    return render_template('session_details.html',session=sess,emg_metrics=emg_metrics,csrf_token=generate_csrf())

@app.route('/patient/<int:pid>/edit')
@login_required
def edit_patient_page(pid):
    conn=get_connection();c=conn.cursor()
    c.execute(f'SELECT * FROM patients WHERE id={ph()}',(pid,))
    patient=c.fetchone();conn.close()
    if not patient: abort(404)
    return render_template('edit_patient.html',patient=patient,csrf_token=generate_csrf())

@app.route('/patient/<int:pid>/edit',methods=['PUT'])
@api_login_required
def update_patient(pid):
    data=request.get_json(silent=True) or {}
    errs=validate_patient(data)
    if errs: return jsonify({'success':False,'message':' '.join(errs)}),422
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT id FROM patients WHERE id={ph()}',(pid,))
        if not c.fetchone(): conn.close();return jsonify({'success':False,'message':'Not found.'}),404
        c.execute(f'''UPDATE patients SET full_name={ph()},national_id={ph()},date_of_birth={ph()},
                      gender={ph()},address={ph()},phone_number={ph()},height={ph()},weight={ph()},
                      date_of_referral={ph()},referring_physician={ph()},medical_diagnosis={ph()},
                      previous_surgical_care={ph()},recent_physical_condition={ph()} WHERE id={ph()}''',
                  (_s(data['full_name'],200),_s(data['national_id'],50),_s(data['date_of_birth'],10),
                   _s(data['gender'],10),_s(data.get('address'),500),_s(data.get('phone_number'),30),
                   float(data.get('height') or 0),float(data.get('weight') or 0),
                   _s(data.get('date_of_referral'),10) or None,_s(data.get('referring_physician'),200),
                   _s(data.get('medical_diagnosis'),2000),_s(data.get('previous_surgical_care'),2000),
                   _s(data.get('recent_physical_condition'),2000),pid))
        conn.commit();conn.close()
        return jsonify({'success':True,'message':'Patient updated successfully!'})
    except Exception as ex:
        if 'UNIQUE' in str(ex) or 'Duplicate' in str(ex): return jsonify({'success':False,'message':'National ID already exists.'}),409
        return jsonify({'success':False,'message':'Database error.'}),500

@app.route('/control/<int:pid>')
@login_required
def control(pid):
    conn=get_connection();c=conn.cursor()
    c.execute(f'SELECT id,full_name FROM patients WHERE id={ph()}',(pid,))
    patient=c.fetchone();conn.close()
    if not patient: abort(404)
    return render_template('control.html',patient=patient,csrf_token=generate_csrf())

@app.route('/demo')
@login_required
def demo():
    """Interactive therapist demo — simulated session, no real hardware needed."""
    return render_template('demo.html',
                           user=session.get('full_name'),
                           csrf_token=generate_csrf())

# =============================================================================
#  API ROUTES
# =============================================================================

@app.route('/register_patient',methods=['POST'])
@api_login_required
def register_patient():
    data=request.get_json(silent=True) or {}
    errs=validate_patient(data)
    if errs: return jsonify({'success':False,'message':' '.join(errs)}),422
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'''INSERT INTO patients (full_name,national_id,date_of_birth,gender,address,phone_number,
                      height,weight,date_of_referral,referring_physician,medical_diagnosis,
                      previous_surgical_care,recent_physical_condition,registration_date)
                      VALUES ({','.join([ph()]*14)})''',
                  (_s(data['full_name'],200),_s(data['national_id'],50),_s(data['date_of_birth'],10),
                   _s(data['gender'],10),_s(data.get('address'),500),_s(data.get('phone_number'),30),
                   float(data.get('height') or 0),float(data.get('weight') or 0),
                   _s(data.get('date_of_referral'),10) or None,_s(data.get('referring_physician'),200),
                   _s(data.get('medical_diagnosis'),2000),_s(data.get('previous_surgical_care'),2000),
                   _s(data.get('recent_physical_condition'),2000),datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        conn.commit();conn.close()
        return jsonify({'success':True,'message':'Patient registered successfully!'})
    except Exception as ex:
        if 'UNIQUE' in str(ex) or 'Duplicate' in str(ex): return jsonify({'success':False,'message':'National ID already exists.'})
        return jsonify({'success':False,'message':'Database error.'}),500

@app.route('/delete_patient/<int:pid>',methods=['DELETE'])
@api_login_required
def delete_patient(pid):
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT id FROM patients WHERE id={ph()}',(pid,))
        if not c.fetchone(): conn.close();return jsonify({'success':False,'message':'Not found.'}),404
        c.execute(f'DELETE FROM sessions_data WHERE patient_id={ph()}',(pid,))
        c.execute(f'DELETE FROM patients WHERE id={ph()}',(pid,))
        conn.commit();conn.close()
        return jsonify({'success':True})
    except Exception: return jsonify({'success':False,'message':'Could not delete.'}),500

@app.route('/delete_session/<int:sid>',methods=['DELETE'])
@api_login_required
def delete_session_route(sid):
    try:
        conn=get_connection();c=conn.cursor()
        c.execute(f'SELECT patient_id FROM sessions_data WHERE id={ph()}',(sid,))
        row=c.fetchone()
        if not row: conn.close();return jsonify({'success':False,'message':'Not found.'}),404
        c.execute(f'DELETE FROM sessions_data WHERE id={ph()}',(sid,))
        conn.commit();conn.close()
        return jsonify({'success':True,'patient_id':row[0]})
    except Exception: return jsonify({'success':False,'message':'Could not delete.'}),500

@app.route('/save_session',methods=['POST'])
@api_login_required
def save_session_data():
    data=request.get_json(silent=True) or {}
    try: pid=int(data['patient_id'])
    except: return jsonify({'success':False,'message':'Invalid patient_id.'}),422
    vr_game=_s(data.get('vr_game'),200)
    if vr_game not in ALLOWED_VR_GAMES: vr_game='Unknown'
    raw_emg=data.get('emg_data',[])
    emg_clean=[float(v) for v in raw_emg if isinstance(v,(int,float))] if isinstance(raw_emg,list) else []
    try: mvc_ref_mv=float(data.get('emg_mvc_ref',7400.0))
    except: mvc_ref_mv=7400.0

    # Compute fuzzy clinical metrics server-side
    emg_metrics_json=None
    if emg_clean:
        m=compute_emg_metrics(emg_clean,mvc_ref_mv)
        if m: emg_metrics_json=json.dumps(m)

    try:
        conn=get_connection();c=conn.cursor()

        # Fetch patient info needed for the CSV filename/header
        c.execute(f'SELECT full_name,national_id FROM patients WHERE id={ph()}',(pid,))
        patient_row=c.fetchone()
        patient_name   = patient_row[0] if patient_row else 'Unknown'
        national_id_val= patient_row[1] if patient_row else 'Unknown'

        c.execute(f'''INSERT INTO sessions_data (patient_id,session_date,session_time,duration_minutes,
                      vr_game,emg_data,notes,emg_metrics) VALUES ({','.join([ph()]*8)})''',
                  (pid,_s(data.get('session_date'),10),_s(data.get('session_time'),8),
                   int(data.get('duration_minutes') or 0),vr_game,
                   json.dumps(emg_clean),_s(data.get('notes'),5000),emg_metrics_json))
        sid=c.lastrowid;conn.commit();conn.close()

        # ── Auto-save CSV to local disk D (non-blocking, errors are only logged) ──
        emg_metrics_dict = json.loads(emg_metrics_json) if emg_metrics_json else None
        _auto_save_emg_csv(
            session_id   = sid,
            patient_name = patient_name,
            national_id  = national_id_val,
            session_date = _s(data.get('session_date'), 10),
            session_time = _s(data.get('session_time'), 8),
            vr_game      = vr_game,
            emg_clean    = emg_clean,
            mvc_ref_mv   = mvc_ref_mv,
            emg_metrics  = emg_metrics_dict,
        )

        return jsonify({'success':True,'session_id':sid})
    except Exception as ex:
        app.logger.error('save_session: %s',ex)
        return jsonify({'success':False,'message':'Could not save session.'}),500

# =============================================================================
#  PDF GENERATION
# =============================================================================

# Maps internal activation level codes to clinical MRC-grade descriptions
_CLINICAL_LEVEL = {
    'REST':     'No significant muscle activity',
    'LOW':      'Mild voluntary contraction (MRC Grade 2)',
    'MODERATE': 'Active contraction against gravity (MRC Grade 3)',
    'HIGH':     'Contraction against resistance (MRC Grade 4)',
    'MAXIMAL':  'Full voluntary contraction (MRC Grade 5)',
}

@app.route('/generate_pdf/<int:sid>')
@login_required
def generate_pdf(sid):
    conn=get_connection();c=conn.cursor()
    c.execute(f'SELECT s.*,p.* FROM sessions_data s JOIN patients p ON s.patient_id=p.id WHERE s.id={ph()}',(sid,))
    row=c.fetchone();conn.close()
    if not row: abort(404)

    buffer=io.BytesIO();doc=SimpleDocTemplate(buffer,pagesize=A4)
    elems=[];styles=getSampleStyleSheet()
    title_st=ParagraphStyle('T',parent=styles['Heading1'],fontSize=20,
                             textColor=colors.HexColor('#2C3E50'),spaceAfter=16,alignment=TA_CENTER)
    h2_st=ParagraphStyle('H2',parent=styles['Heading2'],textColor=colors.HexColor('#667eea'),spaceAfter=6)

    elems.append(Paragraph('EG Physio CDPR — Clinical Session Report',title_st))
    elems.append(Spacer(1,0.15*inch))

    def tbl(rows):
        t=Table(rows,colWidths=[2.2*inch,3.8*inch])
        t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),0.5,colors.grey),
                                ('BACKGROUND',(0,0),(0,-1),colors.HexColor('#EEF2FF')),
                                ('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),
                                ('FONTSIZE',(0,0),(-1,-1),9)]))
        return t

    elems.append(Paragraph('Patient Information',h2_st))
    elems.append(tbl([['Full Name:',str(row[10])],['National ID:',str(row[11])],
                       ['Date of Birth:',str(row[12])],['Gender:',str(row[13])],
                       ['Referring Physician:',str(row[19] or 'N/A')],
                       ['Diagnosis:',str(row[20] or 'N/A')]]))
    elems.append(Spacer(1,0.15*inch))
    elems.append(Paragraph('Session Information',h2_st))
    elems.append(tbl([['Date:',str(row[2])],['Time:',str(row[3])],
                       ['Duration:',f'{row[4]} minutes'],['Therapeutic Exercise:',str(row[5])]]))
    elems.append(Spacer(1,0.15*inch))

    if row[7]:
        elems.append(Paragraph('Clinical Notes',h2_st))
        elems.append(Paragraph(str(row[7]),styles['Normal']));elems.append(Spacer(1,0.1*inch))

    # ── EMG clinical summary ──────────────────────────────────────────────────
    emg_metrics=None
    try:
        if row[8]: emg_metrics=json.loads(row[8])
    except Exception: pass

    if emg_metrics:
        cal_status = 'Patient-specific calibration applied' if emg_metrics.get('mvc_calibrated') else 'Standard reference values applied'
        dominant   = emg_metrics.get('overall_dominant','—')
        dominant_label = _CLINICAL_LEVEL.get(dominant, dominant)
        peak_pct   = emg_metrics.get('peak_pct_mvc','—')
        mean_pct   = emg_metrics.get('mean_pct_mvc','—')
        active_s   = emg_metrics.get('active_duration_s','—')
        active_pct = emg_metrics.get('active_pct','—')
        effort     = emg_metrics.get('weighted_activation','—')

        elems.append(Paragraph('EMG Clinical Summary',h2_st))
        elems.append(tbl([
            ['Calibration Status',       cal_status],
            ['Peak Muscle Activation',   f"{peak_pct} % of maximum voluntary contraction"],
            ['Mean Muscle Activation',   f"{mean_pct} % of maximum voluntary contraction"],
            ['Effort Index',             f"{effort}  (0 = no effort, 1 = maximal effort)"],
            ['Active Muscle Duration',   f"{active_s} s  ({active_pct} % of session)"],
            ['Predominant Effort Level', dominant_label],
        ]))
        elems.append(Spacer(1,0.1*inch))

        # Muscle activation level distribution bar chart
        try:
            mm=emg_metrics.get('mean_memberships',{})
            clinical_labels=['No Activity','Mild','Moderate','Strong','Maximal']
            internal_labels=FUZZY_LABELS
            values=[mm.get(l,0) for l in internal_labels]
            bar_colors=FUZZY_COLORS

            fig,ax=plt.subplots(figsize=(6,2.2))
            bars=ax.barh(clinical_labels,values,color=bar_colors,edgecolor='white',linewidth=0.5)
            ax.set_xlim(0,1)
            ax.set_xlabel('Average Activation Degree (0–1)',fontsize=9)
            ax.set_title('Muscle Activation Level Distribution Over Session',fontsize=10,fontweight='bold')
            for bar,val in zip(bars,values):
                ax.text(min(val+0.02,0.95),bar.get_y()+bar.get_height()/2,
                        f'{val:.3f}',va='center',fontsize=8,fontweight='bold')
            ax.grid(axis='x',alpha=0.3);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            plt.tight_layout()
            ibuf=io.BytesIO();plt.savefig(ibuf,format='png',dpi=150,bbox_inches='tight')
            ibuf.seek(0);plt.close()
            elems.append(Image(ibuf,width=5.5*inch,height=2*inch))
            elems.append(Spacer(1,0.1*inch))
        except Exception as ex: app.logger.warning('Activation chart error: %s',ex)

    # ── EMG signal chart ──────────────────────────────────────────────────────
    if row[6]:
        try:
            emg_data=json.loads(row[6])
            if emg_data:
                mvc_ref=emg_metrics.get('mvc_ref_mv',7400) if emg_metrics else 7400
                time_ax=[i/50.0 for i in range(len(emg_data))]
                pct=[min(v/mvc_ref*100,120) for v in emg_data]

                fig,ax=plt.subplots(figsize=(7,3))
                ax.fill_between(time_ax,pct,alpha=0.2,color='#667eea')
                ax.plot(time_ax,pct,color='#667eea',linewidth=1.5)
                # Clinical activation threshold lines
                for y,col,lbl in [(5,'#a0aec0','No Activity'),(15,'#68d391','Mild'),
                                   (45,'#f6ad55','Moderate'),(75,'#f56565','Strong'),(90,'#9b2c2c','Maximal')]:
                    ax.axhline(y=y,color=col,linestyle='--',linewidth=0.8,alpha=0.7)
                    ax.text(time_ax[-1]*1.005,y,lbl,va='center',fontsize=7,color=col)
                ax.set_xlabel('Time (seconds)')
                ax.set_ylabel('Muscle Activation (% of Max Voluntary Contraction)')
                ax.set_title('EMG Signal — Muscle Activation Over Session',fontweight='bold',fontsize=10)
                ax.set_ylim(0,max(110,max(pct)*1.05));ax.grid(True,alpha=0.3)
                plt.tight_layout()
                ibuf=io.BytesIO();plt.savefig(ibuf,format='png',dpi=150,bbox_inches='tight')
                ibuf.seek(0);plt.close()
                elems.append(Paragraph('EMG Signal Recording',h2_st))
                elems.append(Image(ibuf,width=6*inch,height=2.5*inch))
        except Exception as ex: app.logger.warning('EMG chart error: %s',ex)

    doc.build(elems);buffer.seek(0)
    return send_file(buffer,mimetype='application/pdf',as_attachment=True,
                     download_name=f'session_report_{sid}.pdf')

# =============================================================================
#  WEBSOCKET
# =============================================================================

# Server-side device presence tracking.
# _online_devices  : set of device names currently online  e.g. {'esp32'}
# _device_sid      : maps SocketIO session-id → device name
#                    so we can mark a device offline when its socket drops.
_online_devices: set = set()
_device_sid: dict    = {}   # sid -> device name

@socketio.on('connect')
def handle_connect():
    """Replay current device presence to every newly-connected browser."""
    for device in _online_devices:
        emit('device_online', {'device': device})

@socketio.on('disconnect')
def handle_disconnect():
    """Mark the device offline when its WebSocket drops (e.g. ESP32 unplugged)."""
    from flask_socketio import disconnect
    from flask import request as _req
    sid    = _req.sid
    device = _device_sid.pop(sid, None)
    if device and device in _online_devices:
        _online_devices.discard(device)
        emit('device_offline', {'device': device}, broadcast=True)
        app.logger.info('Device auto-offline (disconnect): %s  sid=%s', device, sid)

@socketio.on('robot_command')
def handle_robot_command(data):
    if data.get('command') not in ('START','STOP','CALIBRATE',
                                   'CAL_REST_START','CAL_REST_STOP',
                                   'CAL_MVC_START','CAL_MVC_STOP'):
        return {'status':'rejected'}
    emit('esp32_command',data,broadcast=True);return {'status':'sent'}

@socketio.on('emg_data')
def handle_emg_data(data):
    """
    Full fuzzy payload from ESP32:
    value, pct_mvc, mu_rest, mu_low, mu_mod, mu_high, mu_max,
    level, is_active, mvc_ref, calibrated, wa
    """
    emit('emg_update',data,broadcast=True)

@socketio.on('emg_mvc_set')
def handle_emg_mvc_set(data): emit('emg_mvc_update',data,broadcast=True)

@socketio.on('emg_calibrating')
def handle_emg_calibrating(data): emit('emg_calibrating',data,broadcast=True)

@socketio.on('emg_cal_rest_result')
def handle_emg_cal_rest_result(data): emit('emg_cal_rest_result',data,broadcast=True)

@socketio.on('device_online')
def handle_device_online(data):
    from flask import request as _req
    device = data.get('device')
    # Update: Track esp32_master
    if device in ('esp32', 'esp32_master', 'vr_headset'):
        _online_devices.add(device)
        _device_sid[_req.sid] = device   # remember which session owns this device
        emit('device_online', {'device': device}, broadcast=True)

@socketio.on('device_offline')
def handle_device_offline(data):
    from flask import request as _req
    device = data.get('device')
    # Update: Track esp32_master
    if device in ('esp32', 'esp32_master', 'vr_headset'):
        _online_devices.discard(device)
        _device_sid.pop(_req.sid, None)
        emit('device_offline', {'device': device}, broadcast=True)

# Add: Forward manual robot movements to Master ESP32
@socketio.on('motion_command')
def handle_motion_command(data):
    """Forwards manual direction/pulse commands to the Master ESP32"""
    emit('esp32_master_cmd', data, broadcast=True)
    return {'status': 'sent'}

if __name__=='__main__':
    init_db()
    debug_mode=os.environ.get('FLASK_DEBUG','false').lower()=='true'
    socketio.run(app,host='0.0.0.0',port=5000,debug=debug_mode)