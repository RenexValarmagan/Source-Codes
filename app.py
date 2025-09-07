import os
import uuid
import datetime as dt
from typing import Optional, List, Dict

from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user, login_required, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash

# ================== CONFIG ==================
APP_SECRET = os.getenv("APP_SECRET", "change-me")
DB_URL     = os.getenv("DATABASE_URL",
    "mysql+pymysql://cf_user:Str0ngPass!@localhost:3306/course_feedback?charset=utf8mb4"
)
MODEL_DIR  = os.getenv("MODEL_DIR", os.path.join("bert_results", "best_model"))

app = Flask(__name__)
app.config["SECRET_KEY"] = APP_SECRET
app.config["SQLALCHEMY_DATABASE_URI"] = DB_URL
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"

# ================== MODELS ==================
class User(db.Model, UserMixin):
    __tablename__ = "users"
    id            = db.Column(db.Integer, primary_key=True)
    email         = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role          = db.Column(db.String(32), default="student")  # 'student' or 'admin'
    created_at    = db.Column(db.DateTime, default=dt.datetime.utcnow, nullable=False)

    def check(self, pw): return check_password_hash(self.password_hash, pw)

class Student(db.Model):
    __tablename__ = "students"
    user_id   = db.Column(db.Integer, db.ForeignKey("users.id"), primary_key=True)
    pseudo_id = db.Column(db.String(64), unique=True, index=True, nullable=False)

class Course(db.Model):
    __tablename__ = "courses"
    id    = db.Column(db.Integer, primary_key=True)
    code  = db.Column(db.String(64), unique=True, nullable=False)
    name  = db.Column(db.String(255), nullable=False)
    dept  = db.Column(db.String(255))

class Review(db.Model):
    __tablename__ = "reviews"
    id              = db.Column(db.Integer, primary_key=True)
    course_id       = db.Column(db.Integer, db.ForeignKey("courses.id"), nullable=False)
    pseudo_id       = db.Column(db.String(64), index=True, nullable=False)  # anonymous handle
    rating          = db.Column(db.Integer, nullable=False)                 # 1..5
    text            = db.Column(db.Text, nullable=False)
    sentiment_label = db.Column(db.Integer, nullable=False)                 # 0=neg,1=pos,2=neutral
    created_at      = db.Column(db.DateTime, default=dt.datetime.utcnow, nullable=False)

# Create tables & seed courses once
with app.app_context():
    db.create_all()
    if Course.query.count() == 0:
        db.session.add_all([
            Course(code="CS001", name="BSc (Hons) Data Science", dept="DS"),
            Course(code="CS002", name="BSc (Hons) Network Systems Engineering", dept="NS"),
            Course(code="CS003", name="BSc (Hons) Software Engineering", dept="SE"),
            Course(code="CS004", name="BSc (Hons) Information Technology", dept="IT"),
            Course(code="CS005", name="BSc (Hons) Business Information Systems", dept="BIS"),
        ])
        db.session.commit()

@login_manager.user_loader
def load_user(uid): return User.query.get(int(uid))

# ======== Sentiment: BERT with Safe Neutral Overrides ========
def _load_model():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        mdl.eval()
        print(f"[info] BERT loaded: {MODEL_DIR}")
        return tok, mdl
    except Exception as e:
        print("[warn] Could not load BERT model. Fallback rules will be used. Reason:", e)
        return None, None

TOKENIZER, BERT_MODEL = _load_model()
DEVICE = "cpu"

NEUTRAL_PHRASES = [
    "neither good nor bad", "average", "okay overall", "just okay",
    "nothing special", "balanced experience", "fine overall",
    "not bad not great", "moderate", "mixed feelings", "some good some bad"
]
WEAK_NEUTRAL_HINTS = [
    "okay", "average", "fine", "decent", "nothing special",
    "not too difficult but not very engaging", "repetitive", "so-so", "mediocre"
]

POS_WORDS = set("excellent amazing outstanding fantastic great good supportive helpful engaging friendly enjoyable love loved awesome brilliant superb impressive satisfied happy recommend welcoming".split())
NEG_WORDS = set("bad poor terrible awful horrible disappointing disorganised disorganized confusing stressful frustrating delay delayed delays lack lacking worst hate unacceptable rubbish poorly badly unresponsive unhelpful".split())

def simple_sentiment(text: str) -> int:
    txt = (text or "").lower()
    import re
    tokens = re.findall(r"[a-z']+", txt)
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    if pos - neg > 0: return 1
    if pos - neg < 0: return 0
    return 2

def predict_sentiment(text: str, rating: Optional[int] = None, max_len: int = 192) -> int:
    t = (text or "").lower().strip()
    # Hard neutral first
    if any(p in t for p in NEUTRAL_PHRASES): return 2

    if TOKENIZER and BERT_MODEL:
        import torch
        enc = TOKENIZER([text], truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = BERT_MODEL(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred = int(probs.argmax())
        # Soft neutral if mid rating or weak hints + low confidence
        if rating == 3 and (probs[pred] < 0.65 or any(h in t for h in WEAK_NEUTRAL_HINTS)):
            return 2
        if probs.max() < 0.50 and any(h in t for h in WEAK_NEUTRAL_HINTS):
            return 2
        return pred
    return simple_sentiment(text)

# ======== Improvement extractor (negative signals) ========
IMPROVE_PATTERNS = [
    ("labs / equipment issues",    ["lab", "equipment", "broken", "outdated", "technical issue", "tech issue"]),
    ("organization / structure",   ["poorly structured", "disorganized", "disorganised", "structure", "timetable", "schedule"]),
    ("feedback & support",         ["lack of support", "unresponsive", "no support", "feedback", "help", "support"]),
    ("lectures & content quality", ["boring", "repetitive", "outdated content", "not engaging", "slides", "lectures"]),
    ("admin & communication",      ["admin", "communication", "late", "delay", "delays", "announcement"]),
]

def extract_improvements(texts: List[str], top_k: int = 3) -> List[Dict]:
    out, examples = {}, {}
    for t in texts:
        low = (t or "").lower()
        for label, keys in IMPROVE_PATTERNS:
            if any(k in low for k in keys):
                out[label] = out.get(label, 0) + 1
                examples.setdefault(label, []).append(t)
    ranked = sorted(out.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {"phrase": lab, "count": cnt, "examples": examples.get(lab, [])[:2]}
        for lab, cnt in ranked
    ]

def is_admin(): return current_user.is_authenticated and current_user.role == "admin"

# ================== ROUTES ==================
@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for("admin_dashboard" if is_admin() else "student_dashboard"))
    return redirect(url_for("login"))

@app.route("/signup", methods=["GET","POST"])
def signup():
    if request.method == "POST":
        email = request.form.get("email","").strip().lower()
        pw    = request.form.get("password","")
        if not email or not pw:
            flash("Email and password required", "danger"); return redirect(url_for("signup"))
        if User.query.filter_by(email=email).first():
            flash("Email already registered", "warning"); return redirect(url_for("signup"))
        u = User(email=email, password_hash=generate_password_hash(pw), role="student")
        db.session.add(u); db.session.flush()
        db.session.add(Student(user_id=u.id, pseudo_id=str(uuid.uuid4())))
        db.session.commit()
        login_user(u)
        return redirect(url_for("student_dashboard"))
    return render_template("signup.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email","").strip().lower()
        pw    = request.form.get("password","")
        u = User.query.filter_by(email=email).first()
        if not u or not u.check(pw):
            flash("Invalid credentials", "danger"); return redirect(url_for("login"))
        login_user(u)
        return redirect(url_for("admin_dashboard" if u.role=="admin" else "student_dashboard"))
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

# One-time helper to create admin
@app.route("/create-admin")
def create_admin():
    if User.query.filter_by(role="admin").first():
        return "Admin already exists. Remove this route in production.", 200
    u = User(email="admin@example.com", password_hash=generate_password_hash("admin123"), role="admin")
    db.session.add(u); db.session.commit()
    return "Admin created: admin@example.com / admin123", 200

# -------- Student --------
@app.route("/student")
@login_required
def student_dashboard():
    if is_admin(): return redirect(url_for("admin_dashboard"))
    courses = Course.query.order_by(Course.code).all()
    return render_template("student_dashboard.html", courses=courses)

@app.route("/student/submit", methods=["POST"])
@login_required
def submit_review():
    if is_admin(): return redirect(url_for("admin_dashboard"))
    try:
        course_id = int(request.form.get("course_id"))
        rating    = int(request.form.get("rating"))
    except Exception:
        flash("Course and rating are required", "danger")
        return redirect(url_for("student_dashboard"))

    text = (request.form.get("text") or "").strip()
    if not (1 <= rating <= 5) or not text:
        flash("Rating (1..5) and feedback are required", "danger")
        return redirect(url_for("student_dashboard"))

    stu = Student.query.filter_by(user_id=current_user.id).first()
    if not stu:
        flash("Student profile missing", "danger"); return redirect(url_for("student_dashboard"))

    label = predict_sentiment(text, rating=rating)
    r = Review(course_id=course_id, pseudo_id=stu.pseudo_id, rating=rating, text=text, sentiment_label=label)
    db.session.add(r); db.session.commit()
    flash("Thanks! Your anonymous feedback was submitted.", "success")
    return redirect(url_for("student_dashboard"))

# -------- Admin --------
@app.route("/admin/login", methods=["GET","POST"])
def admin_login():
    if request.method == "POST":
        email = request.form.get("email","").strip().lower()
        pw    = request.form.get("password","")
        u = User.query.filter_by(email=email, role="admin").first()
        if not u or not u.check(pw):
            flash("Invalid admin credentials", "danger"); return redirect(url_for("admin_login"))
        login_user(u); return redirect(url_for("admin_dashboard"))
    return render_template("admin_login.html")

@app.route("/admin")
@login_required
def admin_dashboard():
    if not is_admin(): return redirect(url_for("login"))
    from sqlalchemy import func, case
    rows = db.session.query(
        Course.id, Course.code, Course.name,
        func.count(Review.id),
        func.avg(Review.rating),
        func.sum(case((Review.sentiment_label==1,1), else_=0)),
        func.sum(case((Review.sentiment_label==2,1), else_=0)),
        func.sum(case((Review.sentiment_label==0,1), else_=0)),
    ).select_from(Course).outerjoin(Review, Review.course_id==Course.id)\
     .group_by(Course.id, Course.code, Course.name).order_by(Course.code).all()

    data = []
    for (cid, code, name, n, avg, pos, neu, neg) in rows:
        # improvement suggestions from NEGATIVE reviews only
        neg_texts = [r.text for r in Review.query.filter_by(course_id=cid).filter(Review.sentiment_label==0).all()]
        improve = extract_improvements(neg_texts, top_k=3) if neg_texts else []
        data.append({
            "course_id": cid, "code": code, "name": name,
            "n": int(n or 0),
            "avg_rating": float(avg or 0.0),
            "pos": int(pos or 0), "neu": int(neu or 0), "neg": int(neg or 0),
            "improve": [i["phrase"] for i in improve]   # short list for table
        })
    return render_template("admin_dashboard.html", data=data)

@app.route("/admin/course/<int:course_id>")
@login_required
def admin_course(course_id: int):
    if not is_admin(): return redirect(url_for("login"))
    course  = Course.query.get_or_404(course_id)
    reviews = Review.query.filter_by(course_id=course_id).order_by(Review.created_at.desc()).all()
    # Detailed improvements here too
    neg_texts = [r.text for r in reviews if r.sentiment_label == 0]
    improvements = extract_improvements(neg_texts, top_k=5) if neg_texts else []
    return render_template("admin_course.html", course=course, reviews=reviews, improvements=improvements)

# -------- PDF export --------
@app.route("/admin/course/<int:course_id>/report.pdf")
@login_required
def admin_course_pdf(course_id: int):
    if not is_admin(): return redirect(url_for("login"))
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import cm

    course  = Course.query.get_or_404(course_id)
    reviews = Review.query.filter_by(course_id=course_id).order_by(Review.created_at.desc()).all()

    n   = len(reviews)
    avg = sum(r.rating for r in reviews)/n if n else 0.0
    pos = sum(1 for r in reviews if r.sentiment_label==1)
    neu = sum(1 for r in reviews if r.sentiment_label==2)
    neg = sum(1 for r in reviews if r.sentiment_label==0)

    out_dir = "reports"; os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"course_{course_id}.pdf")

    c = canvas.Canvas(out_path, pagesize=A4)
    width, height = A4
    x, y = 2*cm, height - 2*cm

    c.setFont("Helvetica-Bold", 14)
    c.drawString(x, y, f"Course Report: {course.code} — {course.name}")
    y -= 0.8*cm
    c.setFont("Helvetica", 10)
    c.drawString(x, y, f"Generated: {dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    y -= 0.6*cm
    c.drawString(x, y, f"Total reviews: {n}   Avg rating: {avg:.2f}   Pos: {pos}   Neu: {neu}   Neg: {neg}")
    y -= 1.0*cm

    c.setFont("Helvetica-Bold", 11)
    c.drawString(x, y, "Latest Reviews:")
    y -= 0.6*cm
    c.setFont("Helvetica", 10)
    for r in reviews[:300]:
        line = f"[{r.created_at.strftime('%Y-%m-%d')}] Rating {r.rating} | Sentiment {label_name(r.sentiment_label)}:"
        for chunk in [line, r.text]:
            for seg in wrap_text(chunk, 90):
                if y < 2*cm:
                    c.showPage()
                    y = height - 2*cm
                    c.setFont("Helvetica", 10)
                c.drawString(x, y, seg)
                y -= 0.5*cm
        y -= 0.3*cm
    c.save()

    return send_file(out_path, mimetype="application/pdf", as_attachment=True,
                     download_name=os.path.basename(out_path))

# ---- Health endpoint to confirm BERT load ----
@app.route("/health/bert")
def health_bert():
    return jsonify({
        "bert_loaded": bool(TOKENIZER and BERT_MODEL),
        "device": DEVICE,
        "fallback_rule": bool(not (TOKENIZER and BERT_MODEL)),
        "model_dir": MODEL_DIR
    })

# Helpers
def label_name(i: int) -> str:
    return {0:"Neg", 1:"Pos", 2:"Neu"}.get(i, "Neu")

def wrap_text(s: str, width: int) -> list:
    words = s.split()
    lines, cur = [], []
    for w in words:
        if len(" ".join(cur + [w])) <= width:
            cur.append(w)
        else:
            lines.append(" ".join(cur)); cur = [w]
    if cur: lines.append(" ".join(cur))
    return lines

# -------- Run --------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
