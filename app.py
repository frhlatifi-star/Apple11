
import streamlit as st
import os, io, base64, time
import tensorflow as tf
from tensorflow.keras.utils import img_to_array
from PIL import Image, ImageFilter, ImageOps
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# ---------------- Page config & styles ----------------
st.set_page_config(page_title="دستیار هوشمند نهال سیب", page_icon="🍎", layout="wide")
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"]  {
    direction: rtl;
    text-align: right;
    font-family: 'Vazirmatn', sans-serif !important;
}
.stApp { background: linear-gradient(180deg, #f4fff6 0%, #e6f6ea 100%); }
.header { padding: 12px; border-radius: 12px; background: rgba(255,255,255,0.6); margin-bottom: 12px; }
.card { border-radius: 14px; padding: 14px; background: #fff; box-shadow: 0 6px 18px rgba(0,0,0,0.06); margin-bottom: 12px; }
.badge { display:inline-block; padding:6px 10px; border-radius:14px; font-weight:700; margin-left:8px; }
.badge.ok { background:#e6fffa; color:#0f5132; } .badge.warn { background:#fff7ed; color:#9a3412; } .badge.danger { background:#fee2e2; color:#7f1d1d; }
.stButton>button { background-color: #2f855a; color: white; border-radius: 8px; padding: 8px 12px; }
.sidebar .sidebar-content { padding-top: 10px; }
.small { font-size:13px; color:#475569; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header"><h2>🍎 دستیار هوشمند نهال سیب — نسخه پیشرفته</h2><p class="small">آپلود مرحله‌ای تصاویر، تحلیل وضعیت (هرس/آبیاری/تغذیه)، برنامه زمان‌بندی و گزارش‌گیری</p></div>', unsafe_allow_html=True)

# ---------------- Helpers / Analysis ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def try_load_model():
    try:
        return tf.keras.models.load_model(os.path.join(BASE_DIR, "leaf_model.h5"))
    except Exception:
        return None

model = try_load_model()
model_input_shape = model.input_shape if model is not None else None

def analyze_image_pil(img_pil):
    \"\"\"Analyze a PIL image and return simple visual metrics and recommendations.\"\"\"
    img_small = img_pil.resize((256,256))
    arr = np.asarray(img_small).astype(np.float32)
    # color ratios
    r,g,b = arr[...,0], arr[...,1], arr[...,2]
    total = np.maximum(r+g+b, 1.0)
    green_ratio = float(np.mean(g/total))
    red_ratio = float(np.mean(r/total))
    blue_ratio = float(np.mean(b/total))
    # masks for brown/yellow/dark
    brown_mask = (r>100) & (g<90) & (b<90)
    yellow_mask = (r>150) & (g>150) & (b<120)
    dark_mask = (r<60) & (g<60) & (b<60)
    brown_pct = float(brown_mask.mean())*100.0
    yellow_pct = float(yellow_mask.mean())*100.0
    dark_pct = float(dark_mask.mean())*100.0
    # edge density (proxy for branch/leaf complexity)
    edges = img_small.filter(ImageFilter.FIND_EDGES).convert("L")
    edges_arr = np.asarray(edges).astype(np.float32)
    edge_density = float((edges_arr>40).mean())*100.0
    # green pixel percent via simple threshold on green dominance
    green_mask = (g > r) & (g > b) & (g > 80)
    green_pct = float(green_mask.mean())*100.0

    # Detect likely issues via rules
    pruning_need = edge_density > 9.5 and green_pct > 12  # many edges + decent foliage -> pruning candidate
    water_stress = (green_ratio < 0.33) and (brown_pct + yellow_pct > 6)
    nutrient_def = (not water_stress) and (yellow_pct > 6) and (green_ratio < 0.40)

    recs = []
    badges = []
    if pruning_need:
        recs.append("✂️ هرس سبک: شاخه‌های متقاطع، خشک و پاجوش‌ها را حذف کنید تا تهویه و نور بهتر شود.")
        badges.append(("هرس", "warn"))
    else:
        badges.append(("هرس", "ok"))
    if water_stress:
        recs.append("💧 تنش آبی مشاهده شده؛ آبیاری عمیق ولی با فواصل مناسب انجام دهید. مالچ کمک می‌کند.")
        badges.append(("آبیاری", "danger"))
    else:
        badges.append(("آبیاری", "ok"))
    if nutrient_def:
        recs.append("🧪 زردی برگ‌ها ممکن است نشان‌دهنده کمبود تغذیه باشد؛ کود کامل متعادل (NPK) در مقدار کم به کار ببرید.")
        badges.append(("تغذیه", "warn"))
    else:
        badges.append(("تغذیه", "ok"))
    if not recs:
        recs.append("✅ وضعیت مناسب است؛ پایش دوره‌ای و برنامه غذایی/آبیاری را ادامه دهید.")

    metrics = {
        "green_pct": round(green_pct,1),
        "green_ratio_pct": round(green_ratio*100,1),
        "brown_pct": round(brown_pct,1),
        "yellow_pct": round(yellow_pct,1),
        "dark_pct": round(dark_pct,1),
        "edge_density": round(edge_density,1),
    }
    return metrics, badges, recs

def save_uploaded_image(sapling_id, uploaded_file, photo_date=None):
    # save to data/<sapling_id>/timestamp.jpg and return path
    folder = os.path.join(BASE_DIR, "data", sapling_id)
    os.makedirs(folder, exist_ok=True)
    ts = int(time.time()*1000)
    date_str = photo_date.strftime("%Y%m%d") if photo_date else datetime.now().strftime("%Y%m%d")
    filename = f"{date_str}_{ts}.jpg"
    path = os.path.join(folder, filename)
    img = Image.open(uploaded_file).convert("RGB")
    # auto-orient and save
    img = ImageOps.exif_transpose(img)
    img.save(path, format="JPEG", quality=85)
    return path, img

# ---------------- Session initialization ----------------
if 'saplings' not in st.session_state:
    st.session_state['saplings'] = {}  # id -> dict: name,variety,planted_date,images(list)
if 'schedule' not in st.session_state:
    # simple recurring schedule template (per sapling we will copy when needed)
    st.session_state['schedule'] = pd.DataFrame(columns=['sapling_id','date','activity','notes','done'])

# ---------------- Sidebar navigation ----------------
st.sidebar.markdown('## 🍏 منو')
page = st.sidebar.selectbox("بخش‌ها", ["داشبورد","مدیریت نهال‌ها","ثبت تصویر مرحله‌ای","تحلیل زمان-محور","برنامه زمان‌بندی","گزارش و خروجی","تنظیمات"])

# ---------------- Pages ----------------
# Dashboard: overview
if page == "داشبورد":
    st.header("📋 داشبورد کلی")
    saplings = st.session_state['saplings']
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("نهال‌ها (موجود)")
    if saplings:
        for sid, s in saplings.items():
            images = s.get('images', [])
            last = images[-1] if images else None
            cols = st.columns([3,1])
            with cols[0]:
                st.markdown(f\"\"\"<strong>{s['name']}</strong> — {s.get('variety','')}<br><span class='small'>کاشته شده: {s.get('planted')}</span>\"\"\", unsafe_allow_html=True)
                if last:
                    st.write(f"آخرین تصویر: {last['date']} — وضعیت: {', '.join(last.get('recs',[] )[:1])}")
            with cols[1]:
                if last:
                    st.image(last['path'], width=120)
                else:
                    st.write('—')
    else:
        st.info('هیچ نهالی ثبت نشده است. به بخش مدیریت نهال‌ها بروید.')
    st.markdown('</div>', unsafe_allow_html=True)

# Manage saplings
elif page == "مدیریت نهال‌ها":
    st.header("🌱 مدیریت نهال‌ها")
    with st.form("add_sapling_form"):
        name = st.text_input("نام نهال (مثلاً نهال ۱)")
        variety = st.text_input("گونه/اریه (اختیاری)")
        planted = st.date_input("تاریخ کاشت", value=datetime.today().date())
        if st.form_submit_button("ایجاد نهال"):
            sid = f"sap_{int(time.time()*1000)}"
            st.session_state['saplings'][sid] = {'name': name or sid, 'variety': variety, 'planted': str(planted), 'images': []}
            st.success("✅ نهال جدید ایجاد شد.")

    st.subheader("لیست نهال‌ها")
    for sid, s in st.session_state['saplings'].items():
        cols = st.columns([4,1,1])
        with cols[0]:
            st.markdown(f\"\"\"<strong>{s['name']}</strong> — {s.get('variety','')}<br><span class='small'>کاشته شده: {s.get('planted')}</span>\"\"\", unsafe_allow_html=True)
        with cols[1]:
            if st.button("مشاهده", key=f"view_{sid}"):
                st.session_state['_viewing'] = sid
        with cols[2]:
            if st.button("حذف", key=f"del_{sid}"):
                del st.session_state['saplings'][sid]
                st.experimental_rerun()

    if '_viewing' in st.session_state and st.session_state['_viewing'] in st.session_state['saplings']:
        sid = st.session_state['_viewing']
        s = st.session_state['saplings'][sid]
        st.markdown('<div class=\"card\">', unsafe_allow_html=True)
        st.subheader(f\"جزئیات {s['name']}\")
        st.write(pd.DataFrame(s.get('images',[])))
        st.markdown('</div>', unsafe_allow_html=True)

# Capture stage images
elif page == "ثبت تصویر مرحله‌ای":
    st.header("📷 ثبت تصویر مرحله‌ای نهال")
    sapling_list = [(k,v['name']) for k,v in st.session_state['saplings'].items()]
    if not sapling_list:
        st.info("ابتدا یک نهال در بخش مدیریت ایجاد کنید.")
    else:
        sid = st.selectbox("انتخاب نهال", [x[0] for x in sapling_list], format_func=lambda k: st.session_state['saplings'][k]['name'])
        photo_date = st.date_input("تاریخ عکس", value=datetime.today().date())
        up = st.file_uploader("آپلود تصویر کامل نهال (jpg/png)", type=["jpg","jpeg","png"])
        if up and st.button("ذخیره و تحلیل تصویر"):
            path, pil_img = save_uploaded_image(sid, up, photo_date)
            metrics, badges, recs = analyze_image_pil(pil_img)
            entry = {'date': str(photo_date), 'path': path, 'metrics': metrics, 'badges': badges, 'recs': recs}
            st.session_state['saplings'][sid].setdefault('images', []).append(entry)
            st.success("✅ تصویر ذخیره و تحلیل شد.")
            # auto-schedule if recommendation requires action
            for name, tone in badges:
                if tone in ('warn','danger'):
                    # schedule for next day by default
                    sch = st.session_state['schedule']
                    sch = pd.concat([sch, pd.DataFrame([{'sapling_id': sid, 'date': str(datetime.today().date()+timedelta(days=1)), 'activity': name, 'notes': '; '.join(recs), 'done': False}])], ignore_index=True)
                    st.session_state['schedule'] = sch

# Timeline analysis
elif page == "تحلیل زمان-محور":
    st.header("📈 تحلیل چندمرحله‌ای تصویر و روند سلامت")
    sapling_list = list(st.session_state['saplings'].keys())
    if not sapling_list:
        st.info("ابتدا یک نهال اضافه کنید و چند تصویر ثبت کنید.")
    else:
        sid = st.selectbox("انتخاب نهال برای تحلیل", sapling_list, format_func=lambda k: st.session_state['saplings'][k]['name'])
        s = st.session_state['saplings'][sid]
        images = s.get('images',[])
        if not images:
            st.info("این نهال تصویری ندارد. لطفاً به بخش ثبت تصویر بروید.")
        else:
            # build dataframe of metrics
            rows = []
            for img in images:
                m = img['metrics']
                rows.append({'date': img['date'], **m, 'path': img['path']})
            df = pd.DataFrame(rows)
            df['date_dt'] = pd.to_datetime(df['date'])
            df = df.sort_values('date_dt')
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader('شاخص‌ها در طول زمان')
            st.dataframe(df[['date','green_pct','edge_density','brown_pct','yellow_pct']].reset_index(drop=True), use_container_width=True)
            # simple trend plot using matplotlib
            fig, ax = plt.subplots(figsize=(7,3))
            ax.plot(df['date_dt'], df['green_pct'], marker='o', label='سبزی (%)')
            ax.plot(df['date_dt'], df['edge_density'], marker='o', label='تراکم لبه (%)')
            ax.legend()
            ax.set_xlabel('تاریخ')
            ax.set_ylabel('درصد')
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)
            # aggregated recommendation based on last image and trend
            last = images[-1]
            recs = last['recs']
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader('پیشنهاد نهایی (بر اساس آخرین تصویر و روند)')
            for r in recs:
                st.write('• ' + r)
            st.markdown('</div>', unsafe_allow_html=True)

# Schedule management
elif page == "برنامه زمان‌بندی":
    st.header("📅 برنامه زمان‌بندی و یادآوری")
    sch = st.session_state['schedule']
    if sch.empty:
        st.info('فعلاً یادآوری یا برنامه‌ای وجود ندارد.')
    else:
        st.dataframe(sch, use_container_width=True)
        # allow marking done
        for i in sch.index:
            if not bool(sch.at[i,'done']):
                if st.button(f"علامت انجام شد: {sch.at[i,'activity']} برای {sch.at[i,'sapling_id']}", key=f"done_{i}"):
                    st.session_state['schedule'].at[i,'done'] = True
                    st.experimental_rerun()

# Reports & export
elif page == "گزارش و خروجی":
    st.header("⬇️ استخراج گزارش‌ها")
    sapling_list = list(st.session_state['saplings'].keys())
    if not sapling_list:
        st.info('ابتدا چند تصویر و نهال ثبت کنید.')
    else:
        sid = st.selectbox("انتخاب نهال برای خروجی", sapling_list, format_func=lambda k: st.session_state['saplings'][k]['name'])
        s = st.session_state['saplings'][sid]
        images = s.get('images',[])
        if images and st.button("ساخت گزارش Excel و ZIP تصاویر"):
            df_rows = []
            asset_paths = []
            for im in images:
                row = {'date': im['date'], **im['metrics'], 'recs': ' | '.join(im['recs']), 'path': os.path.basename(im['path'])}
                df_rows.append(row)
                asset_paths.append(im['path'])
            df = pd.DataFrame(df_rows)
            # save excel
            out_dir = os.path.join(BASE_DIR, "reports")
            os.makedirs(out_dir, exist_ok=True)
            excel_path = os.path.join(out_dir, f"{sid}_report.xlsx")
            df.to_excel(excel_path, index=False)
            # create zip with images + excel
            zip_path = os.path.join(out_dir, f"{sid}_full_report.zip")
            with open(zip_path, "wb") as zf:
                pass
            import zipfile
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(excel_path, arcname=os.path.basename(excel_path))
                for p in asset_paths:
                    zf.write(p, arcname=os.path.join("images", os.path.basename(p)))
            # provide download link
            with open(zip_path, "rb") as f:
                data = f.read()
            b64 = base64.b64encode(data).decode()
            href = f'<a href="data:application/zip;base64,{b64}" download="{sid}_full_report.zip">⬇️ دانلود فایل ZIP گزارش (Excel + تصاویر)</a>'
            st.markdown(href, unsafe_allow_html=True)
        else:
            st.info("برای این نهال تصویری ثبت نشده است." if not images else "برای ساخت گزارش روی دکمه کلیک کنید.")

# Settings
elif page == "تنظیمات":
    st.header("⚙️ تنظیمات")
    st.info("در این بخش می‌توانید تنظیمات پیشرفته را قرار دهید.")

