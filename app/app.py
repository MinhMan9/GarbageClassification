"""Giao diện: streamlit run app/app.py --server.address localhost"""
import pandas as pd
import streamlit as st
from PIL import UnidentifiedImageError

from predict import CLASSES, FOOD, HAZARD, OTHER, RECYCLE, load_image, load_models, predict

THRESHOLD = 0.6   # dưới mức này thì không khẳng định nhóm phân loại


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_models():
    return load_models()


with st.sidebar:
    st.subheader(f"{len(CLASSES)} lớp mô hình nhận diện")
    for group in [RECYCLE, FOOD, OTHER, HAZARD]:
        names = [name for name, g in CLASSES.values() if g == group]
        st.markdown(f"**{group}**\n\n" + "\n".join(f"- {name}" for name in names))

st.title("Phân loại rác tại nguồn")
source = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Webcam"], horizontal=True)
if source == "Webcam":
    st.write("Đặt vật vào giữa khung hình: mô hình chỉ xét phần hình vuông ở giữa ảnh.")
    file = st.camera_input("Chụp ảnh")
else:
    file = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "webp"])

if file is not None:
    try:
        img = load_image(file)
    except (UnidentifiedImageError, OSError):
        st.error("Không đọc được ảnh này.")
        st.stop()

    st.image(img, width=360)
    ranking = predict(img, get_models())
    label, confidence = ranking[0]
    name, group = CLASSES[label]

    if confidence < THRESHOLD:
        st.subheader("Mô hình không chắc chắn")
        st.write(f"Dự đoán gần nhất: {name} ({confidence:.1%}). Hãy kiểm tra lại bằng mắt hoặc chụp ảnh rõ hơn.")
    else:
        st.subheader(group)
        st.write(f"Loại rác: {name}. Độ tin cậy: {confidence:.1%}.")

    st.table(pd.DataFrame(
        [(CLASSES[l][0], f"{p:.1%}", CLASSES[l][1]) for l, p in ranking[:3]],
        columns=["Loại rác", "Xác suất", "Nhóm phân loại"],
    ))

    st.caption("Kết quả chỉ mang tính gợi ý. Rác bẩn hoặc gồm nhiều vật liệu có thể thuộc nhóm khác, "
               "và địa phương có thể quy định khác.")
