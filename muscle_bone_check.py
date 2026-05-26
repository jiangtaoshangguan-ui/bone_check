import streamlit as st
import torch
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="肌肉骨骼X光检测", page_icon="🦴")

@st.cache_resource
def load_model():
    return torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

model = load_model()

st.title("🦴 肌肉骨骼损伤 AI 检测")
st.warning("⚠️ 本工具仅用于学习演示，不替代医疗诊断")

upload = st.file_uploader("上传 X光 图片", type=["jpg","png","jpeg"])

if upload:
    img = Image.open(upload)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("原图")
        st.image(img)
    with st.spinner("检测中..."):
        res = model(img)
    with col2:
        st.subheader("检测结果")
        st.image(res.render()[0])
