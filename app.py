from pathlib import Path
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
OUT = BASE / 'ket_qua'
FEATURES = ['Vat_lieu_chinh', 'Khoi_luong_g', 'Tinh_trang', 'Muc_do_ban']
st.set_page_config(page_title='Smart Waste | Nhóm 4', page_icon='♻️', layout='wide')
st.markdown("""
<style>
button[kind="primary"] {
    background-color: #166534 !important;
    color: #ffffff !important;
}

button[kind="primary"] p {
    color: #ffffff !important;
}

button[kind="primary"]:hover {
    background-color: #14532d !important;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
/* Nền tổng thể */
.stApp {
    background-color: #f7faf8;
    color: #111827;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #dff1e5;
}

/* Toàn bộ chữ */
html, body, [class*="css"] {
    color: #111827 !important;
}

/* Tiêu đề */
h1, h2, h3, h4, h5, h6 {
    color: #14532d !important;
    font-weight: 700 !important;
}

/* Đoạn văn, label, caption */
p, label, span, div {
    color: #111827 !important;
}

/* Input, selectbox, number input */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div,
textarea {
    background-color: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #94a3b8 !important;
}

/* Radio và sidebar text */
.stRadio label,
.stRadio div,
[data-testid="stSidebar"] * {
    color: #111827 !important;
}

/* Nút bấm */
.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    background-color: #166534 !important;
    color: white !important;
    border-radius: 8px !important;
    border: none !important;
    font-weight: 600 !important;
}

/* Khung info/warning/success */
[data-testid="stAlertContainer"] {
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)
@st.cache_data
def load_data():
    return pd.read_csv(BASE / 'du_lieu_rac_thai_chung.csv')

@st.cache_resource
def load_model():
    return joblib.load(OUT / 'decision_tree.joblib')

try:
    df = load_data()
    model = load_model()
except Exception as exc:
    st.error(f'Không tải được dữ liệu hoặc mô hình: {exc}')
    st.info('Kiểm tra file CSV và ket_qua/decision_tree.joblib. Nếu khác phiên bản scikit-learn, chạy lại huan_luyen_muc_2_5.py trong cùng môi trường Python rồi khởi động lại web.')
    st.stop()

labels = sorted(df['Nhom_chat_thai'].unique())
if 'history' not in st.session_state:
    st.session_state.history = []
if 'last_result' not in st.session_state:
    st.session_state.last_result = None

st.sidebar.title('♻️ SMART WASTE')
st.sidebar.caption('Nhóm 4 • UNETI')
page = st.sidebar.radio(
    "Điều hướng",
    [
        "Trang chủ",
        "Phân loại rác thải",
        "Phân loại bằng hình ảnh",
        "Lịch sử và thống kê",
        "Kết quả thực nghiệm",
        "Bộ dữ liệu nghiên cứu"
    ]
)
st.sidebar.info('Dữ liệu mô phỏng. Kết quả chỉ mang tính hỗ trợ, cần xác nhận trước khi xử lý rác thực tế.')

if page == 'Trang chủ':
    st.title('♻️ SMART WASTE')
    st.subheader('Ứng dụng Khoa học dữ liệu trong quản lý và phân loại rác thải sinh hoạt thông minh')
    st.write('Sản phẩm tiểu luận Nhóm 4 – UNETI. Hệ thống sử dụng mô hình Decision Tree và bốn đặc trưng đầu vào để phân loại vật phẩm.')
    a,b,c = st.columns(3)
    a.metric('Số mẫu nghiên cứu',len(df)); b.metric('Nhóm chất thải',len(labels)); c.metric('Thuật toán','Decision Tree')
    st.subheader('Ba nhóm chất thải')
    for label in labels: st.write('• '+label)
    st.info('Chọn Phân loại rác thải ở thanh bên để trải nghiệm mô hình.')
    st.caption('Mô hình thực nghiệm trên dữ liệu mô phỏng, không thay thế hướng dẫn phân loại tại địa phương.')

elif page == 'Phân loại rác thải':
    st.title('Phân loại rác thải thông minh')
    st.write('Nhập bốn đặc trưng của vật phẩm. Hệ thống sử dụng trực tiếp Pipeline đã huấn luyện.')
    with st.form('predict'):
        a,b = st.columns(2)
        material = a.selectbox('Vật liệu chính', sorted(df.Vat_lieu_chinh.dropna().unique()))
        weight = b.number_input('Khối lượng (g)', min_value=0.1, value=25.0, step=1.0)
        condition = a.selectbox('Tình trạng', sorted(df.Tinh_trang.dropna().unique()))
        dirt = b.selectbox('Mức độ bẩn', sorted(df.Muc_do_ban.dropna().unique()))
        submitted = st.form_submit_button('Phân loại rác thải', type='primary', use_container_width=True)
    if submitted:
        row = dict(zip(FEATURES,[material,weight,condition,dirt]))
        sample = pd.DataFrame([row],columns=FEATURES)
        prediction = model.predict(sample)[0]
        record = {'Thoi_gian':datetime.now().strftime('%Y-%m-%d %H:%M:%S'), **row,'Du_doan':prediction}
        st.session_state.history.append(record)
        st.session_state.last_result = record
    if st.session_state.last_result:
        r = st.session_state.last_result
        st.success('Kết quả dự đoán: '+r['Du_doan'])
        st.caption(f"Đầu vào: {r['Vat_lieu_chinh']} · {r['Khoi_luong_g']} g · {r['Tinh_trang']} · {r['Muc_do_ban']}")
        if not df.Khoi_luong_g.min() <= r['Khoi_luong_g'] <= df.Khoi_luong_g.max():
            st.warning('Khối lượng nằm ngoài khoảng dữ liệu nghiên cứu. Kết quả cần được kiểm tra thêm.')
        if r['Du_doan'].startswith('Nhóm 1'):
            st.write('Gợi ý: kiểm tra khả năng tái sử dụng, tái chế và yêu cầu của điểm thu gom trước khi bỏ rác.')
        elif r['Du_doan'].startswith('Nhóm 2'):
            st.write('Gợi ý: thu gom riêng chất thải thực phẩm theo hướng dẫn địa phương.')
        else:
            st.write('Gợi ý: thu gom riêng chất thải sinh hoạt khác; chất thải nguy hại cần xử lý theo hướng dẫn riêng.')
        st.warning('Dự đoán có thể sai, nhất là vật phẩm giấy đã qua sử dụng. Hãy xác nhận nhóm rác trước khi xử lý.')
elif page == "Phân loại bằng hình ảnh":

    import json
    import numpy as np
    from PIL import Image, ImageOps

    st.title("♻️ Nhận diện rác thải bằng hình ảnh")

    st.write(
        "Tải lên hình ảnh vật phẩm để hệ thống "
        "MobileNetV2 hỗ trợ phân loại rác thải."
    )

    IMAGE_OUT = BASE / "ket_qua_hinh_anh"

    @st.cache_resource
    def load_image_model():
        import tensorflow as tf

        return tf.keras.models.load_model(
            IMAGE_OUT / "mobilenet_rac_thai.keras",
            compile=False
        )

    names = {
        "Nhom_1_Tai_che":
            "Nhóm 1 – Chất thải có khả năng tái sử dụng, tái chế",
        "Nhom_2_Thuc_pham":
            "Nhóm 2 – Chất thải thực phẩm",
        "Nhom_3_Rac_khac":
            "Nhóm 3 – Chất thải rắn sinh hoạt khác"
    }

    uploaded = st.file_uploader(
        "Tải hình ảnh rác thải",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        try:
            image = ImageOps.exif_transpose(
                Image.open(uploaded)
            ).convert("RGB")

            st.image(
                image,
                caption="Hình ảnh cần phân loại",
                width=400
            )

            if st.button(
                "Nhận diện rác thải",
                type="primary"
            ):
                import tensorflow as tf

                with st.spinner("Đang phân tích hình ảnh..."):

                    image_model = load_image_model()

                    with open(
                        IMAGE_OUT / "class_names.json",
                        encoding="utf-8"
                    ) as f:
                        class_names = json.load(f)

                    arr = tf.image.resize(
                        np.array(image),
                        (224, 224)
                    )

                    arr = tf.expand_dims(arr, axis=0)

                    probs = image_model.predict(
                        arr,
                        verbose=0
                    )[0]

                    index = int(np.argmax(probs))
                    confidence = float(probs[index])

                st.success(
                    names[class_names[index]]
                )

                st.metric(
                    "Điểm tin cậy dự đoán",
                    f"{confidence:.2%}"
                )

                st.subheader("Xác suất theo từng nhóm")

                for label, prob in zip(class_names, probs):
                    st.write(
                        f"{names[label]}: {prob:.2%}"
                    )
                    st.progress(float(prob))

                if confidence < 0.70:
                    st.warning(
                        "Kết quả chưa đủ tin cậy. "
                        "Vui lòng sử dụng ảnh rõ nét hơn."
                    )

                if index == 0:
                    st.info(
                        "Kiểm tra khả năng tái sử dụng "
                        "hoặc tái chế trước khi thu gom."
                    )

                elif index == 1:
                    st.info(
                        "Thu gom riêng chất thải thực phẩm."
                    )

                else:
                    st.info(
                        "Thu gom theo hướng dẫn xử lý "
                        "chất thải sinh hoạt khác."
                    )

        except Exception as e:
            st.error(f"Không thể nhận diện hình ảnh: {e}")

    st.caption(
        "Mô hình đạt Accuracy 93,55% trên tập Test RealWaste. "
        "Kết quả chỉ có tính chất hỗ trợ phân loại."
    )
elif page == 'Lịch sử và thống kê':
    st.title('Lịch sử và thống kê phân loại')
    if not st.session_state.history:
        st.info('Chưa có lượt dự đoán. Hãy sử dụng trang Phân loại rác thải.')
    else:
        history = pd.DataFrame(st.session_state.history)
        a,b = st.columns(2)
        a.metric('Lượt dự đoán',len(history)); b.metric('Tổng khối lượng nhập (g)',f'{history.Khoi_luong_g.sum():,.1f}')
        st.bar_chart(history.Du_doan.value_counts().reindex(labels,fill_value=0))
        st.dataframe(history,use_container_width=True)
        st.download_button('Tải lịch sử CSV',history.to_csv(index=False).encode('utf-8-sig'),'lich_su_phan_loai.csv','text/csv')
        if st.button('Xóa lịch sử phiên hiện tại'):
            st.session_state.history=[]; st.session_state.last_result=None; st.rerun()
    st.caption('Lịch sử lưu trong phiên web hiện tại; tải CSV để lưu lâu dài. Đây là số liệu dự đoán, không phải số liệu thu gom thực tế.')

elif page == 'Kết quả thực nghiệm':
    st.title('Kết quả thực nghiệm Decision Tree')
    try:
        scores=pd.read_csv(OUT/'chi_so.csv',index_col=0)
        preds=pd.read_csv(OUT/'du_doan_test.csv')
        a,b,c=st.columns(3)
        a.metric('Accuracy Test',f"{scores.loc['accuracy','f1-score']:.2%}")
        b.metric('F1-score Macro',f"{scores.loc['macro avg','f1-score']:.2%}")
        c.metric('Dự đoán đúng',f"{preds['Nhom_chat_thai'].eq(preds['Du_doan']).sum()}/{len(preds)}")
        st.dataframe(scores,use_container_width=True)
        for title,name in [('Cây quyết định','cay_quyet_dinh.png'),('Ma trận nhầm lẫn','ma_tran.png'),('Biểu đồ chỉ số','chi_so.png')]:
            if (OUT/name).is_file():
                st.subheader(title); st.image(str(OUT/name))
        st.subheader('Các mẫu dự đoán sai')
        st.dataframe(preds.loc[preds.Nhom_chat_thai.ne(preds.Du_doan)],use_container_width=True)
    except (OSError,KeyError) as exc:
        st.error(f'Thiếu file kết quả: {exc}. Hãy chạy lại mã huấn luyện mục 2.5.')
    st.caption('Nguồn: các file kết quả thực nghiệm mục 2.5. Kết quả trên dữ liệu mô phỏng.')

else:
    st.title('Bộ dữ liệu nghiên cứu')
    st.write(f'{len(df)} mẫu, {len(df.columns)} thuộc tính, {len(labels)} nhóm chất thải.')
    st.bar_chart(df.Nhom_chat_thai.value_counts())
    st.dataframe(df,use_container_width=True)
    st.download_button('Tải bộ dữ liệu CSV',(BASE/'du_lieu_rac_thai_chung.csv').read_bytes(),'du_lieu_rac_thai_chung.csv','text/csv')
    st.caption('Dữ liệu mô phỏng do nhóm nghiên cứu xây dựng.')
