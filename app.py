import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 設定網頁標題與配置
st.set_page_config(page_title="糖尿病風險預測系統", layout="wide")

# ---------------------------------------------------------
# 1. 載入模型
# ---------------------------------------------------------


@st.cache_resource
def load_model():
    try:
        model = joblib.load('diabetes_risk_model.joblib')
        return model
    except Exception as e:
        st.error(
            f"找不到模型檔案，請確認 'diabetes_risk_model.joblib' 是否在同一目錄下。\n錯誤訊息: {e}")
        return None


model = load_model()

# ---------------------------------------------------------
# 2. 定義範例資料 (來自您提供的 CSV)
# ---------------------------------------------------------
example_patients = {
    "請選擇範例 (自定義輸入)": None,
    "範例 1:  (BMI 40, 60-64歲, 高血壓/膽固醇)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 40.0, 'Smoker': 1, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 0, 'Fruits': 0, 'Veggies': 1, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 0, 'GenHlth': 5, 'MentHlth': 18, 'PhysHlth': 15, 'DiffWalk': 1, 'Sex': 0, 'Age': 9, 'Education': 4, 'Income': 3},
    "範例 2:  (BMI 25, 50-54歲, 無慢性病)": {'HighBP': 0, 'HighChol': 0, 'CholCheck': 0, 'BMI': 25.0, 'Smoker': 1, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 1, 'Fruits': 0, 'Veggies': 0, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 0, 'NoDocbcCost': 1, 'GenHlth': 3, 'MentHlth': 0, 'PhysHlth': 0, 'DiffWalk': 0, 'Sex': 0, 'Age': 7, 'Education': 6, 'Income': 1},
    "範例 3:  (BMI 28, 60-64歲, 心理/身體狀況差)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 28.0, 'Smoker': 0, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 0, 'Fruits': 1, 'Veggies': 0, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 1, 'GenHlth': 5, 'MentHlth': 30, 'PhysHlth': 30, 'DiffWalk': 1, 'Sex': 0, 'Age': 9, 'Education': 4, 'Income': 8},
    "範例 4:  (BMI 30, 60-64歲, 有心臟病史)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 30.0, 'Smoker': 1, 'Stroke': 0, 'HeartDiseaseorAttack': 1, 'PhysActivity': 0, 'Fruits': 1, 'Veggies': 1, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 0, 'GenHlth': 5, 'MentHlth': 30, 'PhysHlth': 30, 'DiffWalk': 1, 'Sex': 0, 'Age': 9, 'Education': 5, 'Income': 1},
    "範例 5:  (BMI 28, 70-74歲, 高血壓/膽固醇)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 28.0, 'Smoker': 0, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 0, 'Fruits': 0, 'Veggies': 1, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 0, 'GenHlth': 4, 'MentHlth': 0, 'PhysHlth': 0, 'DiffWalk': 1, 'Sex': 0, 'Age': 11, 'Education': 4, 'Income': 6},
    "範例 6:  (BMI 26, 55-59歲, 有運動習慣)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 26.0, 'Smoker': 1, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 1, 'Fruits': 1, 'Veggies': 1, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 0, 'GenHlth': 3, 'MentHlth': 10, 'PhysHlth': 0, 'DiffWalk': 0, 'Sex': 1, 'Age': 8, 'Education': 5, 'Income': 8},
    "範例 7:  (BMI 50, 35-39歲)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 50.0, 'Smoker': 0, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 0, 'Fruits': 1, 'Veggies': 1, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 0, 'GenHlth': 5, 'MentHlth': 15, 'PhysHlth': 30, 'DiffWalk': 0, 'Sex': 0, 'Age': 4, 'Education': 3, 'Income': 1},
    "範例 8:  (BMI 20, 75-79歲)": {'HighBP': 1, 'HighChol': 1, 'CholCheck': 1, 'BMI': 20.0, 'Smoker': 0, 'Stroke': 0, 'HeartDiseaseorAttack': 0, 'PhysActivity': 1, 'Fruits': 1, 'Veggies': 1, 'HvyAlcoholConsump': 0, 'AnyHealthcare': 1, 'NoDocbcCost': 0, 'GenHlth': 3, 'MentHlth': 1, 'PhysHlth': 2, 'DiffWalk': 0, 'Sex': 0, 'Age': 12, 'Education': 5, 'Income': 5},
}

# 初始化 Session State (如果還沒設定過)
# 這是為了讓選單可以更新表單，但表單也可以手動修改
default_values = {
    'high_bp': 0, 'high_chol': 0, 'chol_check': 1, 'bmi': 24.0,
    'smoker': 0, 'stroke': 0, 'heart_disease': 0, 'phys_activity': 1,
    'fruits': 1, 'veggies': 1, 'hvy_alcohol': 0, 'any_healthcare': 1,
    'no_doc_cost': 0, 'gen_hlth': 3, 'ment_hlth': 0, 'phys_hlth': 0,
    'diff_walk': 0, 'sex': 0, 'age_input': 5, 'education': 4, 'income': 5
}

for key, val in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ---------------------------------------------------------
# 3. Callback 函數：當選單改變時執行
# ---------------------------------------------------------


def update_form_from_example():
    selected_key = st.session_state.example_selector
    data = example_patients[selected_key]

    if data is not None:
        st.session_state.high_bp = int(data['HighBP'])
        st.session_state.high_chol = int(data['HighChol'])
        st.session_state.chol_check = int(data['CholCheck'])
        st.session_state.bmi = float(data['BMI'])
        st.session_state.smoker = int(data['Smoker'])
        st.session_state.stroke = int(data['Stroke'])
        st.session_state.heart_disease = int(data['HeartDiseaseorAttack'])
        st.session_state.phys_activity = int(data['PhysActivity'])
        st.session_state.fruits = int(data['Fruits'])
        st.session_state.veggies = int(data['Veggies'])
        st.session_state.hvy_alcohol = int(data['HvyAlcoholConsump'])
        st.session_state.any_healthcare = int(data['AnyHealthcare'])
        st.session_state.no_doc_cost = int(data['NoDocbcCost'])
        st.session_state.gen_hlth = int(data['GenHlth'])
        st.session_state.ment_hlth = int(data['MentHlth'])
        st.session_state.phys_hlth = int(data['PhysHlth'])
        st.session_state.diff_walk = int(data['DiffWalk'])
        st.session_state.sex = int(data['Sex'])
        st.session_state.age_input = int(data['Age'])
        st.session_state.education = int(data['Education'])
        st.session_state.income = int(data['Income'])

# ---------------------------------------------------------
# 4. 特徵工程函數 (與訓練一致)
# ---------------------------------------------------------


def feature_engineering(df):
    df = df.copy()

    # --- 1. 先定義 BMI 類別邏輯 ---
    def bmi_category(bmi):
        if bmi < 18.5:
            return 'Underweight'
        elif bmi < 25:
            return 'Normal'
        elif bmi < 30:
            return 'Overweight'
        else:
            return 'Obese'

    # --- 2. 產生基礎特徵 ---
    df['BMI_cat'] = df['BMI'].apply(bmi_category)
    df['BMI_Age_interaction'] = df['BMI'] * df['Age']
    df['HighRisk_Obese_Old'] = (
        (df['BMI_cat'] == 'Obese') & (df['Age'] >= 10)).astype(int)

    # --- 修正重點: BMI_cat_code ---
    bmi_map = {'Underweight': 0, 'Normal': 1, 'Overweight': 2, 'Obese': 3}
    df['BMI_cat_code'] = df['BMI_cat'].map(bmi_map)

    df = df.drop(columns=['BMI_cat'])

    # --- 4. 其他特徵 ---
    df['Age_senior'] = (df['Age'] >= 9).astype(int)
    df["BMI_Physical_interaction"] = df["BMI"] * (1 - df["PhysActivity"])
    df['HighBP_HighChol'] = df['HighBP'] * df['HighChol']

    # --- 5. 強化版 Feature Engineering ---
    df['Metabolic_Risk_Score'] = (df['HighBP'] + df['HighChol'] + (
        df['BMI'] >= 30).astype(int) + (df['Age'] >= 9).astype(int))
    df['Lifestyle_Risk_Score'] = ((df['Fruits'] == 0).astype(
        int) + (df['Veggies'] == 0).astype(int) + df['HvyAlcoholConsump'] + (df['PhysActivity'] == 0).astype(int))
    df['BMI_GenHlth_interaction'] = df['BMI'] * df['GenHlth']
    df['Age_HighBP_interaction'] = df['Age'] * df['HighBP']
    df['Age_HighChol_interaction'] = df['Age'] * df['HighChol']

    chronic_vars = ['HighBP', 'HighChol', 'Stroke',
                    'DiffWalk', 'HeartDiseaseorAttack']
    df['Chronic_Disease_Count'] = df[chronic_vars].sum(axis=1)

    df['Obese_NoHealthcare'] = ((df['BMI'] >= 30) & (
        df['AnyHealthcare'] == 0)).astype(int)
    df['Obese_DiffWalk'] = ((df['BMI'] >= 30) & (
        df['DiffWalk'] == 1)).astype(int)
    df['HighBP_DiffWalk'] = df['HighBP'] * df['DiffWalk']
    df['BMI_Income_interaction'] = df['BMI'] * df['Income']

    return df


# ---------------------------------------------------------
# 5. 網頁介面 (UI)
# ---------------------------------------------------------
st.title("🏥 AI 糖尿病風險評估系統")
st.markdown("請輸入您的健康數值，或從下方選擇範例進行測試。")

# 範例選擇器 (重要：這裡綁定了 callback)
st.selectbox(
    "📋 快速載入範例病患 (選取後可再手動修改)",
    options=list(example_patients.keys()),
    key="example_selector",
    on_change=update_form_from_example
)

st.divider()

with st.form("health_data_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("基本資料")
        age_mapping = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49",
                       7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}

        # 注意：這裡所有的 widget 都加上了 key=... 以便與 session_state 連動
        st.selectbox("年齡區間", options=list(age_mapping.keys()),
                     format_func=lambda x: age_mapping[x], key='age_input')
        st.selectbox("性別", options=[
                     0, 1], format_func=lambda x: "女性" if x == 0 else "男性", key='sex')
        st.number_input("BMI 值", min_value=10.0,
                        max_value=100.0, step=0.1, key='bmi')

        st.slider("教育程度 (1-6)", 1, 6, key='education', help="1:小學, 6:大學以上")
        st.slider("收入等級 (1-8)", 1, 8, key='income', help="1:極低, 8:高收入")

    with col2:
        st.subheader("健康狀況")
        st.selectbox("是否有高血壓?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='high_bp')
        st.selectbox("是否有高膽固醇?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='high_chol')
        st.selectbox("5年內是否檢查過膽固醇?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='chol_check')
        st.selectbox("是否曾中風?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='stroke')
        st.selectbox("是否有冠心病或心肌梗塞?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='heart_disease')
        st.selectbox("走路或爬樓梯是否有嚴重困難?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='diff_walk')

    with col3:
        st.subheader("生活習慣與醫療")
        st.selectbox("是否吸菸? (一生中至少吸過100支菸)", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='smoker')
        st.selectbox("過去30天有運動嗎?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='phys_activity')
        st.selectbox("每天都有吃水果嗎?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='fruits')
        st.selectbox("每天都有吃蔬菜嗎?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='veggies')
        st.selectbox("是否酗酒? (男>14杯/週, 女>7杯/週)", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='hvy_alcohol')
        st.selectbox("是否有任何醫療保險?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='any_healthcare')
        st.selectbox("過去一年是否因費用無法看醫生?", options=[
                     0, 1], format_func=lambda x: "是" if x == 1 else "否", key='no_doc_cost')

    st.subheader("自我評估")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.slider("整體健康狀況 (1:極佳 - 5:極差)", 1, 5, key='gen_hlth')
    with c2:
        st.slider("過去30天心理健康不好的天數", 0, 30, key='ment_hlth')
    with c3:
        st.slider("過去30天身體健康不好的天數", 0, 30, key='phys_hlth')

    submit_btn = st.form_submit_button("開始預測")

# ---------------------------------------------------------
# 6. 處理輸入與預測
# ---------------------------------------------------------
if submit_btn and model is not None:
    # 從 session_state 抓取最新的值 (這些值可能來自選單載入，也可能是手動調整)
    input_data = pd.DataFrame({
        'HighBP': [st.session_state.high_bp],
        'HighChol': [st.session_state.high_chol],
        'CholCheck': [st.session_state.chol_check],
        'BMI': [st.session_state.bmi],
        'Smoker': [st.session_state.smoker],
        'Stroke': [st.session_state.stroke],
        'HeartDiseaseorAttack': [st.session_state.heart_disease],
        'PhysActivity': [st.session_state.phys_activity],
        'Fruits': [st.session_state.fruits],
        'Veggies': [st.session_state.veggies],
        'HvyAlcoholConsump': [st.session_state.hvy_alcohol],
        'AnyHealthcare': [st.session_state.any_healthcare],
        'NoDocbcCost': [st.session_state.no_doc_cost],
        'GenHlth': [st.session_state.gen_hlth],
        'MentHlth': [st.session_state.ment_hlth],
        'PhysHlth': [st.session_state.phys_hlth],
        'DiffWalk': [st.session_state.diff_walk],
        'Sex': [st.session_state.sex],
        'Age': [st.session_state.age_input],
        'Education': [st.session_state.education],
        'Income': [st.session_state.income]
    })

    # 執行 Feature Engineering
    processed_data = feature_engineering(input_data)

    try:
        # predict_proba 會回傳 [不患病機率, 患病機率]
        prediction_proba = model.predict_proba(processed_data)[0]
        diabetes_risk = prediction_proba[1]

        st.divider()
        st.subheader("📊 預測結果")

        col_res1, col_res2 = st.columns([1, 2])

        with col_res1:
            risk_percent = diabetes_risk * 100
            st.metric(label="糖尿病風險風險值", value=f"{risk_percent:.2f}%")

        with col_res2:
            if risk_percent < 30:
                st.success(f"風險較低 ({risk_percent:.1f}%) - 繼續保持良好的生活習慣！")
            elif risk_percent < 60:
                st.warning(f"風險中等 ({risk_percent:.1f}%) - 建議注意飲食與運動，並定期檢查。")
            else:
                st.error(f"風險較高 ({risk_percent:.1f}%) - 強烈建議諮詢醫師進行專業檢查。")

            st.progress(float(diabetes_risk))

    except Exception as e:
        st.error(f"預測時發生錯誤: {e}")
