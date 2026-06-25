# -*- coding: utf-8 -*-
"""
摩擦磨损双指标预测平台
功能：输入温度、磨损载荷、镀层实际厚度、粗糙度Rz，预测平均摩擦系数和磨损质量。
运行：streamlit run app.py
"""

from pathlib import Path
import io

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


st.set_page_config(
    page_title="摩擦磨损双指标预测平台",
    page_icon="📈",
    layout="wide",
)

FEATURE_COLS = [
    "温度 ℃",
    "磨损载荷 N",
    "镀层实际厚度 μm",
    "粗糙度Rz μm",
]

TARGET_FRICTION = "平均摩擦系数"
TARGET_WEAR = "磨损质量 mg"
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "论文实验数据.xlsx"


@st.cache_data(show_spinner=False)
def read_training_data(path_or_bytes):
    """读取训练数据。支持路径或上传文件。"""
    if isinstance(path_or_bytes, (str, Path)):
        df = pd.read_excel(path_or_bytes)
    else:
        df = pd.read_excel(path_or_bytes)

    # 去除可能存在的空列/空行
    df = df.dropna(how="all")
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in FEATURE_COLS + [TARGET_FRICTION, TARGET_WEAR] if c not in df.columns]
    if missing:
        raise ValueError("数据缺少必要列：" + "、".join(missing))

    return df


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame):
    """训练两个小样本预测模型。"""
    X = df[FEATURE_COLS]
    y_friction = df[TARGET_FRICTION]
    y_wear = df[TARGET_WEAR]

    # 平均摩擦系数：SVR，对小样本非线性关系较友好
    friction_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=10, epsilon=0.1, gamma="scale")),
    ])

    # 磨损质量：PLS，适合小样本、多变量实验数据
    wear_model = PLSRegression(n_components=2, scale=True)

    friction_model.fit(X, y_friction)
    wear_model.fit(X, y_wear)

    return friction_model, wear_model


@st.cache_data(show_spinner=False)
def evaluate_models(df: pd.DataFrame):
    """留一法交叉验证，给出平台内置模型的参考评价。"""
    X = df[FEATURE_COLS]
    y_friction = df[TARGET_FRICTION]
    y_wear = df[TARGET_WEAR]

    loo = LeaveOneOut()

    friction_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=10, epsilon=0.1, gamma="scale")),
    ])
    wear_model = PLSRegression(n_components=2, scale=True)

    pred_friction = np.ravel(cross_val_predict(friction_model, X, y_friction, cv=loo))
    pred_wear = np.ravel(cross_val_predict(wear_model, X, y_wear, cv=loo))

    def metric_row(name, y_true, y_pred):
        return {
            "预测目标": name,
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R²": r2_score(y_true, y_pred),
        }

    return pd.DataFrame([
        metric_row(TARGET_FRICTION, y_friction, pred_friction),
        metric_row(TARGET_WEAR, y_wear, pred_wear),
    ])


def predict_once(friction_model, wear_model, input_df: pd.DataFrame):
    """单次或批量预测。"""
    pred_friction = np.ravel(friction_model.predict(input_df[FEATURE_COLS]))
    pred_wear = np.ravel(wear_model.predict(input_df[FEATURE_COLS]))
    result = input_df.copy()
    result["预测平均摩擦系数"] = pred_friction
    result["预测磨损质量 mg"] = pred_wear
    return result


def make_download_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


st.title("摩擦磨损双指标预测平台")
st.caption("输入温度、磨损载荷、镀层实际厚度、粗糙度 Rz，预测平均摩擦系数和磨损质量。")

with st.sidebar:
    st.header("数据与模型")
    uploaded = st.file_uploader(
        "可选：上传新的训练数据 Excel",
        type=["xlsx", "xls"],
        help="需要包含：温度 ℃、磨损载荷 N、镀层实际厚度 μm、粗糙度Rz μm、平均摩擦系数、磨损质量 mg。",
    )
    st.info("默认使用平台文件夹 data/论文实验数据.xlsx 训练模型。")

try:
    if uploaded is not None:
        df_train = read_training_data(uploaded)
    else:
        df_train = read_training_data(DEFAULT_DATA_PATH)

    friction_model, wear_model = train_models(df_train)
    X_train = df_train[FEATURE_COLS]
    ranges = pd.DataFrame({
        "最小值": X_train.min(),
        "最大值": X_train.max(),
        "均值": X_train.mean(),
    })

except Exception as exc:
    st.error(f"数据读取或模型训练失败：{exc}")
    st.stop()

with st.sidebar:
    st.success(f"模型已训练：{len(df_train)} 组样本")
    st.subheader("原始输入范围")
    st.dataframe(ranges, use_container_width=True)

# 主页面布局
left, right = st.columns([1, 1])

with left:
    st.subheader("输入工艺参数")

    # 默认值取训练数据均值，输入范围适当放宽，但会提醒是否超出原始范围
    inputs = {}
    for col in FEATURE_COLS:
        min_v = float(ranges.loc[col, "最小值"])
        max_v = float(ranges.loc[col, "最大值"])
        mean_v = float(ranges.loc[col, "均值"])
        step = 1.0
        if "粗糙度" in col:
            step = 0.1
        elif "厚度" in col:
            step = 1.0
        elif "载荷" in col:
            step = 1.0
        elif "温度" in col:
            step = 10.0

        inputs[col] = st.number_input(
            col,
            value=round(mean_v, 3),
            step=step,
            format="%.3f",
            help=f"建议输入范围：{min_v:.3f} ～ {max_v:.3f}",
        )

    input_df = pd.DataFrame([inputs])
    outside_cols = []
    for col in FEATURE_COLS:
        v = float(input_df.loc[0, col])
        if v < ranges.loc[col, "最小值"] or v > ranges.loc[col, "最大值"]:
            outside_cols.append(col)

    if outside_cols:
        st.warning("以下输入超出了原始实验数据范围，预测属于外推，可靠性会降低：" + "、".join(outside_cols))

    run_predict = st.button("开始预测", type="primary", use_container_width=True)

with right:
    st.subheader("预测结果")

    if run_predict:
        pred_df = predict_once(friction_model, wear_model, input_df)
        friction_value = float(pred_df.loc[0, "预测平均摩擦系数"])
        wear_value = float(pred_df.loc[0, "预测磨损质量 mg"])

        c1, c2 = st.columns(2)
        c1.metric("预测平均摩擦系数", f"{friction_value:.4f}")
        c2.metric("预测磨损质量", f"{wear_value:.4f} mg")

        st.write("输入与预测明细：")
        st.dataframe(pred_df, use_container_width=True)

        st.download_button(
            "下载本次预测结果 CSV",
            data=make_download_csv(pred_df),
            file_name="单次预测结果.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.write("填写左侧参数后，点击 **开始预测**。")

st.divider()

# 批量预测
st.subheader("批量预测，可选")
st.write("上传包含四个输入列的 Excel 或 CSV，即可批量输出预测结果。")

batch_file = st.file_uploader(
    "上传待预测数据",
    type=["xlsx", "xls", "csv"],
    key="batch_predict_file",
)

if batch_file is not None:
    try:
        if batch_file.name.lower().endswith(".csv"):
            batch_df = pd.read_csv(batch_file)
        else:
            batch_df = pd.read_excel(batch_file)
        batch_df.columns = [str(c).strip() for c in batch_df.columns]
        missing_batch = [c for c in FEATURE_COLS if c not in batch_df.columns]
        if missing_batch:
            st.error("待预测文件缺少列：" + "、".join(missing_batch))
        else:
            batch_result = predict_once(friction_model, wear_model, batch_df[FEATURE_COLS].copy())
            st.dataframe(batch_result, use_container_width=True)
            st.download_button(
                "下载批量预测结果 CSV",
                data=make_download_csv(batch_result),
                file_name="批量预测结果.csv",
                mime="text/csv",
                use_container_width=True,
            )
    except Exception as exc:
        st.error(f"批量预测失败：{exc}")

st.divider()

# 模型说明与评价
with st.expander("模型说明与参考评价"):
    st.markdown(
        """
        - 输入变量：温度 ℃、磨损载荷 N、镀层实际厚度 μm、粗糙度Rz μm。  
        - 输出变量：平均摩擦系数、磨损质量 mg。  
        - 平均摩擦系数预测模型：StandardScaler + RBF-SVR。  
        - 磨损质量预测模型：PLSRegression。  
        - 由于原始实验样本量较小，平台预测结果适合作为工艺筛选和趋势分析参考；最终最优工艺仍建议通过真实实验验证。  
        """
    )
    try:
        metrics_df = evaluate_models(df_train)
        st.dataframe(metrics_df, use_container_width=True)
    except Exception as exc:
        st.warning(f"模型评价计算失败：{exc}")

with st.expander("查看训练数据"):
    st.dataframe(df_train, use_container_width=True)
