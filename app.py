import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import joblib

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn import tree

from imblearn.over_sampling import SMOTE

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Food Security AI Dashboard",
    page_icon="",
    layout="wide"
)

pio.templates.default = "plotly_dark"

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

.stMetric {
    background: #1E293B;
    padding: 15px;
    border-radius: 15px;
    border: 1px solid #334155;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# TITLE
# =====================================================

st.title("Food Security Intelligence Dashboard")

st.markdown("""
Dashboard interaktif untuk analisis ketahanan pangan menggunakan Machine Learning.

- Exploratory Data Analysis
- SMOTE Balancing
- Feature Selection
- Decision Tree
- Naive Bayes
- Interactive Visualization
- Model Comparison
- Prediction System
""")

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("FAOSTAT_data_en_4-4-2026.csv")

raw_df = load_data()

# =====================================================
# LOAD SAVED MODEL
# =====================================================

model = joblib.load('decision_tree_model.pkl')

scaler = joblib.load('scaler.pkl')

le_area = joblib.load('le_area.pkl')
le_item = joblib.load('le_item.pkl')
le_target = joblib.load('le_target.pkl')

# =====================================================
# PREPROCESSING
# =====================================================

def preprocess_data(df):

    drop_cols = [
        'Domain Code',
        'Element Code',
        'Item Code',
        'Year Code',
        'Flag',
        'Flag Description',
        'Note'
    ]

    existing_cols = [col for col in drop_cols if col in df.columns]

    df = df.drop(columns=existing_cols)

    df['Value'] = pd.to_numeric(
        df['Value'],
        errors='coerce'
    )

    df['Year'] = pd.to_numeric(
        df['Year'],
        errors='coerce'
    )

    df = df.dropna(subset=['Value', 'Year'])

    df = df.reset_index(drop=True)

    def categorize(value):

        if value <= 10:
            return 'Low'

        elif value <= 20:
            return 'Medium'

        else:
            return 'High'

    df['Category'] = df['Value'].apply(categorize)

    df['Area'] = le_area.transform(
        df['Area'].astype(str)
    )

    df['Item'] = le_item.transform(
        df['Item'].astype(str)
    )

    df['Category'] = le_target.transform(
        df['Category']
    )

    return df

clean_df = preprocess_data(raw_df.copy())

# =====================================================
# VALIDATION
# =====================================================

if len(clean_df) == 0:

    st.error("Dataset kosong setelah preprocessing.")
    st.stop()

# =====================================================
# SIDEBAR
# =====================================================

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dataset",
        "EDA",
        "Balancing",
        "Feature Selection",
        "Modeling",
        "Decision Tree Visualization",
        "Model Comparison",
        "Prediction"
    ]
)

# =====================================================
# KPI
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Data",
        f"{len(clean_df):,}"
    )

with col2:
    st.metric(
        "Total Features",
        clean_df.shape[1]
    )

with col3:
    st.metric(
        "Total Classes",
        clean_df['Category'].nunique()
    )

with col4:
    st.metric(
        "Total Years",
        clean_df['Year'].nunique()
    )

st.markdown("---")

# =====================================================
# DATASET
# =====================================================

if menu == "Dataset":

    st.header("Dataset")

    st.subheader("Raw Dataset")
    st.dataframe(raw_df.head(20), use_container_width=True)

    st.subheader("Clean Dataset")
    st.dataframe(clean_df.head(20), use_container_width=True)

# =====================================================
# EDA
# =====================================================

elif menu == "EDA":

    st.header("Exploratory Data Analysis")

    selected_year = st.slider(
        "Filter Tahun",
        int(clean_df['Year'].min()),
        int(clean_df['Year'].max()),
        (
            int(clean_df['Year'].min()),
            int(clean_df['Year'].max())
        )
    )

    filtered_df = clean_df[
        (clean_df['Year'] >= selected_year[0]) &
        (clean_df['Year'] <= selected_year[1])
    ]

    col1, col2 = st.columns(2)

    with col1:

        category_counts = (
            filtered_df['Category']
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            'Category',
            'Count'
        ]

        fig1 = px.pie(
            category_counts,
            names='Category',
            values='Count',
            hole=0.5,
            title='Distribusi Category'
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        year_counts = (
            filtered_df['Year']
            .value_counts()
            .sort_index()
            .reset_index()
        )

        year_counts.columns = [
            'Year',
            'Count'
        ]

        fig2 = px.line(
            year_counts,
            x='Year',
            y='Count',
            markers=True,
            title='Distribusi Data per Tahun'
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.subheader("Correlation Heatmap")

    corr = filtered_df[
        ['Area', 'Item', 'Year', 'Value']
    ].corr()

    fig3 = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale='RdBu_r'
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

# =====================================================
# BALANCING
# =====================================================

elif menu == "Balancing":

    st.header("SMOTE Balancing")

    X = clean_df[['Area', 'Item', 'Year', 'Value']]
    y = clean_df['Category']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    before_balance = pd.Series(y_train).value_counts()

    smote = SMOTE(random_state=42)

    X_smote, y_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    after_balance = pd.Series(y_smote).value_counts()

    col1, col2 = st.columns(2)

    with col1:

        before_df = before_balance.reset_index()
        before_df.columns = ['Category', 'Count']

        fig4 = px.bar(
            before_df,
            x='Category',
            y='Count',
            color='Category',
            title='Sebelum SMOTE'
        )

        st.plotly_chart(
            fig4,
            use_container_width=True
        )

    with col2:

        after_df = after_balance.reset_index()
        after_df.columns = ['Category', 'Count']

        fig5 = px.bar(
            after_df,
            x='Category',
            y='Count',
            color='Category',
            title='Sesudah SMOTE'
        )

        st.plotly_chart(
            fig5,
            use_container_width=True
        )

# =====================================================
# FEATURE SELECTION
# =====================================================

elif menu == "Feature Selection":

    st.header("Feature Selection")

    X_fs = clean_df[['Area', 'Item', 'Year', 'Value']]
    y_fs = clean_df['Category']

    scaler_fs = MinMaxScaler()

    X_fs_scaled = scaler_fs.fit_transform(X_fs)

    selector = SelectKBest(
        score_func=chi2,
        k='all'
    )

    selector.fit(X_fs_scaled, y_fs)

    scores = pd.DataFrame({
        'Feature': X_fs.columns,
        'Score': selector.scores_
    })

    scores = scores.sort_values(
        by='Score',
        ascending=False
    )

    st.dataframe(scores)

    fig6 = px.bar(
        scores,
        x='Feature',
        y='Score',
        color='Feature',
        title='Feature Importance'
    )

    st.plotly_chart(
        fig6,
        use_container_width=True
    )

# =====================================================
# MODELING
# =====================================================

elif menu == "Modeling":

    st.header("Machine Learning")

    colA, colB = st.columns([2, 1])

    with colA:

        algorithm = st.selectbox(
            "Pilih Algoritma",
            [
                "Decision Tree",
                "Gaussian Naive Bayes"
            ]
        )

    with colB:

        depth = st.slider(
            "Max Depth",
            1,
            15,
            4
        )

    X = clean_df[['Area', 'Item', 'Year', 'Value']]
    y = clean_df['Category']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    if algorithm == "Decision Tree":

        model = DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )

    else:

        model = GaussianNB()

    model.fit(
        X_train_smote,
        y_train_smote
    )

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "Accuracy",
            f"{accuracy:.4f}"
        )

    with m2:
        st.metric(
            "Train Data",
            len(X_train_smote)
        )

    with m3:
        st.metric(
            "Test Data",
            len(X_test_scaled)
        )

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=accuracy * 100,
        title={'text': "Accuracy"},
        gauge={
            'axis': {'range': [0, 100]}
        }
    ))

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.subheader("Classification Report")

    st.dataframe(
        report_df,
        use_container_width=True
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig7 = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale='Blues',
        title='Confusion Matrix'
    )

    st.plotly_chart(
        fig7,
        use_container_width=True
    )

# =====================================================
# TREE VISUALIZATION
# =====================================================

elif menu == "Decision Tree Visualization":

    st.header("Decision Tree Visualization")

    tree_depth = st.slider(
        "Atur Kedalaman Tree",
        1,
        15,
        4
    )

    X = clean_df[['Area', 'Item', 'Year', 'Value']]
    y = clean_df['Category']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    dt_model = DecisionTreeClassifier(
        max_depth=tree_depth,
        random_state=42
    )

    dt_model.fit(
        X_train_smote,
        y_train_smote
    )

    fig8, ax8 = plt.subplots(
        figsize=(30, 15)
    )

    tree.plot_tree(
        dt_model,
        feature_names=['Area', 'Item', 'Year', 'Value'],
        class_names=le_target.classes_,
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax8
    )

    st.pyplot(fig8)

# =====================================================
# MODEL COMPARISON
# =====================================================

elif menu == "Model Comparison":

    st.header("Model Comparison")

    X = clean_df[['Area', 'Item', 'Year', 'Value']]
    y = clean_df['Category']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    dt_model = DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    )

    dt_model.fit(
        X_train_smote,
        y_train_smote
    )

    y_pred_dt = dt_model.predict(X_test_scaled)

    acc_dt = accuracy_score(
        y_test,
        y_pred_dt
    )

    nb_model = GaussianNB()

    nb_model.fit(
        X_train_smote,
        y_train_smote
    )

    y_pred_nb = nb_model.predict(X_test_scaled)

    acc_nb = accuracy_score(
        y_test,
        y_pred_nb
    )

    comparison = pd.DataFrame({
        'Model': [
            'Decision Tree',
            'Naive Bayes'
        ],
        'Accuracy': [
            acc_dt,
            acc_nb
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True
    )

    fig9 = px.bar(
        comparison,
        x='Model',
        y='Accuracy',
        color='Model',
        text='Accuracy',
        title='Perbandingan Accuracy'
    )

    st.plotly_chart(
        fig9,
        use_container_width=True
    )

    radar = px.line_polar(
        comparison,
        r='Accuracy',
        theta='Model',
        line_close=True
    )

    radar.update_traces(fill='toself')

    st.plotly_chart(
        radar,
        use_container_width=True
    )

    best_model = comparison.loc[
        comparison['Accuracy'].idxmax(),
        'Model'
    ]

    st.success(
        f"Model terbaik: {best_model}"
    )

# =====================================================
# PREDICTION
# =====================================================

elif menu == "Prediction":

    st.header("Food Security Prediction")

    # =================================================
    # SINGLE TEST
    # =================================================

    st.subheader("Single Test")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        area_input = st.selectbox(
            "Pilih Area",
            le_area.classes_
        )

    with col2:
        item_input = st.selectbox(
            "Pilih Item",
            le_item.classes_
        )

    with col3:
        year_input = st.number_input(
            "Year",
            min_value=2000,
            max_value=2100,
            value=2020
        )

    with col4:
        value_input = st.number_input(
            "Value",
            min_value=0.0,
            value=15.0
        )

    if st.button("Predict Single Data"):

        area_encoded = le_area.transform(
            [area_input]
        )[0]

        item_encoded = le_item.transform(
            [item_input]
        )[0]

        input_df = pd.DataFrame({
            'Area': [area_encoded],
            'Item': [item_encoded],
            'Year': [year_input],
            'Value': [value_input]
        })

        input_scaled = scaler.transform(
            input_df
        )

        prediction = model.predict(
            input_scaled
        )

        result = le_target.inverse_transform(
            prediction
        )[0]

        st.success(
            f"Prediction Result: {result}"
        )

        result_single = pd.DataFrame({
            "Area": [area_input],
            "Item": [item_input],
            "Year": [year_input],
            "Value": [value_input],
            "Prediction": [result]
        })

        st.dataframe(
            result_single,
            use_container_width=True
        )

        fig_pred = px.bar(
            result_single,
            x='Item',
            y='Value',
            color='Prediction',
            title='Prediction Visualization'
        )

        st.plotly_chart(
            fig_pred,
            use_container_width=True
        )

    st.markdown("---")

    # =================================================
    # BATCH TEST
    # =================================================

    st.subheader("Batch Test")

    st.info("""
    Upload file CSV dengan format kolom:

    - Area
    - Item
    - Year
    - Value
    - Category
    """)

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        batch_df = pd.read_csv(
            uploaded_file
        )

        st.subheader("Uploaded Dataset")

        st.dataframe(
            batch_df.head(),
            use_container_width=True
        )

        try:

            original_df = batch_df.copy()

            batch_df['Area'] = le_area.transform(
                batch_df['Area'].astype(str)
            )

            batch_df['Item'] = le_item.transform(
                batch_df['Item'].astype(str)
            )

            X_batch = batch_df[
                ['Area', 'Item', 'Year', 'Value']
            ]

            X_scaled = scaler.transform(
                X_batch
            )

            predictions = model.predict(
                X_scaled
            )

            decoded_predictions = (
                le_target.inverse_transform(
                    predictions
                )
            )

            original_df['Prediction'] = (
                decoded_predictions
            )

            st.subheader("Prediction Results")

            st.dataframe(
                original_df,
                use_container_width=True
            )

            # =================================================
            # EVALUATION
            # =================================================

            true_labels = original_df['Category']

            batch_accuracy = accuracy_score(
                true_labels,
                decoded_predictions
            )

            st.metric(
                "Batch Accuracy",
                f"{batch_accuracy:.4f}"
            )

            cm_batch = confusion_matrix(
                true_labels,
                decoded_predictions,
                labels=le_target.classes_
            )

            fig_batch_cm = px.imshow(
                cm_batch,
                text_auto=True,
                x=le_target.classes_,
                y=le_target.classes_,
                color_continuous_scale='Blues',
                title='Batch Confusion Matrix'
            )

            st.plotly_chart(
                fig_batch_cm,
                use_container_width=True
            )

            report_batch = classification_report(
                true_labels,
                decoded_predictions,
                output_dict=True,
                zero_division=0
            )

            report_batch_df = pd.DataFrame(
                report_batch
            ).transpose()

            st.subheader("Batch Classification Report")

            st.dataframe(
                report_batch_df,
                use_container_width=True
            )

            pred_dist = (
                original_df['Prediction']
                .value_counts()
                .reset_index()
            )

            pred_dist.columns = [
                'Prediction',
                'Count'
            ]

            fig_pred_dist = px.pie(
                pred_dist,
                names='Prediction',
                values='Count',
                title='Prediction Distribution'
            )

            st.plotly_chart(
                fig_pred_dist,
                use_container_width=True
            )

            csv = original_df.to_csv(
                index=False
            ).encode('utf-8')

            st.download_button(
                label="Download Prediction Results",
                data=csv,
                file_name='prediction_results.csv',
                mime='text/csv'
            )

        except Exception as e:

            st.error(f"""
            Terjadi error saat batch prediction.

            Pastikan:
            - Kolom bernama Area, Item, Year, Value, Category
            - Semua value pernah muncul saat training
            - Format CSV benar

            Error:
            {e}
            """)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Mini Project Penggalian Data | Food Security Dashboard"
)