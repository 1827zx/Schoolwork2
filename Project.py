import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

st.title("Histogram Creator")
st.write("Select a tab to either manually input data or upload a CSV file.")
tab1, tab2 = st.tabs(["Input Data", "Upload CSV File"])

continuous_distributions = {
    "Normal": stats.norm,
    "Exponential": stats.expon,
    "Gamma": stats.gamma,
    "Beta": stats.beta,
    "Lognormal": stats.lognorm,
    "Uniform": stats.uniform,
    "Chi-squared": stats.chi2,
    "Student T": stats.t,
    "Weibull": stats.weibull_min,
    "Pareto": stats.pareto
}
values = np.random.normal(loc=25, scale=10, size=100)



st.markdown("""
<style>

    /* ------------------------------------------------ */
    /* 1. OVERALL APP BACKGROUND + TEXT                 */
    /* ------------------------------------------------ */
    .stApp {
        background-color: #A2BEEF !important;
        color: #333333 !important;
        font-family: 'Arial', sans-serif !important;
    }

    h1, h2, h3, h4, h5, p, span, div {
        font-family: 'Arial', sans-serif !important;
        color: #333333 !important;
    }

    /* ------------------------------------------------ */
    /* 2. TABS                                          */
    /*  Uses role-based selectors (stable across versions)
    /* ------------------------------------------------ */
    .stTabs > div[role="tablist"] > div[role="tab"] {
        backgroundColor: #54627B !important;
        color: white !important;
        font-size: 90px !important;
        padding: 20px !important;
        height: 120px !important;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    /* Selected tab */
    .stTabs > div[role="tablist"] > div[role="tab"][aria-selected="true"] {
        background-color: #54627B !important;  /* same color so smooth */
        color: white !important;
        border-bottom: 6px solid white !important; /* optional highlight */
    }

    /* ------------------------------------------------ */
    /* 3. SLIDERS — CROSS-BROWSER                       */
    /* ------------------------------------------------ */

    /* Thumb */
    input[type="range"]::-webkit-slider-thumb {
        background-color: #8EB7CE !important;
    }
    input[type="range"]::-moz-range-thumb {
        background-color: #8EB7CE !important;
    }
    input[type="range"]::-ms-thumb {
        background-color: #8EB7CE !important;
    }

    /* Track */
    input[type="range"]::-webkit-slider-runnable-track {
        background-color: #DDDDDD !important;
    }
    input[type="range"]::-moz-range-track {
        background-color: #DDDDDD !important;
    }
    input[type="range"]::-ms-track {
        background-color: #DDDDDD !important;
    }

    /* ------------------------------------------------ */
    /* 4. BUTTONS                                       */
    /* ------------------------------------------------ */
    .stButton > button {
        background-color: #FBB2A3 !important;
        color: black !important;
        border: 2px solid black !important;
        padding: 0.5rem 1.25rem !important;
        font-size: 18px !important;
        border-radius: 6px !important;
        font-family: 'Arial', sans-serif !important;
    }

    .stButton > button:hover {
        background-color: #f99888 !important;
    }

    /* ------------------------------------------------ */
    /* 5. REMOVE TOP BAR / MENU BAR                     */
    /*  Works across Streamlit 1.20–1.35+               */
    /* ------------------------------------------------ */

    /* Main header removal */
    header[data-testid="stHeader"] {
        display: none !important;
        height: 0 !important;
        min-height: 0 !important;
        max-height: 0 !important;
        visibility: hidden !important;
    }

    /* Some versions wrap header in this */
    div[data-testid="stToolbar"] {
        display: none !important;
    }

    /* Fallback */
    header {
        display: none !important;
    }

    /* Remove remaining padding at top */
    section.main > div {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

</style>
""", unsafe_allow_html=True)

if "generated" not in st.session_state:
    st.session_state.generated = False
if "csv_generated" not in st.session_state:
    st.session_state.csv_generated = False
if "values_manual" not in st.session_state:
    st.session_state.values_manual = None
if "values_csv" not in st.session_state:
    st.session_state.values_csv = None


with tab1:
    st.header("Enter Data Manually")
    
    title1 = st.text_area("Title of the graph:", height=68)
    user_input = st.text_area("Enter numbers separated by commas or spaces:", height=150)
    bins = st.slider("Choose number of bars/groups (bins) in the graph:", 5, 100, 20, key="manual_bins")
    xax = st.text_area("x-axis title:", height=68)
    yax = st.text_area("y-axis title:", height=68)
    
    # Reset values if new input
    if user_input:
        try:
            raw_values = user_input.replace(",", " ").split()
            st.session_state.values_manual = np.array([float(x) for x in raw_values])
        except ValueError:
            st.error("Please enter only numeric values.")
            st.session_state.values_manual = None
    
    selected_dist_name = st.selectbox("Select a distribution to fit:", list(continuous_distributions.keys()), key="manual_dist")
    selected_dist = continuous_distributions[selected_dist_name]

    if st.button("Generate Histogram & Fit (Manual)", key="manual_button"):
        values = st.session_state.values_manual
        if values is None:
            st.warning("Please enter numbers before generating the graph.")
            st.stop()
        st.session_state.generated = True
        
        # Statistics
        st.header("Data Summary")
        st.write(f"Count: {len(values)}")
        st.write(f"Mean: {np.mean(values):.2f}")
        st.write(f"Standard Deviation: {np.std(values):.2f}")
        
        # Fit distribution
        params = selected_dist.fit(values)
        params = tuple(float(p) for p in params)
        
        # Plot histogram + fitted PDF
        fig, ax = plt.subplots()
        ax.hist(values, bins=bins, density=True, alpha=0.6, color="#8EB7CE", edgecolor="black")
        x = np.linspace(min(values), max(values), 1000)
        pdf_fitted = selected_dist.pdf(x, *params)
        ax.plot(x, pdf_fitted, 'r-', lw=2, label=f'{selected_dist_name} fit')
        ax.set_xlabel(xax if xax else "X-axis")
        ax.set_ylabel(yax if yax else "Density")
        ax.set_title(title1 if title1 else f"Histogram with Fitted {selected_dist_name} Distribution")
        ax.legend()
        st.pyplot(fig)
    
    # Manual fit sliders (show only if auto fit done)
    if st.session_state.generated and st.session_state.values_manual is not None:
        st.header("Manually Fitting Line")
        values = st.session_state.values_manual
        mean = st.slider("Mean", 0.0, 50.0, float(np.mean(values)), key="manual_mean")
        std = st.slider("Standard deviation", 0.1, 20.0, float(np.std(values)), key="manual_std")
        
        fig, ax = plt.subplots()
        ax.hist(values, bins=bins, density=True, alpha=0.6, color="#8EB7CE", edgecolor="black")
        x = np.linspace(min(values), max(values), 1000)
        pdf_manual = stats.norm.pdf(x, loc=mean, scale=std)
        ax.plot(x, pdf_manual, 'r-', lw=2, label="Manual fit")
        ax.set_xlabel(xax if xax else "X-axis")
        ax.set_ylabel(yax if yax else "Density")
        ax.set_title(title1 if title1 else "Histogram with Manual Fit")
        ax.legend()
        st.pyplot(fig)

# ----------------------
# TAB 2: CSV Upload
# ----------------------
with tab2:
    st.header("Upload CSV File")
    
    # Upload CSV
    uploaded_file = st.file_uploader("Upload a CSV file:", type=["csv"], key="csv_upload")
    
    # Graph customization
    title2 = st.text_area("Title of the graph:", height=68, key="csv_title")
    bins_csv = st.slider("Choose number of bars/groups (bins) in the graph:", 5, 100, 20, key="csv_bins")
    xax2 = st.text_area("x-axis title:", height=68, key="csv_xax")
    yax2 = st.text_area("y-axis title:", height=68, key="csv_yax")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("CSV loaded successfully!")
            st.write("### Preview of your data:")
            st.dataframe(df.head())
            
            # Find numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                st.error("No numeric columns found in this CSV.")
            else:
                # Select column and distribution
                selected_column = st.selectbox("Select a numeric column:", numeric_cols, key="csv_column")
                selected_dist_name = st.selectbox("Select a distribution to fit:", list(continuous_distributions.keys()), key="csv_dist")
                selected_dist = continuous_distributions[selected_dist_name]
                
                # Button to generate histogram + automatic fit
                if st.button("Generate Histogram & Fit CSV", key="csv_button"):
                    # Store values in session state
                    st.session_state.values_csv = df[selected_column].dropna()
                    st.session_state.csv_generated = True
                    
                    values = st.session_state.values_csv
                    
                    # Show statistics
                    st.write("### Statistics")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Mean", f"{values.mean():.2f}")
                    c2.metric("Standard Deviation", f"{values.std():.2f}")
                    c3.metric("Count", f"{len(values)}")
                    
                    # Fit distribution
                    params = selected_dist.fit(values)
                    
                    # Plot histogram + fitted PDF
                    fig, ax = plt.subplots()
                    ax.hist(values, bins=bins_csv, density=True, alpha=0.6, color="#8EB7CE", edgecolor="black")
                    x = np.linspace(min(values), max(values), 1000)
                    pdf_fitted = selected_dist.pdf(x, *params)
                    ax.plot(x, pdf_fitted, 'r-', lw=2, label=f'{selected_dist_name} fit')
                    ax.set_xlabel(xax2 if xax2 else selected_column)
                    ax.set_ylabel(yax2 if yax2 else "Density")
                    ax.set_title(title2 if title2 else f"Histogram with Fitted {selected_dist_name} Distribution")
                    ax.legend()
                    st.pyplot(fig)
        
        except Exception as e:
            st.error(f"Error loading CSV: {e}")
    
    # Manual fit sliders (only after auto fit)
    if st.session_state.get("csv_generated", False):
        values = st.session_state.values_csv
        st.header("Manually Fitting Line")
        
        mean = st.slider("Mean", 0.0, 50.0, float(np.mean(values)), key="csv_manual_mean")
        std = st.slider("Standard deviation", 0.1, 20.0, float(np.std(values)), key="csv_manual_std")
        
        fig, ax = plt.subplots()
        ax.hist(values, bins=bins_csv, density=True, alpha=0.6, color="#8EB7CE", edgecolor="black")
        x = np.linspace(min(values), max(values), 1000)
        pdf_manual = stats.norm.pdf(x, loc=mean, scale=std)
        ax.plot(x, pdf_manual, 'r-', lw=2, label="Manual fit")
        ax.set_xlabel(xax2 if xax2 else selected_column)
        ax.set_ylabel(yax2 if yax2 else "Density")
        ax.set_title(title2 if title2 else "Histogram with Manual Fit")
        ax.legend()
        st.pyplot(fig)
