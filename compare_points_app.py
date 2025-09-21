# compare_points_app.py
import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import zipfile
import re
import os

# -------------------------
# Session state init
# -------------------------
if 'datasets' not in st.session_state:
    st.session_state.datasets = []
if 'labels' not in st.session_state:
    st.session_state.labels = []
if 'file_uploader_key' not in st.session_state:
    st.session_state.file_uploader_key = 0
if 'paste_form_key' not in st.session_state:
    st.session_state.paste_form_key = 0
if 'last_results' not in st.session_state:
    st.session_state.last_results = {}
if 'pasted_text_input' not in st.session_state:
    st.session_state.pasted_text_input = ""

# -------------------------
# Helper utilities
# -------------------------
def sanitize_label(label: str) -> str:
    return re.sub(r'\W+', '_', label)

def default_label_from_file(file) -> str:
    return os.path.splitext(file.name)[0]

def _read_tabular_file(file):
    name = file.name.lower()
    if name.endswith('.csv'):
        return pd.read_csv(file, engine='python')
    else:
        return pd.read_excel(file)

def load_dataset(file, label):
    try:
        df = _read_tabular_file(file)
    except Exception as e:
        st.error(f"Error reading file '{getattr(file,'name',str(label))}': {e}")
        return None
    if df.shape[1] < 4:
        st.error(f"'{getattr(file,'name',label)}' must have at least 4 columns (ID, Easting, Northing, Elevation).")
        return None
    df = df.iloc[:, :4].copy()
    df.columns = ['id', 'easting', 'northing', 'elevation']
    for col in ['easting', 'northing', 'elevation']:
        df[col] = pd.to_numeric(df[col], errors='coerce').round(3)
    if df[['id','easting','northing','elevation']].isnull().any().any():
        st.error(f"'{label}' has missing/invalid values in required columns. Please fix and re-upload.")
        return None
    if df['id'].duplicated().any():
        dup_count = df['id'].duplicated().sum()
        st.error(f"'{label}' contains {dup_count} duplicate point ID(s). Please remove duplicates before adding.")
        return None
    df['dataset'] = label
    df['id'] = df['id'].astype(str)
    return df

def parse_text_dataset(text: str, label: str):
    text = text.strip()
    if not text:
        st.error("No pasted text provided.")
        return None
    lines = text.splitlines()
    data = []
    for i, line in enumerate(lines, start=1):
        parts = re.split(r'\s+', line.strip())
        if len(parts) < 4:
            st.error(f"Line {i} in pasted data doesn't have 4 values: '{line}'")
            return None
        try:
            idv = str(parts[0])
            e = round(float(parts[1]), 3)
            n = round(float(parts[2]), 3)
            el = round(float(parts[3]), 3)
            data.append([idv, e, n, el])
        except Exception:
            st.error(f"Invalid numeric format on line {i}: '{line}'")
            return None
    df = pd.DataFrame(data, columns=['id','easting','northing','elevation'])
    if df['id'].duplicated().any():
        st.error("Pasted dataset contains duplicate point IDs. Please fix before adding.")
        return None
    df['dataset'] = label
    return df

def add_dataset(df: pd.DataFrame, label: str):
    if label in st.session_state.labels:
        st.error(f"Dataset name '{label}' already exists. Choose a different name.")
        return False
    st.session_state.datasets.append(df)
    st.session_state.labels.append(label)
    return True

def rename_dataset(old_label: str, new_label: str):
    if not new_label:
        st.error("New name cannot be empty.")
        return False
    if new_label == old_label:
        return True
    if new_label in st.session_state.labels:
        st.error(f"Dataset name '{new_label}' already exists.")
        return False
    for df in st.session_state.datasets:
        if df['dataset'].iloc[0] == old_label:
            df['dataset'] = new_label
    idx = st.session_state.labels.index(old_label)
    st.session_state.labels[idx] = new_label
    return True

def delete_dataset(label: str):
    try:
        idx = st.session_state.labels.index(label)
    except ValueError:
        return False
    st.session_state.datasets.pop(idx)
    st.session_state.labels.pop(idx)
    return True

def export_results_to_excel(result_tables: dict):
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        used_sheetnames = set()
        for label, df in result_tables.items():
            base_name = f"Base_vs_{sanitize_label(label)}"
            sheet_name = base_name[:31]
            counter = 1
            while sheet_name in used_sheetnames:
                suffix = f"_{counter}"
                allowed = 31 - len(suffix)
                sheet_name = (base_name[:allowed] + suffix)[:31]
                counter += 1
            used_sheetnames.add(sheet_name)
            try:
                df.to_excel(writer, index=False, sheet_name=sheet_name)
            except Exception:
                sheet_name = sheet_name[:28] + ("_" + str(counter))[:3]
                df.to_excel(writer, index=False, sheet_name=sheet_name)
    buffer.seek(0)
    return buffer

def export_results_to_csv_zip(result_tables: dict):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for label, df in result_tables.items():
            name = f"Base_vs_{sanitize_label(label)}.csv"
            zf.writestr(name, df.to_csv(index=False).encode("utf-8"))
    buffer.seek(0)
    return buffer

# -------------------------
# Core comparison & matching
# -------------------------
def combine_and_diff(datasets: list, base_label: str,
                     tol_e: float, tol_n: float, tol_el: float,
                     selected_labels: list = None,
                     hide_no_matches: bool = True):
    base_df = next((df for df in datasets if df['dataset'].iloc[0] == base_label), None)
    if base_df is None:
        return {}
    base = base_df[['id','easting','northing','elevation']].copy()
    base = base.rename(columns={'id':'BaseID','easting':'Easting_Base','northing':'Northing_Base','elevation':'Elevation_Base'})
    result_tables = {}

    for comp_df in datasets:
        comp_label = comp_df['dataset'].iloc[0]
        if comp_label == base_label:
            continue
        if selected_labels and comp_label not in selected_labels:
            continue

        comp = comp_df[['id','easting','northing','elevation']].copy().rename(
            columns={'id':'CompID','easting':'Easting_Comp','northing':'Northing_Comp','elevation':'Elevation_Comp'}
        )

        merged = pd.merge(base, comp, left_on='BaseID', right_on='CompID', how='outer', suffixes=('_Base','_Comp'))

        merged['dE'] = (merged['Easting_Comp'] - merged['Easting_Base']).round(3)
        merged['dN'] = (merged['Northing_Comp'] - merged['Northing_Base']).round(3)
        merged['dElevation'] = (merged['Elevation_Comp'] - merged['Elevation_Base']).round(3)

        merged['MatchType'] = 'NoMatch'
        exact_mask = merged['BaseID'].notna() & merged['CompID'].notna()
        merged.loc[exact_mask, 'MatchType'] = 'Exact'

        nm_mask = merged['MatchType'] == 'NoMatch'
        if nm_mask.any():
            unmatched_idx = merged[nm_mask].index
            comp_ids = comp['CompID'].to_numpy()
            comp_nums = comp[['Easting_Comp','Northing_Comp','Elevation_Comp']].to_numpy(dtype=float) if not comp.empty else np.array([])

            for idx in unmatched_idx:
                eb = merged.at[idx, 'Easting_Base'] if not pd.isna(merged.at[idx, 'Easting_Base']) else np.nan
                nb = merged.at[idx, 'Northing_Base'] if not pd.isna(merged.at[idx, 'Northing_Base']) else np.nan
                elb = merged.at[idx, 'Elevation_Base'] if not pd.isna(merged.at[idx, 'Elevation_Base']) else np.nan
                if comp_nums.size == 0 or np.isnan(eb):
                    continue
                diffs_e = np.abs(comp_nums[:,0] - eb)
                diffs_n = np.abs(comp_nums[:,1] - nb)
                diffs_el = np.abs(comp_nums[:,2] - elb)
                within = (diffs_e <= tol_e) & (diffs_n <= tol_n) & (diffs_el <= tol_el)
                if within.any():
                    cand_idx = np.where(within)[0]
                    dists = np.sqrt((comp_nums[cand_idx,0]-eb)**2 +
                                    (comp_nums[cand_idx,1]-nb)**2 +
                                    (comp_nums[cand_idx,2]-elb)**2)
                    best = cand_idx[np.argmin(dists)]
                    merged.at[idx,'CompID'] = str(comp_ids[best])
                    merged.at[idx,'Easting_Comp'] = round(float(comp_nums[best,0]),3)
                    merged.at[idx,'Northing_Comp'] = round(float(comp_nums[best,1]),3)
                    merged.at[idx,'Elevation_Comp'] = round(float(comp_nums[best,2]),3)
                    merged.at[idx,'dE'] = round(merged.at[idx,'Easting_Comp'] - eb,3)
                    merged.at[idx,'dN'] = round(merged.at[idx,'Northing_Comp'] - nb,3)
                    merged.at[idx,'dElevation'] = round(merged.at[idx,'Elevation_Comp'] - elb,3)
                    merged.at[idx,'MatchType'] = 'AutoMatched'

        display_df = merged if not hide_no_matches else merged[merged['MatchType'] != 'NoMatch']

        cols = ['BaseID','CompID','Easting_Base','Northing_Base','Elevation_Base',
                'Easting_Comp','Northing_Comp','Elevation_Comp','dE','dN','dElevation','MatchType']
        display_df = display_df.reindex(columns=[c for c in cols if c in display_df.columns])

        result_tables[comp_label] = display_df.reset_index(drop=True)

    return result_tables

# -------------------------
# Styling
# -------------------------
def style_deltas(df: pd.DataFrame, hide_coordinates: bool = True):
    df_disp = df.copy()
    if hide_coordinates:
        for c in ['Easting_Base','Northing_Base','Elevation_Base','Easting_Comp','Northing_Comp','Elevation_Comp']:
            if c in df_disp.columns:
                df_disp = df_disp.drop(columns=c)

    delta_cols = [c for c in ['dE','dN','dElevation'] if c in df_disp.columns]

    def delta_gradient(val):
        if pd.isna(val):
            return ""
        v = abs(float(val))
        ratio = min(v / 0.01, 1.0)
        r = int(182 + ratio * (255 - 182))
        g = int(252 - ratio * (252 - 0))
        b = int(179 - ratio * 179)
        return f'background-color: rgb({r},{g},{b}); color:black; font-family:monospace;'

    sty = df_disp.style
    for c in delta_cols:
        sty = sty.map(lambda v: delta_gradient(v), subset=[c])

    if 'MatchType' in df_disp.columns:
        def mt_style(val):
            if val == 'Exact':
                return 'background-color: #2ca02c; color: white; font-weight: bold;'
            elif val == 'AutoMatched':
                return 'background-color: #1f77b4; color: white; font-weight: bold;'
            elif val == 'NoMatch':
                return 'background-color: #d9d9d9; color: black; font-weight: bold;'
            else:
                return ''
        sty = sty.map(lambda v: mt_style(v), subset=['MatchType'])

    for idcol in ['BaseID','CompID']:
        if idcol in df_disp.columns:
            sty = sty.format({idcol: lambda x: f"**{str(x).upper()}**"})

    sty = sty.format(na_rep="N/A", precision=3)
    return sty

# -------------------------
# UI
# -------------------------
st.set_page_config(page_title="Co-ordinate Comparison Tool", layout="wide")
st.title("📌 Co-ordinate Comparison Tool by Andy N")

# -------------------------
# Section 1: Data Management
# -------------------------
st.markdown("## 🗄️ 1. Data Management & Upload")
st.markdown("Upload CSV/XLSX datasets or paste tabular data (ID Easting Northing Elevation). You can manage, rename, or delete datasets here.")

# Multi-file upload
with st.form("multi_upload_form"):
    uploaded_files = st.file_uploader(
        "Upload CSV/XLSX dataset(s)",
        type=['csv','xls','xlsx'],
        accept_multiple_files=True,
        key=f"file_uploader_{st.session_state.file_uploader_key}"
    )
    add_files = st.form_submit_button("Add File Dataset(s) ➕")
    if add_files:
        if not uploaded_files:
            st.error("No file selected.")
        else:
            added_any = False
            for uploaded_file in uploaded_files:
                label = default_label_from_file(uploaded_file)
                if label in st.session_state.labels:
                    st.error(f"Dataset name '{label}' already exists — skipping file '{uploaded_file.name}'.")
                    continue
                df = load_dataset(uploaded_file, label)
                if df is not None:
                    ok = add_dataset(df, label)
                    if ok:
                        added_any = True
            if added_any:
                st.success("One or more dataset(s) added.")
            st.session_state.file_uploader_key += 1

# Paste form
with st.form("paste_form"):
    pasted_text = st.text_area(
        "Paste dataset text (ID Easting Northing Elevation)",
        value=st.session_state.pasted_text_input,
        height=150
    )
    paste_label = st.text_input("Dataset label for pasted data", value=f"Pasted_{len(st.session_state.datasets)+1}")
    add_paste = st.form_submit_button("Add Pasted Dataset ➕")
    if add_paste:
        if not pasted_text.strip():
            st.error("No pasted data provided.")
        else:
            if paste_label in st.session_state.labels:
                st.error(f"Dataset name '{paste_label}' already exists.")
            else:
                df = parse_text_dataset(pasted_text, paste_label)
                if df is not None:
                    ok = add_dataset(df, paste_label)
                    if ok:
                        st.success(f"Pasted dataset '{paste_label}' added.")
                        st.session_state.paste_form_key += 1
                        st.session_state.pasted_text_input = ""  # clear input

# Collapsible dataset management
show_data_mgmt = st.checkbox("Show Current Datasets (rename/delete)", value=False)
if show_data_mgmt:
    st.markdown("### Current Datasets")
    if st.session_state.labels:
        for i, label in enumerate(st.session_state.labels.copy(), start=1):
            cols = st.columns([0.5,3,0.5])
            cols[0].markdown(f"{i}.")
            new_label = cols[1].text_input("", value=label, key=f"rename_{label}")
            if new_label != label:
                ok = rename_dataset(label, new_label)
                if ok:
                    st.success(f"Renamed '{label}' → '{new_label}'")
            if cols[2].button("❌", key=f"del_{label}"):
                deleted = delete_dataset(label)
                if deleted:
                    st.success(f"Deleted dataset '{label}'")
                else:
                    st.error("Delete failed.")
    else:
        st.info("No datasets uploaded yet.")

if len(st.session_state.datasets) < 2:
    st.info("Upload or paste at least 2 datasets to compare.")
    st.stop()

# -------------------------
# Section 2: Comparison Settings
# -------------------------
st.markdown("## 🔧 2. Comparison Settings")
base_label = st.selectbox("Select Base Dataset", st.session_state.labels)

st.markdown("#### Tolerances for Auto-Match (per coordinate)")
col_e, col_n, col_el = st.columns(3)
tol_e = col_e.number_input("Easting tolerance (m)", value=0.050, step=0.001, format="%.3f")
tol_n = col_n.number_input("Northing tolerance (m)", value=0.050, step=0.001, format="%.3f")
tol_el = col_el.number_input("Elevation tolerance (m)", value=0.050, step=0.001, format="%.3f")

st.markdown("#### Select Comparison Datasets")
comp_choices = [lbl for lbl in st.session_state.labels if lbl != base_label]
selected_labels = []
for lbl in comp_choices:
    if st.checkbox(f"Include '{lbl}'", value=True):
        selected_labels.append(lbl)

st.markdown("#### Display Options")
hide_no_matches = st.checkbox("Hide points without match", value=True)
hide_coords = st.checkbox("Hide coordinates in comparison tables", value=True)

st.markdown("### Run Comparison")
if st.button("Run Comparison ▶️"):
    results = combine_and_diff(st.session_state.datasets, base_label, tol_e, tol_n, tol_el, selected_labels, hide_no_matches)
    st.session_state.last_results = results

# -------------------------
# Section 3: Comparison Results
# -------------------------
st.markdown("## 📊 3. Comparison Results")
results = st.session_state.last_results if st.session_state.last_results else combine_and_diff(
    st.session_state.datasets, base_label, tol_e, tol_n, tol_el, selected_labels, hide_no_matches
)
st.session_state.last_results = results

dataset_colors = ["#FF6F61","#6B5B95","#88B04B","#F7CAC9","#92A8D1","#955251","#B565A7","#009B77","#DD4124","#45B8AC"]

if not results:
    st.info("No comparisons to show. Make sure you've selected comparison datasets and run the comparison.")
else:
    for idx, (comp_label, df) in enumerate(results.items()):
        color = dataset_colors[idx % len(dataset_colors)]
        st.markdown(f"### Base: <span style='color:{color}; text-decoration:underline;'>{base_label}</span> vs Compare: <span style='color:{color}; text-decoration:underline;'>{comp_label}</span>", unsafe_allow_html=True)
        total_base_points = len(next((d for d in st.session_state.datasets if d['dataset'].iloc[0]==base_label), pd.DataFrame()))
        total_comp_points = len(next((d for d in st.session_state.datasets if d['dataset'].iloc[0]==comp_label), pd.DataFrame()))
        matched_points = df['MatchType'].isin(['Exact','AutoMatched']).sum()
        st.markdown(f"**Matched IDs:** {matched_points} / {max(total_base_points,total_comp_points)}")
        if df.empty:
            st.info("No matching data to display for this comparison.")
        else:
            st.dataframe(style_deltas(df, hide_coordinates=hide_coords), width='stretch')

# -------------------------
# Section 4: Export Results
# -------------------------
st.markdown("## 💾 4. Export Comparison Results")
st.markdown("Download all comparison results in Excel or CSV format for reporting or further analysis.")
if results:
    col_xl, col_zip = st.columns(2)
    with col_xl:
        excel_buf = export_results_to_excel(results)
        st.download_button("⬇️ Download Excel Report", excel_buf, file_name="comparison_results.xlsx")
    with col_zip:
        zip_buf = export_results_to_csv_zip(results)
        st.download_button("⬇️ Download CSV (ZIP)", zip_buf, file_name="comparison_results.zip")
else:
    st.info("Run a comparison to enable export.")
