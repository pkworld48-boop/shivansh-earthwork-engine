import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from shapely.geometry import LineString, Polygon
import numpy as np
import io
import os
import tempfile
import zipfile
import ezdxf

# --- HIDE TOP BAR (OPTIONAL) ---
hide_top_bar = """
    <style>
        header {visibility: hidden;}
    </style>
"""
st.markdown(hide_top_bar, unsafe_allow_html=True)

# --- CORE METHODS ---
def get_toe_intersection(ogl_line, edge_x, edge_y, slope_h, is_left, max_limit):
    if slope_h == 0:
        vert_line = LineString([(edge_x, edge_y + 100), (edge_x, edge_y - 100)])
        inter = vert_line.intersection(ogl_line)
        ogl_y = inter.y if (not inter.is_empty and inter.geom_type == 'Point') else edge_y - 3
        return [(edge_x, ogl_y), (edge_x, edge_y)] if is_left else [(edge_x, edge_y), (edge_x, ogl_y)]
    
    vert_edge = LineString([(edge_x, edge_y + 100), (edge_x, edge_y - 100)])
    edge_inter = vert_edge.intersection(ogl_line)
    
    ogl_y_at_edge = edge_y - 1
    if not edge_inter.is_empty:
        if edge_inter.geom_type == 'Point': ogl_y_at_edge = edge_inter.y
        elif edge_inter.geom_type == 'MultiPoint': ogl_y_at_edge = edge_inter.geoms[0].y
        
    is_fill = edge_y >= ogl_y_at_edge
    direction = -1 if is_left else 1
    ext_x = edge_x + direction * 500
    drop = 500 / slope_h
    
    slope_line = LineString([(edge_x, edge_y), (ext_x, edge_y - drop if is_fill else edge_y + drop)])
    inter = slope_line.intersection(ogl_line)
    
    int_x, int_y = None, None
    if not inter.is_empty:
        if inter.geom_type == 'Point':
            int_x, int_y = inter.x, inter.y
        elif inter.geom_type == 'MultiPoint':
            pts = sorted(list(inter.geoms), key=lambda p: abs(p.x - edge_x))
            int_x, int_y = pts[0].x, pts[0].y
        elif inter.geom_type == 'LineString':
            int_x, int_y = inter.coords[0][0], inter.coords[0][1]
            
    exceeds_limit = True if int_x is None else (is_left and int_x < max_limit) or (not is_left and int_x > max_limit)
    
    if exceeds_limit:
        dist = abs(max_limit - edge_x)
        slope_y_at_wall = edge_y - (dist / slope_h) if is_fill else edge_y + (dist / slope_h)
        vert = LineString([(max_limit, edge_y + 100), (max_limit, edge_y - 100)])
        v_inter = vert.intersection(ogl_line)
        ogl_y_at_wall = v_inter.y if (not v_inter.is_empty and v_inter.geom_type == 'Point') else slope_y_at_wall - 2
        
        return [(max_limit, ogl_y_at_wall), (max_limit, slope_y_at_wall)] if is_left else [(max_limit, slope_y_at_wall), (max_limit, ogl_y_at_wall)]
        
    return [(int_x, int_y)]

def plot_shapely_poly(ax, poly, facecolor, edgecolor, hatch, label):
    if poly.is_empty: return
    added_label = False
    geoms = poly.geoms if hasattr(poly, 'geoms') else [poly]
    for g in geoms:
        if g.geom_type == 'Polygon':
            x, y = g.exterior.xy
            ax.fill(x, y, facecolor=facecolor, edgecolor=edgecolor, alpha=0.3, hatch=hatch, label=label if not added_label else "")
            added_label = True

def get_clean_table_indices(x_coords, prop_x_list, min_distance_factor=0.07):
    if not x_coords: return []
    x_range = max(x_coords) - min(x_coords)
    if x_range == 0: return [0]
    min_dist = x_range * min_distance_factor
    
    prop_set = set([round(x, 3) for x in prop_x_list])
    priorities = []
    for x in x_coords:
        if abs(x) <= 0.002:
            priorities.append(3) 
        elif x in prop_set:
            priorities.append(2) 
        else:
            priorities.append(1) 
            
    valid_indices = []
    sorted_indices = sorted(range(len(x_coords)), key=lambda i: (-priorities[i], i))
    
    for i in sorted_indices:
        curr_x = x_coords[i]
        clash = False
        for vi in valid_indices:
            if abs(curr_x - x_coords[vi]) < min_dist:
                clash = True
                break
        if not clash:
            valid_indices.append(i)
            
    return sorted(valid_indices)

def generate_cs_figure(current_ch, df_ogl, df_frl, l_slp, r_slp, l_max, r_max, var_branding, ent_dept, ent_work, ent_prefix, var_truescale, var_filter):
    df_o = df_ogl[df_ogl['Chainage'] == current_ch].sort_values(by='Offset')
    if df_o.empty: return None, 0.0, 0.0
    
    ogl_points = list(zip(df_o['Offset'], df_o['Elevation']))
    plot_ogl_x, plot_ogl_y = [pt[0] for pt in ogl_points], [pt[1] for pt in ogl_points]
    
    # ADVANCED OGL EXTRAPOLATION
    if len(ogl_points) >= 2:
        x0, y0 = ogl_points[0]
        x1, y1 = ogl_points[1]
        m_left = (y1 - y0) / (x1 - x0) if x1 != x0 else 0
        y_left = y0 + m_left * (-500 - x0)
        
        x_2, y_2 = ogl_points[-2]
        x_1, y_1 = ogl_points[-1]
        m_right = (y_1 - y_2) / (x_1 - x_2) if x_1 != x_2 else 0
        y_right = y_1 + m_right * (500 - x_1)
        ogl_line = LineString([(-500, y_left)] + ogl_points + [(500, y_right)])
    else:
        ogl_line = LineString([(-500, ogl_points[0][1])] + ogl_points + [(500, ogl_points[-1][1])])

    prop_x, prop_y, prop_pts = [], [], []
    cut_area, fill_area = 0.0, 0.0
    
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    fig.subplots_adjust(left=0.250, bottom=0.52, right=0.95, top=0.82) 
    
    if var_branding:
        fig.text(0.05, 0.95, "SHIV ANSH INFRA", fontsize=16, fontweight='bold', color='navy')
        fig.text(0.05, 0.91, "DGPS Survey & Infra Solutions", fontsize=10, fontstyle='italic', color='dimgray')
    
    fig.text(0.60, 0.96, ent_dept, fontsize=14, fontweight='bold', ha='center', color='black')
    fig.text(0.60, 0.92, ent_work, fontsize=11, ha='center', color='dimgray')
    
    if df_frl is not None and current_ch in df_frl['Chainage'].values:
        df_f = df_frl[df_frl['Chainage'] == current_ch].sort_values(by='Offset')
        if not df_f.empty:
            frl_points = list(zip(df_f['Offset'], df_f['Elevation']))
            
            left_toe = get_toe_intersection(ogl_line, frl_points[0][0], frl_points[0][1], l_slp, True, l_max)
            right_toe = get_toe_intersection(ogl_line, frl_points[-1][0], frl_points[-1][1], r_slp, False, r_max)
            
            prop_pts = left_toe + frl_points + right_toe
            prop_x, prop_y = [p[0] for p in prop_pts], [p[1] for p in prop_pts]
            
            # Extend OGL arrays BEFORE plotting so the green line reaches the toe with matching slope
            if min(prop_x) < plot_ogl_x[0]:
                new_x = min(prop_x)
                m_left = (plot_ogl_y[1] - plot_ogl_y[0]) / (plot_ogl_x[1] - plot_ogl_x[0]) if len(plot_ogl_x) > 1 else 0
                new_y = plot_ogl_y[0] + m_left * (new_x - plot_ogl_x[0])
                plot_ogl_x.insert(0, new_x)
                plot_ogl_y.insert(0, new_y)
            if max(prop_x) > plot_ogl_x[-1]:
                new_x = max(prop_x)
                m_right = (plot_ogl_y[-1] - plot_ogl_y[-2]) / (plot_ogl_x[-1] - plot_ogl_x[-2]) if len(plot_ogl_x) > 1 else 0
                new_y = plot_ogl_y[-1] + m_right * (new_x - plot_ogl_x[-1])
                plot_ogl_x.append(new_x)
                plot_ogl_y.append(new_y)
                
            ax.plot(prop_x, prop_y, marker='s', color='navy', label='Proposed Profile & Toe', linewidth=2.5)
            
            try:
                datum_y = min(plot_ogl_y + prop_y) - 10
                prop_poly = Polygon(prop_pts + [(prop_pts[-1][0], datum_y), (prop_pts[0][0], datum_y)])
                
                # Use EXTENDED plot_ogl_x/y for the polygon bounds
                ogl_poly_pts = [prop_pts[0]] + [(x, y) for x, y in zip(plot_ogl_x, plot_ogl_y) if prop_pts[0][0] < x < prop_pts[-1][0]] + [prop_pts[-1]]
                ogl_poly = Polygon(ogl_poly_pts + [(prop_pts[-1][0], datum_y), (prop_pts[0][0], datum_y)])
                
                cut_shape = ogl_poly.difference(prop_poly)
                fill_shape = prop_poly.difference(ogl_poly)
                
                cut_area = cut_shape.area
                fill_area = fill_shape.area
                
                qty_text = f"Earthwork Cut = {cut_area:.3f} sq.m\nEarthwork Fill = {fill_area:.3f} sq.m"
                ax.text(0.02, 0.98, qty_text, transform=ax.transAxes, fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                
                plot_shapely_poly(ax, fill_shape, 'maroon', 'maroon', '///', 'EW Fill')
                plot_shapely_poly(ax, cut_shape, 'blue', 'blue', '\\\\\\', 'EW Cut')
            except:
                pass

    # Plot OGL line AFTER extending the points
    ax.plot(plot_ogl_x, plot_ogl_y, marker='o', color='green', label='OGL', linewidth=2)

    sorted_x = sorted(list(set([round(x, 3) for x in (prop_x + plot_ogl_x)]))) if prop_pts else sorted(list(set([round(x, 3) for x in plot_ogl_x])))
    
    def get_elev(line, target_x):
        vert = LineString([(target_x, -1000), (target_x, 1000)])
        inter = line.intersection(vert)
        if not inter.is_empty:
            if inter.geom_type == 'Point': return f"{inter.y:.3f}"
            elif inter.geom_type == 'MultiPoint': return f"{inter.geoms[-1].y:.3f}" 
            elif inter.geom_type == 'LineString': return f"{max(inter.coords[0][1], inter.coords[1][1]):.3f}"
        
        min_x, min_y, max_x, max_y = line.bounds
        if abs(target_x - min_x) < 0.005: return f"{line.coords[0][1]:.3f}"
        if abs(target_x - max_x) < 0.005: return f"{line.coords[-1][1]:.3f}"
        return "-"
        
    if var_filter:
        valid_indices = get_clean_table_indices(sorted_x, prop_x, min_distance_factor=0.06)
    else:
        valid_indices = list(range(len(sorted_x)))
    
    filtered_prop = []
    filtered_ogl = []
    filtered_x = []
    
    # Make sure get_elev uses the sloped OGL line
    for i, x in enumerate(sorted_x):
        if i in valid_indices:
            filtered_prop.append(get_elev(LineString(prop_pts), x) if prop_pts else "-")
            filtered_ogl.append(get_elev(ogl_line, x))
            filtered_x.append(f"{x:.3f}")
        else:
            filtered_prop.append("")
            filtered_ogl.append("")
            filtered_x.append("")
        
    cell_text = [filtered_prop, filtered_ogl, filtered_x]
    
    ax.set_xticks([])
    the_table = ax.table(cellText=cell_text, rowLabels=["Proposed Elev (m)", "OGL Elev (m)", "Offset (m)"], loc='bottom', bbox=[0, -0.70, 1, 0.70])
    the_table.auto_set_font_size(False)
    the_table.set_fontsize(7.5)
    
    for (row, col), cell in the_table.get_celld().items():
        if col >= 0:
            cell.get_text().set_rotation(90)
            cell.get_text().set_ha('center')
            cell.get_text().set_va('center')
            
    fig.text(0.30, 0.05, "________________________\n(Seal & Sign)", ha='center', va='bottom', fontsize=11, fontweight='bold')
    fig.text(0.60, 0.05, "________________________\n(Seal & Sign)", ha='center', va='bottom', fontsize=11, fontweight='bold')
    fig.text(0.90, 0.05, "________________________\n(Seal & Sign)", ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_title(f"{ent_prefix}{current_ch}", pad=15)
    ax.set_ylabel("Elevation (m)")
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc="upper right", bbox_to_anchor=(-0.08, 1), framealpha=1.0, fontsize=8)
    
    if var_truescale:
        ax.set_aspect('equal')
        
    x_span = max(sorted_x) - min(sorted_x) if sorted_x else 20
    ax.set_xlim(min(sorted_x) - x_span * 0.05, max(sorted_x) + x_span * 0.20)
    
    all_y = plot_ogl_y + (prop_y if prop_pts else [])
    y_min, y_max = min(all_y), max(all_y)
    if y_min == y_max: y_min -= 1; y_max += 1
    ax.set_ylim(y_min - (y_max - y_min)*0.05, y_max + (y_max - y_min) * 0.55)
    
    return fig, cut_area, fill_area

def generate_ls_figure(chainages, df_ogl, df_frl, var_branding, ent_dept, ent_work, var_truescale, var_filter):
    ch_nums, ogl_c, prop_c = [], [], []
    for ch in chainages:
        df_o = df_ogl[df_ogl['Chainage'] == ch]
        if not df_o.empty:
            c_row_o = df_o.loc[df_o['Offset'].astype(float).abs().idxmin()]
            ch_nums.append(float(ch))
            ogl_c.append(float(c_row_o['Elevation']))
            
            if df_frl is not None and ch in df_frl['Chainage'].values:
                df_f = df_frl[df_frl['Chainage'] == ch]
                c_row_f = df_f.loc[df_f['Offset'].astype(float).abs().idxmin()]
                prop_c.append(float(c_row_f['Elevation']))
            else:
                prop_c.append(None)
    
    if not ch_nums: return None
    
    fig_l, ax_l = plt.subplots(figsize=(10, 8))
    fig_l.subplots_adjust(left=0.250, bottom=0.52, right=0.95, top=0.82)
    
    if var_branding:
        fig_l.text(0.05, 0.95, "SHIV ANSH INFRA", fontsize=16, fontweight='bold', color='navy')
        fig_l.text(0.05, 0.91, "DGPS Survey & Infra Solutions", fontsize=10, fontstyle='italic', color='dimgray')
    fig_l.text(0.60, 0.96, ent_dept, fontsize=14, fontweight='bold', ha='center', color='black')
    fig_l.text(0.60, 0.92, ent_work, fontsize=11, ha='center', color='dimgray')

    ax_l.plot(ch_nums, ogl_c, marker='o', color='green', label='Center OGL')
    
    valid_props = [p for p in prop_c if p is not None]
    if valid_props:
        px = [c for c, p in zip(ch_nums, prop_c) if p is not None]
        py = [p for p in prop_c if p is not None]
        ax_l.plot(px, py, marker='s', color='navy', label='Center Proposed')
        
        nan = float('nan')
        p_arr = [p if p is not None else nan for p in prop_c]
        try:
            ax_l.fill_between(ch_nums, ogl_c, p_arr, where=[(p >= o if not np.isnan(p) else False) for p, o in zip(p_arr, ogl_c)], color='maroon', alpha=0.3, label='Fill Area')
            ax_l.fill_between(ch_nums, ogl_c, p_arr, where=[(p < o if not np.isnan(p) else False) for p, o in zip(p_arr, ogl_c)], color='blue', alpha=0.3, label='Cut Area')
        except: pass
    
    prop_ch_list = [c for c, p in zip(ch_nums, prop_c) if p is not None]
    
    if var_filter:
        valid_indices = get_clean_table_indices(ch_nums, prop_ch_list, min_distance_factor=0.06)
    else:
        valid_indices = list(range(len(ch_nums)))

    filtered_prop = []
    filtered_ogl = []
    filtered_ch = []
    
    for i, ch_val in enumerate(ch_nums):
        if i in valid_indices:
            filtered_prop.append(f"{prop_c[i]:.3f}" if prop_c[i] is not None else "-")
            filtered_ogl.append(f"{ogl_c[i]:.3f}")
            filtered_ch.append(f"{ch_val:g}")
        else:
            filtered_prop.append("")
            filtered_ogl.append("")
            filtered_ch.append("")
    
    ax_l.set_xticks([])
    t_table = ax_l.table(cellText=[filtered_prop, filtered_ogl, filtered_ch], 
                         rowLabels=["Proposed Elev (m)", "Center OGL (m)", "Chainage (m)"], loc='bottom', bbox=[0, -0.70, 1, 0.70])
    t_table.auto_set_font_size(False)
    t_table.set_fontsize(7.5)
    
    for (row, col), cell in t_table.get_celld().items():
        if col >= 0:
            cell.get_text().set_rotation(90)
            cell.get_text().set_ha('center')
            cell.get_text().set_va('center')
    
    ax_l.set_title("Longitudinal Section (L-Section)", fontweight='bold', pad=15)
    ax_l.set_ylabel("Elevation (m)")
    ax_l.yaxis.set_major_locator(MultipleLocator(0.5))  
    ax_l.tick_params(axis='y', labelsize=8) 
    ax_l.grid(True, linestyle=':', alpha=0.7)
    ax_l.legend(loc="upper right", bbox_to_anchor=(-0.08, 1), framealpha=1.0, fontsize=8)
    
    if var_truescale:
        ax_l.set_aspect('equal')
        
    true_y_min, true_y_max = min(ogl_c + valid_props), max(ogl_c + valid_props)
    ax_l.set_ylim(true_y_min - 2, true_y_max + 3) 
    x_span = max(ch_nums) - min(ch_nums) if ch_nums else 100
    ax_l.set_xlim(min(ch_nums) - x_span * 0.05, max(ch_nums) + x_span * 0.25)
    
    return fig_l

# --- STREAMLIT UI ---
st.set_page_config(page_title="Shiv Ansh Infra Earthwork Engine", layout="wide")
st.markdown("<h2 style='text-align: center; color: #1a365d;'>SHIV ANSH INFRA - DIRECT PROFILE ENGINE</h2>", unsafe_allow_html=True)

ogl_csv = "Chainage,Offset,Elevation\n10,-15,98.500\n10,-5,98.700\n10,0,98.800\n10,5,98.700\n10,15,98.500"
frl_csv = "Chainage,Offset,Elevation\n10,-3.75,99.400\n10,0,99.500\n10,3.75,99.400"

st.header("1. File Management")
col1, col2 = st.columns(2)
with col1:
    st.download_button("Download OGL Template", data=ogl_csv, file_name="OGL_Template.csv", mime="text/csv")
    ogl_file = st.file_uploader("Upload OGL CSV", type=["csv"])
with col2:
    st.download_button("Download Proposed Template", data=frl_csv, file_name="Proposed_Template.csv", mime="text/csv")
    frl_file = st.file_uploader("Upload Proposed CSV (Optional)", type=["csv"])

st.header("2. Project & Scale Details")
c1, c2, c3 = st.columns(3)
var_branding = c1.checkbox("Show 'Shiv Ansh Infra'", value=True)
var_truescale = c2.checkbox("True Scale 1:1", value=False)
var_filter = c3.checkbox("Anti-Overlap Filter (Hides crowded text)", value=False)

c4, c5, c6 = st.columns(3)
ent_dept = c4.text_input("Department Name:", "Public Works Department (PWD)")
ent_work = c5.text_input("Name of Work:", "Construction of Road Project")
ent_prefix = c6.text_input("Plot Title Prefix:", "Cross Section at CH: ")

st.header("3. Boundary & Toe Slope Parameters")
tc1, tc2, tc3, tc4 = st.columns(4)
l_slp = tc1.number_input("Left Toe Slope (H:1):", value=2.0)
r_slp = tc2.number_input("Right Toe Slope (H:1):", value=2.0)
l_max = tc3.number_input("Left Max Limit (m):", value=-30.0)
r_max = tc4.number_input("Right Max Limit (m):", value=30.0)

if ogl_file:
    df_ogl = pd.read_csv(ogl_file)
    df_ogl['Chainage'] = df_ogl['Chainage'].apply(lambda x: f"{float(x):g}" if pd.notnull(x) else str(x))
    
    df_frl = None
    if frl_file:
        df_frl = pd.read_csv(frl_file)
        df_frl['Chainage'] = df_frl['Chainage'].apply(lambda x: f"{float(x):g}" if pd.notnull(x) else str(x))

    c1 = set(df_ogl['Chainage'])
    if df_frl is not None:
        c2 = set(df_frl['Chainage'])
        chainages = sorted(list(c1.intersection(c2)), key=lambda x: float(x))
        if not chainages: 
            chainages = sorted(list(c1), key=lambda x: float(x))
    else:
        chainages = sorted(list(c1), key=lambda x: float(x))
        
    if chainages:
        st.header("4. View & Export Controls")
        ch_str = st.selectbox("Select Chainage:", chainages)
        
        colA, colB = st.columns(2)
        if colA.button("View Cross Section"):
            fig, _, _ = generate_cs_figure(ch_str, df_ogl, df_frl, l_slp, r_slp, l_max, r_max, var_branding, ent_dept, ent_work, ent_prefix, var_truescale, var_filter)
            if fig: st.pyplot(fig, use_container_width=False)
                
        if colB.button("View L-Section"):
            fig_l = generate_ls_figure(chainages, df_ogl, df_frl, var_branding, ent_dept, ent_work, var_truescale, var_filter)
            if fig_l: st.pyplot(fig_l, use_container_width=False)

        st.subheader("Exports")
        export_col1, export_col2, export_col3 = st.columns(3)
        
        with export_col1:
            if st.button("Generate Batch PDFs (ZIP)"):
                with st.spinner("Generating PDFs..."):
                    zip_buffer = io.BytesIO()
                    with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
                        for c in chainages:
                            fig, _, _ = generate_cs_figure(c, df_ogl, df_frl, l_slp, r_slp, l_max, r_max, var_branding, ent_dept, ent_work, ent_prefix, var_truescale, var_filter)
                            if fig:
                                pdf_buffer = io.BytesIO()
                                fig.savefig(pdf_buffer, format="pdf", bbox_inches="tight")
                                zip_file.writestr(f"CS_CH_{c}.pdf", pdf_buffer.getvalue())
                                plt.close(fig)
                    st.download_button(label="Download ZIP", data=zip_buffer.getvalue(), file_name="Cross_Sections.zip", mime="application/zip")
                    
        with export_col2:
            if df_frl is not None:
                if st.button("Generate QTY Sheet"):
                    with st.spinner("Calculating Quantities..."):
                        qty_data = []
                        prev_ch, prev_cut, prev_fill = None, 0.0, 0.0
                        cum_cut, cum_fill = 0.0, 0.0
                        for c in chainages:
                            c_num = float(c)
                            fig, cut_area, fill_area = generate_cs_figure(c, df_ogl, df_frl, l_slp, r_slp, l_max, r_max, var_branding, ent_dept, ent_work, ent_prefix, var_truescale, var_filter)
                            plt.close(fig)
                            L = c_num - prev_ch if prev_ch is not None else 0.0
                            c_vol = (L / 2.0) * (prev_cut + cut_area) if prev_ch is not None else 0.0
                            f_vol = (L / 2.0) * (prev_fill + fill_area) if prev_ch is not None else 0.0
                            cum_cut += c_vol
                            cum_fill += f_vol
                            qty_data.append({
                                "Chainage": c, "Length (L)": round(L,3),
                                "EW Cut Area (Sqm)": round(cut_area,3), "EW Fill Area (Sqm)": round(fill_area,3), 
                                "EW Cut Vol (Cum)": round(c_vol,3), "EW Fill Vol (Cum)": round(f_vol,3), 
                                "Cum EW Cut": round(cum_cut,3), "Cum EW Fill": round(cum_fill,3)
                            })
                            prev_ch, prev_cut, prev_fill = c_num, cut_area, fill_area
                        df_qty = pd.DataFrame(qty_data)
                        csv_qty = df_qty.to_csv(index=False).encode('utf-8')
                        st.download_button("Download QTY Sheet (CSV)", data=csv_qty, file_name="Earthwork_Qty_Sheet.csv", mime="text/csv")
            else:
                st.info("Upload Proposed CSV to generate QTY sheet.")

        with export_col3:
            if st.button("Generate DXF for Current Chainage"):
                df_o = df_ogl[df_ogl['Chainage'] == ch_str].sort_values(by='Offset')
                if df_o.empty:
                    st.error("No OGL data for this chainage.")
                else:
                    ogl_points = list(zip(df_o['Offset'], df_o['Elevation']))
                    
                    if len(ogl_points) >= 2:
                        x0, y0 = ogl_points[0]
                        x1, y1 = ogl_points[1]
                        m_left = (y1 - y0) / (x1 - x0) if x1 != x0 else 0
                        y_left = y0 + m_left * (-500 - x0)
                        x_2, y_2 = ogl_points[-2]
                        x_1, y_1 = ogl_points[-1]
                        m_right = (y_1 - y_2) / (x_1 - x_2) if x_1 != x_2 else 0
                        y_right = y_1 + m_right * (500 - x_1)
                        ogl_line = LineString([(-500, y_left)] + ogl_points + [(500, y_right)])
                    else:
                        ogl_line = LineString([(-500, ogl_points[0][1])] + ogl_points + [(500, ogl_points[-1][1])])

                    plot_ogl_x, plot_ogl_y = [pt[0] for pt in ogl_points], [pt[1] for pt in ogl_points]
                    prop_pts = []
                    
                    if df_frl is not None and ch_str in df_frl['Chainage'].values:
                        df_f = df_frl[df_frl['Chainage'] == ch_str].sort_values(by='Offset')
                        if not df_f.empty:
                            frl_points = list(zip(df_f['Offset'], df_f['Elevation']))
                            left_toe = get_toe_intersection(ogl_line, frl_points[0][0], frl_points[0][1], l_slp, True, l_max)
                            right_toe = get_toe_intersection(ogl_line, frl_points[-1][0], frl_points[-1][1], r_slp, False, r_max)
                            prop_pts = left_toe + frl_points + right_toe
                            
                            prop_x = [p[0] for p in prop_pts]
                            if min(prop_x) < plot_ogl_x[0]:
                                new_x = min(prop_x)
                                m_left = (plot_ogl_y[1] - plot_ogl_y[0]) / (plot_ogl_x[1] - plot_ogl_x[0]) if len(plot_ogl_x) > 1 else 0
                                new_y = plot_ogl_y[0] + m_left * (new_x - plot_ogl_x[0])
                                plot_ogl_x.insert(0, new_x)
                                plot_ogl_y.insert(0, new_y)
                            if max(prop_x) > plot_ogl_x[-1]:
                                new_x = max(prop_x)
                                m_right = (plot_ogl_y[-1] - plot_ogl_y[-2]) / (plot_ogl_x[-1] - plot_ogl_x[-2]) if len(plot_ogl_x) > 1 else 0
                                new_y = plot_ogl_y[-1] + m_right * (new_x - plot_ogl_x[-1])
                                plot_ogl_x.append(new_x)
                                plot_ogl_y.append(new_y)

                    doc = ezdxf.new('R2010', setup=True)
                    msp = doc.modelspace()
                    doc.layers.add("OGL_LAYER", color=3) 
                    doc.layers.add("PROPOSED_LAYER", color=5) 
                    doc.layers.add("TEXT_LAYER", color=7) 
                    doc.layers.add("CENTERLINE", color=1, linetype="DASHED") 
                    
                    ogl_points_ext = list(zip(plot_ogl_x, plot_ogl_y))
                    msp.add_lwpolyline(ogl_points_ext, dxfattribs={'layer': 'OGL_LAYER'})
                    if prop_pts: msp.add_lwpolyline(prop_pts, dxfattribs={'layer': 'PROPOSED_LAYER'})
                        
                    all_y = [p[1] for p in ogl_points_ext] + ([p[1] for p in prop_pts] if prop_pts else [])
                    y_min, y_max = min(all_y) - 2, max(all_y) + 5
                    msp.add_line((0, y_min), (0, y_max), dxfattribs={'layer': 'CENTERLINE'})
                    
                    title_text = f"{ent_prefix}{ch_str}"
                    msp.add_text(title_text, dxfattribs={'insert': (0, y_max), 'layer': 'TEXT_LAYER', 'height': 1.0})
                    if var_branding: msp.add_text(ent_dept, dxfattribs={'insert': (0, y_max - 1.5), 'layer': 'TEXT_LAYER', 'height': 0.5})
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".dxf") as tmp:
                        doc.saveas(tmp.name)
                        tmp_name = tmp.name
                    with open(tmp_name, "rb") as f:
                        dxf_bytes = f.read()
                    os.unlink(tmp_name)
                    st.download_button(label="Download AutoCAD DXF", data=dxf_bytes, file_name=f"CS_CH_{ch_str}.dxf", mime="application/dxf")
