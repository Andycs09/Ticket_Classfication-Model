"""
India Ticket Hotspot Heatmap
============================
Reads  : cluster_hotspots.csv  (cluster, cluster_label, Tech_City, ticket_count)
Outputs: india_ticket_heatmap.html  (open in any browser)

Install deps once:
    pip install folium pandas
"""

import pandas as pd
import folium
from folium.plugins import HeatMap
import webbrowser, os

# ── Manual cluster → clean label mapping ─────────────────────────────────────
MANUAL_LABELS = {
    # Software
    23: "Software Issue", 4: "Software Issue", 11: "Software Issue",
    44: "Software Issue", 51: "Software Issue", 48: "Software Issue",
    45: "Software Issue", 43: "Software Issue", 50: "Software Issue",
    # Hardware
    7: "Hardware Issue", 14: "Hardware Issue", 29: "Hardware Issue",
    38: "Hardware Issue", 57: "Hardware Issue", 56: "Hardware Issue",
    49: "Hardware Issue", 37: "Hardware Issue", 19: "Hardware Issue",
    16: "Hardware Issue",
    # Network
    22: "Network Issue", 55: "Network Issue", 17: "Network Issue",
    15: "Network Issue", 21: "Network Issue", 18: "Network Issue",
    27: "Network Issue", 54: "Network Issue",
    # Security
    0: "Security Issue", 28: "Security Issue", 35: "Security Issue",
    25: "Security Issue", 20: "Security Issue",
    # Recovering
    40: "Recovering Issue", 39: "Recovering Issue", 47: "Recovering Issue",
    34: "Recovering Issue", 36: "Recovering Issue", 46: "Recovering Issue",
    30: "Recovering Issue", 32: "Recovering Issue", 26: "Recovering Issue",
    # Application
    2: "Application Crash", 24: "Application Issue",
    # Firmware
    12: "Firmware Update Error",
    # Battery
    6: "Battery Life Issue", 1: "Charging Issue",
    # Troubleshooting
    33: "Troubleshooting", 53: "Troubleshooting", 52: "Troubleshooting",
    # Guidance / Config
    3: "Guidance Request", 41: "Guidance Request", 42: "Configuration Issue",
    # Productivity
    31: "Productivity Issue",
    # Urgent
    9: "Urgent Support Request", 10: "Critical Assistance Needed",
    8: "Unresolved Issue",
    # Other
    5: "Factory Reset", 13: "Error Message",
}

# Category → display color
CATEGORY_COLORS = {
    "Software Issue":          "#ef4444",
    "Hardware Issue":          "#f97316",
    "Network Issue":           "#3b82f6",
    "Security Issue":          "#a855f7",
    "Recovering Issue":        "#22c55e",
    "Application Crash":       "#ec4899",
    "Application Issue":       "#f43f5e",
    "Firmware Update Error":   "#14b8a6",
    "Battery Life Issue":      "#eab308",
    "Charging Issue":          "#facc15",
    "Troubleshooting":         "#64748b",
    "Guidance Request":        "#06b6d4",
    "Configuration Issue":     "#8b5cf6",
    "Productivity Issue":      "#84cc16",
    "Urgent Support Request":  "#dc2626",
    "Critical Assistance Needed": "#991b1b",
    "Unresolved Issue":        "#78716c",
    "Factory Reset":           "#0ea5e9",
    "Error Message":           "#fb923c",
}

# ── City coordinates ──────────────────────────────────────────────────────────
CITY_COORDS = {
    "Agra": (27.176, 78.008), "Ahmedabad": (23.023, 72.572),
    "Amritsar": (31.634, 74.872), "Aurangabad": (19.877, 75.343),
    "Bangalore": (12.972, 77.594), "Belgaum": (15.849, 74.497),
    "Bhopal": (23.259, 77.413), "Bhubaneswar": (20.296, 85.824),
    "Chandigarh": (30.733, 76.779), "Chennai": (13.083, 80.270),
    "Coimbatore": (11.017, 76.953), "Dehradun": (30.316, 78.032),
    "Delhi": (28.704, 77.102), "Faridabad": (28.408, 77.317),
    "Ghaziabad": (28.670, 77.454), "Gurgaon": (28.459, 77.026),
    "Guwahati": (26.145, 91.743), "Gwalior": (26.218, 78.183),
    "Hubli": (15.366, 75.124), "Hyderabad": (17.385, 78.487),
    "Indore": (22.719, 75.857), "Jaipur": (26.912, 75.787),
    "Jamshedpur": (22.802, 86.185), "Jodhpur": (26.295, 73.017),
    "Kanpur": (26.449, 80.331), "Kochi": (9.931, 76.267),
    "Kolkata": (22.573, 88.363), "Lucknow": (26.847, 80.947),
    "Madurai": (9.925, 78.120), "Mangalore": (12.914, 74.856),
    "Mohali": (30.705, 76.717), "Mumbai": (19.076, 72.877),
    "Mysore": (12.296, 76.639), "Nagpur": (21.146, 79.088),
    "Nashik": (19.998, 73.790), "Noida": (28.535, 77.391),
    "Patna": (25.594, 85.137), "Pune": (18.520, 73.856),
    "Raipur": (21.251, 81.633), "Ranchi": (23.344, 85.309),
    "Salem": (11.665, 78.146), "Siliguri": (26.725, 88.396),
    "Surat": (21.170, 72.831), "Thiruvananthapuram": (8.524, 76.936),
    "Tiruchirappalli": (10.790, 78.704), "Udaipur": (24.585, 73.712),
    "Vadodara": (22.307, 73.181), "Vijayawada": (16.508, 80.648),
    "Visakhapatnam": (17.687, 83.218), "Warangal": (18.000, 79.588),
}

# ── Load & filter CSV ─────────────────────────────────────────────────────────
CSV_PATH = "cluster_hotspots.csv"
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()

# Keep ONLY rows whose cluster is in MANUAL_LABELS
df = df[df["cluster"].isin(MANUAL_LABELS)]
df["clean_label"] = df["cluster"].map(MANUAL_LABELS)

# Aggregate total per city (across kept clusters only)
city_totals = (
    df.groupby("Tech_City")["ticket_count"]
    .sum().reset_index().rename(columns={"ticket_count": "total_tickets"})
)

# Category breakdown per city → sum tickets per clean_label
city_cats = (
    df.groupby(["Tech_City", "clean_label"])["ticket_count"]
    .sum().reset_index()
    .sort_values(["Tech_City", "ticket_count"], ascending=[True, False])
)

city_cat_dict = city_cats.groupby("Tech_City").apply(
    lambda g: g[["cluster", "clean_label", "ticket_count"]].to_dict("records")
    if False else
    [{"label": r["clean_label"], "count": int(r["ticket_count"])}
     for _, r in g.iterrows()]
).reset_index().rename(columns={0: "cats"})

city_df = city_totals.merge(city_cat_dict, on="Tech_City")
city_df["coords"] = city_df["Tech_City"].map(CITY_COORDS)
matched = city_df[city_df["coords"].notna()].copy()

print(f"✅  {len(matched)} cities | {matched['total_tickets'].sum()} total tickets (MANUAL_LABELS only)")

# ── Build Folium map ──────────────────────────────────────────────────────────
m = folium.Map(location=[22.5, 82.0], zoom_start=5,
               tiles="CartoDB dark_matter", control_scale=False)

# Heatmap
max_t = matched["total_tickets"].max()
heat_data = [[r["coords"][0], r["coords"][1], r["total_tickets"] / max_t]
             for _, r in matched.iterrows()]
HeatMap(heat_data, min_opacity=0.30, radius=42, blur=28, max_zoom=10,
        gradient={0.2:"#0000ff", 0.4:"#00ffff", 0.6:"#00ff00",
                  0.75:"#ffff00", 0.9:"#ff7f00", 1.0:"#ff0000"}).add_to(m)

# Circle markers
def dot_color(t):
    if t >= 15: return "#b91c1c"
    if t >= 8:  return "#ef4444"
    if t >= 4:  return "#f59e0b"
    return "#3b82f6"

def dot_r(t):
    if t >= 15: return 13
    if t >= 8:  return 10
    if t >= 4:  return 8
    return 6

for _, row in matched.iterrows():
    lat, lon = row["coords"]
    city, total, cats = row["Tech_City"], int(row["total_tickets"]), row["cats"]

    rows_html = "".join(f"""
      <tr>
        <td style='padding:5px 10px 5px 0;color:#e5e7eb;font-size:13px'>{c['label']}</td>
        <td style='padding:5px 0;font-weight:700;font-size:14px;text-align:right;
                   color:{CATEGORY_COLORS.get(c['label'],"#e5e7eb")}'>{c['count']}</td>
      </tr>
      <tr>
        <td colspan='2' style='padding:0 0 6px 0'>
          <div style='height:3px;background:#1a1d27;border-radius:2px'>
            <div style='height:3px;border-radius:2px;
                        background:{CATEGORY_COLORS.get(c['label'],"#3b82f6")};
                        width:{min(100,int(c["count"]/max(cats,key=lambda x:x["count"])["count"]*100))}%'></div>
          </div>
        </td>
      </tr>""" for c in cats)

    popup_html = f"""
    <div style='background:#1a1d27;border:1px solid #2e3149;border-radius:10px;
                padding:14px 16px;width:270px;font-family:Segoe UI,sans-serif'>
      <div style='display:flex;justify-content:space-between;align-items:center;
                  margin-bottom:10px;border-bottom:1px solid #2e3149;padding-bottom:8px'>
        <span style='font-size:16px;font-weight:700;color:#fff'>{city}</span>
        <span style='background:#1e3a5f;border:1px solid #2563eb55;color:#60a5fa;
                     padding:3px 11px;border-radius:20px;font-size:11px;font-weight:600'>
          {total} tickets</span>
      </div>
      <div style='color:#6b7280;font-size:11px;margin-bottom:10px'>
        {len(cats)} issue categor{"ies" if len(cats)!=1 else "y"}</div>
      <table style='width:100%;border-collapse:collapse'>{rows_html}</table>
    </div>"""

    tooltip_html = (f"<div style='background:#1a1d27;border:1px solid #2e3149;"
                    f"border-radius:6px;padding:5px 10px;color:#e5e7eb;"
                    f"font-size:12px;font-family:Segoe UI,sans-serif'>"
                    f"<b>{city}</b> · {total} tickets</div>")

    folium.CircleMarker(
        location=[lat, lon], radius=dot_r(total),
        color="white", weight=1.5, fill=True,
        fill_color=dot_color(total), fill_opacity=0.85,
        popup=folium.Popup(popup_html, max_width=290),
        tooltip=folium.Tooltip(tooltip_html),
    ).add_to(m)

# Legend
legend_html = """
<div style='position:fixed;bottom:28px;left:16px;z-index:9999;
            background:#1a1d27ee;border:1px solid #2e3149;border-radius:8px;
            padding:12px 16px;font-family:Segoe UI,sans-serif'>
  <div style='font-size:11px;font-weight:600;color:#e5e7eb;margin-bottom:8px'>Ticket Volume</div>
  <div style='display:flex;align-items:center;gap:8px;margin-bottom:5px'>
    <div style='width:10px;height:10px;border-radius:50%;background:#3b82f6'></div>
    <span style='font-size:11px;color:#9ca3af'>Low (&lt; 4)</span></div>
  <div style='display:flex;align-items:center;gap:8px;margin-bottom:5px'>
    <div style='width:12px;height:12px;border-radius:50%;background:#f59e0b'></div>
    <span style='font-size:11px;color:#9ca3af'>Medium (4–7)</span></div>
  <div style='display:flex;align-items:center;gap:8px;margin-bottom:5px'>
    <div style='width:14px;height:14px;border-radius:50%;background:#ef4444'></div>
    <span style='font-size:11px;color:#9ca3af'>High (8–14)</span></div>
  <div style='display:flex;align-items:center;gap:8px'>
    <div style='width:16px;height:16px;border-radius:50%;background:#b91c1c'></div>
    <span style='font-size:11px;color:#9ca3af'>Critical (15+)</span></div>
</div>"""
m.get_root().html.add_child(folium.Element(legend_html))

OUT = "india_ticket_heatmap.html"
m.save(OUT)
print(f"✅  Saved → {os.path.abspath(OUT)}")
webbrowser.open(f"file://{os.path.abspath(OUT)}")