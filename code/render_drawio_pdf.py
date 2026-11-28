import html
import xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from utils import FIGURES_DIR


def parse_style(style_str: str) -> dict:
    out = {}
    for item in (style_str or "").split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def render_drawio_to_pdf(drawio_path: Path, pdf_path: Path) -> None:
    tree = ET.parse(drawio_path)
    root = tree.getroot()
    model = root.find(".//mxGraphModel")
    pw = float(model.attrib.get("pageWidth", 1120))
    ph = float(model.attrib.get("pageHeight", 640))

    nodes = {}
    edges = []
    for cell in root.findall(".//mxCell"):
        cid = cell.attrib.get("id")
        if cell.attrib.get("vertex") == "1":
            geo = cell.find("mxGeometry")
            if geo is not None:
                x = float(geo.attrib.get("x", 0))
                y = float(geo.attrib.get("y", 0))
                w = float(geo.attrib.get("width", 120))
                h = float(geo.attrib.get("height", 50))
                style = parse_style(cell.attrib.get("style", ""))
                raw_val = html.unescape(cell.attrib.get("value", "")).replace("&#xa;", "\n")
                nodes[cid] = {
                    "x": x, "y": y, "w": w, "h": h,
                    "label": raw_val,
                    "style": style,
                }
        elif cell.attrib.get("edge") == "1":
            edges.append({
                "source": cell.attrib.get("source"),
                "target": cell.attrib.get("target"),
                "style": parse_style(cell.attrib.get("style", "")),
            })

    fig, ax = plt.subplots(figsize=(pw / 95.0, ph / 95.0))
    ax.set_xlim(0, pw)
    ax.set_ylim(ph, 0)  # Invert Y to match DrawIO screen coordinates
    ax.axis("off")

    # Draw edges first (underneath boxes)
    for ed in edges:
        src = nodes.get(ed["source"])
        dst = nodes.get(ed["target"])
        if not src or not dst:
            continue
        sx = src["x"] + src["w"] / 2.0
        sy = src["y"] + src["h"]
        dx = dst["x"] + dst["w"] / 2.0
        dy = dst["y"]
        if sy > dy:  # upward or side edge fallback
            sy = src["y"] + src["h"] / 2.0
            dy = dst["y"] + dst["h"] / 2.0
        col = ed["style"].get("strokeColor", "#1B365D")
        lw = float(ed["style"].get("strokeWidth", 1.6))
        arrow = FancyArrowPatch(
            (sx, sy), (dx, dy),
            arrowstyle="-|>", mutation_scale=13,
            linewidth=lw, color=col,
            connectionstyle="arc3,rad=0.0",
            zorder=1,
        )
        ax.add_patch(arrow)

    # Draw node boxes
    for _, nd in nodes.items():
        st = nd["style"]
        fc = st.get("fillColor", "#EAF2F8")
        ec = st.get("strokeColor", "#1B365D")
        tc = st.get("fontColor", "#1F2933")
        fs = float(st.get("fontSize", 11)) * 0.76
        fw = "bold" if st.get("fontStyle", "0") == "1" else "normal"
        patch = FancyBboxPatch(
            (nd["x"], nd["y"]), nd["w"], nd["h"],
            boxstyle="round,pad=0.3,rounding_size=8",
            facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2
        )
        ax.add_patch(patch)
        ax.text(
            nd["x"] + nd["w"] / 2.0, nd["y"] + nd["h"] / 2.0,
            nd["label"], ha="center", va="center",
            color=tc, fontsize=fs, fontweight=fw, linespacing=1.35, zorder=3
        )

    plt.rcParams["pdf.fonttype"] = 42
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    for name in ["fig_roadmap", "fig_flow_q1", "fig_flow_q2"]:
        in_p = FIGURES_DIR / f"{name}.drawio"
        out_p = FIGURES_DIR / f"{name}.pdf"
        render_drawio_to_pdf(in_p, out_p)
        print(f"Rendered {in_p.name} -> {out_p.name} ({out_p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
