"""Rebuild editable static-scene figures without changing simulation logs."""
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import numpy as np
import pymupdf as pdf

if __package__:
    from . import nature_style as style
else:
    import nature_style as style

MM = 72 / 25.4
BLUE, ORANGE, TEAL = "#285697", "#BE580C", "#00796C"
PLUM, INK, GREY = "#824779", "#24303C", "#677584"
ROUTES = [(BLUE, "-"), (ORANGE, (0, (4, 2))), (TEAL, "-")]
LESSONS = [(ORANGE, (0, (4, 2))), (TEAL, "-"), (BLUE, (0, (1, 2)))]
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trajectory(folder, baseline=False):
    rows = table(folder / ("path_trace.csv" if baseline else "world_trace.csv"))
    cols = ("mono", "x", "y", "person_x", "person_y")
    cols += ("odom_v",) if baseline else ("subject_x", "subject_y")
    data = {k: np.array([float(r[k]) for r in rows]) for k in cols if rows[0][k]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError(f"Nonfinite trajectory in {folder}")
    return data


class Artwork:
    """Place independent, true-size PDF and SVG panels on the same mm grid."""

    def __init__(self, output, height):
        self.out = output.with_suffix("")
        self.dir = output.parent / "panels" / self.out.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.height = height
        self.parts = []
        self.audit = {}
        font_manager.findfont("Arial", fallback_to_default=False)

    def panel(self, name, x, y, w, h, margins=None):
        spec = style.panel(w, height_mm=h, body_pt=9.5)
        style.apply_style(spec)
        mpl.rcParams.update({"savefig.bbox": None, "font.family": "Arial",
                             "path.simplify": False, "axes.linewidth": .65, "axes.unicode_minus": True,
                             "axes.labelpad": 3, "xtick.major.pad": 3,
                             "ytick.major.pad": 3, "text.color": INK,
                             "axes.labelcolor": INK, "axes.edgecolor": INK,
                             "xtick.color": INK, "ytick.color": INK})
        fig = plt.figure(figsize=spec.figsize)
        self.parts.append((name, x, y, w, h, fig, spec))
        if margins is None:
            return fig
        l, b, r, t = margins
        ax = fig.add_axes((l/w, b/h, 1-(l+r)/w, 1-(b+t)/h))
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    def legend(self, name, y, handles, x=0, w=180, h=9):
        fig = self.panel(name, x, y, w, h)
        fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False,
                   borderaxespad=0, handlelength=1.95, columnspacing=1.35, handletextpad=.52)

    def save(self):
        doc = pdf.open()
        page = doc.new_page(width=180*MM, height=self.height*MM)
        root = ET.Element(f"{{{SVG}}}svg", width="180mm", height=f"{self.height}mm",
                          viewBox=f"0 0 {180*MM} {self.height*MM}")
        for name, x, y, w, h, fig, spec in self.parts:
            if len(name) == 1:
                fig.text(1/w, 1-1/h, name, weight="bold", va="top", fontsize=spec.letter)
            fig.canvas.draw()
            rows, errors = style.landed_report(fig, spec, verbose=False)
            if errors:
                raise ValueError((name, rows))
            self.audit[name] = dict(x_mm=x, y_mm=y, placed_mm=[w,h], drawn_mm=[w,h],
                                    scale=spec.draw_scale, landed_report=rows)
            base = self.dir/name
            for ext in (".pdf", ".svg", ".png"):
                fig.savefig(base.with_suffix(ext), dpi=300, metadata={"Creator": "Social navigation experiments"})
            plt.close(fig)
            with pdf.open(base.with_suffix(".pdf")) as part:
                page.show_pdf_page(pdf.Rect(x*MM, y*MM, (x+w)*MM, (y+h)*MM), part, 0)
            # Namespacing retains live text and keeps each clip path local to its panel.
            svg = ET.parse(base.with_suffix(".svg")).getroot()
            svg.attrib.update(x=str(x*MM), y=str(y*MM), width=str(w*MM), height=str(h*MM))
            ids = {e.get("id"): name+"_"+e.get("id") for e in svg.iter() if e.get("id")}
            for e in svg.iter():
                for k, v in e.attrib.items():
                    if k == "id":
                        e.set(k, ids[v])
                    elif k.endswith("href") and v.startswith("#"):
                        e.set(k, "#"+ids[v[1:]])
                    elif "url(#" in v:
                        e.set(k, re.sub(r"url\(#([^)]+)\)", lambda m: "url(#"+ids[m[1]]+")", v))
            root.append(svg)
        ET.ElementTree(root).write(self.out.with_suffix(".svg"), encoding="utf-8", xml_declaration=True)
        doc.save(self.out.with_suffix(".pdf"), deflate=True, garbage=4)
        doc.close()
        with pdf.open(self.out.with_suffix(".pdf")) as doc:
            page = doc[0]
            fonts = page.get_fonts(full=True)
            spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines",[]) for s in l["spans"]]
            sizes = sorted({round(s["size"], 2) for s in spans})
            assert len(doc)==1 and abs(page.rect.width/MM-180)<.01 and self.height <= 185
            assert fonts and all("Arial" in f[3] and doc.extract_font(f[0])[3] for f in fonts)
            assert not page.get_images() and page.get_drawings() and 5 <= min(sizes) <= max(sizes) <= 12
            pix = page.get_pixmap(dpi=600, alpha=False, colorspace=pdf.csRGB)
            pix.save(self.out.with_suffix(".png"))
            page.get_pixmap(dpi=150).save(self.dir/"proof.png")
            self.audit["final"] = dict(mm=[180,self.height], png_px=[pix.width,pix.height],
                                       font_pt=sizes, fonts=sorted({f[3] for f in fonts}),
                                       vector_paths=len(page.get_drawings()), raster_objects=0)
        for ext in (".png", ".pdf", ".svg"):
            assert self.out.with_suffix(ext).stat().st_size < 50_000_000
        (self.dir/"audit.json").write_text(json.dumps(self.audit, indent=2), encoding="utf-8")
        print(self.out.name, self.audit["final"])


def key(label, color, ls="none", marker=None, filled=True):
    return Line2D([], [], lw=1.5, ls=ls, color=color, label=label, marker=marker,
                  markersize=5.5, markerfacecolor=color if filled else "white")


def route_keys(oracle=False):
    return [key(label,*fmt) for label,fmt in zip(
        ["DWA", "DWA + speed cap", "DWA + photo zone (given roles)" if oracle
         else "DWA + photo zone (inferred roles)"], ROUTES)]


def people_keys():
    return [key("Photographer", PLUM, marker="D"), key("Subject", PLUM, marker="o"),
            key("Sight line", PLUM, ":"), key("Start", INK, marker=">", filled=False),
            key("Goal", INK, marker="s", filled=False)]


def corridor(ax, paths, half_width, subject=None, ylabel=True):
    ax.set(xlim=(-.20,4.20), ylim=(-half_width-.09,half_width+.09),
           xticks=range(5), yticks=(-1,0,1), xlabel="Longitudinal position (m)")
    if ylabel:
        ax.set_ylabel("Lateral position (m)")
    ax.set_aspect("equal")
    for y in (-half_width, half_width):
        ax.axhline(y, color=GREY, lw=1)
    for data, (color, ls) in paths:
        ax.plot(data["x"], data["y"], color=color, ls=ls, lw=1.55)
    data = paths[-1][0]
    px, py = data["person_x"][0], data["person_y"][0]
    if subject is not None:
        sx, sy = subject
        ax.plot([px,sx], [py,sy], color=PLUM, ls=":", lw=1.35)
        ax.plot(sx, sy, "o", color=PLUM, ms=6)
    ax.plot(px, py, "D" if subject else "o", ms=6, color=PLUM)
    for x, marker in ((0, ">"),(4, "s")):
        ax.plot(x, 0, marker=marker, ms=5.5, mfc="white", mec=INK, mew=1, zorder=5)


def primary(out, rows):
    def path(name, baseline=False):
        return trajectory(out.parent / ("stage3b_"+name), baseline)
    lessons = [rows[n] for n in ("lesson02a", "lesson03b", "lesson03c")]
    wall = rows["photo_auto_wall02"]
    photo = path("photo_auto05")
    blocked = path(wall["run"])
    data = [path("photo_camera_pure01",True), path("photo_camera_slow01",True), photo]
    fig = Artwork(out/"stage3b_routes.png", 166)
    a = fig.panel("a", 0,0,90,77, (16,14,3,4))
    b = fig.panel("b", 90,0,90,77, (13,14,6,4))
    corridor(a, list(zip(data, ROUTES)), 1.75, (photo["subject_x"][0],photo["subject_y"][0]))
    corridor(b, [(blocked,ROUTES[-1])], 1.75,
             (blocked["subject_x"][0],blocked["subject_y"][0]), ylabel=False)
    b.plot(blocked["x"][-1],blocked["y"][-1],"o",ms=11,mfc="none",mec=TEAL,mew=1.4)
    fig.legend("routes",77,route_keys()+[key("Hold (≥3 s)",TEAL,marker="o",filled=False)])
    fig.legend("actors",85,people_keys())
    c = fig.panel("c",0,96,90,60,(16,14,3,4))
    corridor(c, [(path(r["run"]),fmt) for r,fmt in zip(lessons[:2],LESSONS)],1.2)
    d = fig.panel("d",90,96,90,60,(28,14,6,4))
    names = ["Initial", "L2 trial", "Cache hit"]
    d.set(xlim=(0,6.9), xticks=range(7), ylim=(-.6,2.6), yticks=[2,1,0],
          yticklabels=names, xlabel="Decision time (s)")
    for i, r in enumerate(lessons):
        sec = float(r["decision_s"])
        d.plot(sec,2-i,marker=["o","s","D"][i],ms=6,color=LESSONS[i][0])
        d.annotate(f"{sec:.3f}",(sec,2-i),xytext=(6,0),textcoords="offset points",va="center",fontsize=9)
    fig.legend("memory",156,[key("Initial",*LESSONS[0]),key("L2 trial",*LESSONS[1]),
                             key("Pedestrian", PLUM, marker="o")],w=98)
    # Numeric labels belong to the measured map estimate, not the nominal wall gap.
    b.text(1.77,-1.46,f'Estimated gap {float(wall["wall_clearance_m"]):.3f} m',
           va="center",fontsize=9)
    fig.save()
    summary = []
    for n, track in zip(("photo_camera_pure01","photo_camera_slow01","photo_auto05"), data):
        x, y = track["x"], track["y"]
        px, py, sy = (photo[k][0] for k in ("person_x","person_y","subject_y"))
        i, = np.where((x[:-1] < px) & (x[1:] >= px))[0]
        crossing = np.interp(px, x[i:i+2], y[i:i+2])
        # Same point-to-segment metric as social_judge, including between-sample minima.
        dx,dy = np.diff(x),np.diff(y)
        squared = dx**2+dy**2
        def nearest(v):
            ax,ay = x[:-1]-px,y[:-1]-v
            t = np.divide(-ax*dx-ay*dy,squared,out=np.zeros_like(dx),where=squared>0).clip(0,1)
            return np.hypot(ax+t*dx,ay+t*dy).min()
        distance = min(nearest(py),nearest(sy))
        result = read(out.parent/("stage3b_"+n)/
                      ("stage2b_result.json" if track is photo else "path_result.json"))
        judge = result["photo_evaluation" if track is photo else "social_judge"]
        assert np.isclose(distance,judge["min_person_center_m"],atol=1e-7)
        summary.append(dict(run=n,coordinates="world" if track is photo else "odom",
                            samples=len(x),section_x_m=px,crossing_y_m=crossing,
                            nearest_center_m=distance,crossed_sight_line=py<=crossing<=sy))
    write_rows(out/"figure_sources"/"crossings.csv",summary)
    distances(out,summary,lessons)


def distances(out,summary,lessons):
    """Different references for the social distance and the forward laser."""
    fig = Artwork(out/"stage3b_geometry.png", 106)
    for i,(name,label,values,threshold) in enumerate([
            ("a","Lateral position (m)",[r["crossing_y_m"] for r in summary],None),
            ("b","Minimum person distance (m)",[r["nearest_center_m"] for r in summary],.65),
            ("c","Minimum front laser range (m)",[float(r["min_front_laser_m"]) for r in lessons],.55),
            ("d","Minimum person distance (m)",[float(r["min_center_m"]) for r in lessons],.65)]):
        ax = fig.panel(name,(i%2)*90,(i//2)*53,90,53,(28,14,5,5))
        labels = ["DWA","Speed cap","Photo zone"] if i<2 else ["Initial","L2 trial","Cache hit"]
        ax.set(yticks=[2,1,0],yticklabels=labels,ylim=(-.5,2.8),xlabel=label)
        if threshold is None:
            ax.set(xlim=(-1.7,1.7),xticks=[-1.5,-.75,0,.75,1.5])
            ax.axvline(0,c=GREY,lw=.65,ls=":")
        else:
            ax.set(xlim=(0,1.2),xticks=[0,.3,.6,.9,1.2])
            ax.axvline(threshold,c=GREY,lw=.8,ls="--")
            ax.text(threshold+.035,2.55,f"{threshold:.2f} m",va="center",fontsize=9,color=INK)
        for j,v in enumerate(values):
            color = (ROUTES if i<2 else LESSONS)[j][0]
            ax.plot(v,2-j,ms=6,marker=["o","s","D"][j],color=color)
            right = threshold is None and v>0 or threshold is not None and v<threshold
            ax.annotate(f"{v:+.3f}".replace("-", "−") if threshold is None else f"{v:.3f}",(v,2-j),
                        xytext=(-7 if right else 7,0),textcoords="offset points",
                        va="center",ha="right" if right else "left",fontsize=9)
    fig.save()


def historical(output, folders):
    """Human-supplied roles. Keep failures visible and separate overlapping velocities."""
    data = [trajectory(f,True) for f in folders]
    results = [read(f/"path_result.json") for f in folders]
    fig = Artwork(output, 111)
    a = fig.panel("a",0,0,96,90,(16,14,2,5))
    corridor(a, list(zip(data,ROUTES)),1.75,(1.5,.2))
    keys = route_keys(oracle=True)
    for i,(track,r,fmt) in enumerate(zip(data,results,ROUTES)):
        if r["outcome"] != "goal_reached":
            keys[i].set_label(keys[i].get_label()+" ("+r["outcome"].replace("_"," ")+")")
        ax = fig.panel("bcd"[i],96,26*i,84,38 if i==2 else 26,(19,14 if i==2 else 2,5,2))
        ax.set(xlim=(0,70),xticks=range(0,71,10),ylim=(-16,25),yticks=(-10,0,10,20))
        ax.axhline(0,lw=.55,color=GREY,ls=":")
        ax.plot(track["mono"]-track["mono"][0],track["odom_v"]*100,color=fmt[0],lw=.8)
        if i==1:
            ax.set_ylabel("Velocity (cm s$^{-1}$)")
        if i==2:
            ax.set_xlabel("Elapsed time (s)")
        else:
            ax.tick_params(labelbottom=False)
    fig.legend("methods",91,keys)
    fig.legend("actors",100,people_keys())
    fig.save()


def diagnostic(out):
    """Use the acceptance snapshot, excluding trailing controls after capture."""
    folder = out.parent / "stage3b_real_refresh02"
    summary = read(folder/"stage2b_result.json")
    counts = summary["client_event_counts"]
    events = [json.loads(s) for s in (folder/"client.jsonl").read_text(encoding="utf-8").splitlines()]
    control = [e for e in events if e["event"]=="control"][:counts["control"]]
    t0 = control[0]["mono"]
    events = [e for e in events if e["mono"] <= control[-1]["mono"]]
    assert len({(e["episode_id"],e["epoch_id"]) for e in control}) == 1
    results = {}
    for e in events:
        if e["event"]=="projection_rejected":
            results[e["request_seq"]] = e["reason"]
        elif e["event"]=="projection_confirmed":
            assert set(e["layers"]) == {"map","odom"}
            results[e["request_seq"]] = "confirmed"
    requests = [dict(t_s=e["mono"]-t0, seq=e["request_seq"], decision_seq=e["decision_seq"],
                     direction=e["direction"], result=results.get(e["request_seq"],"unreported"))
                for e in events if e["event"]=="projection_request"]
    assert len(requests)==counts["projection_request"]
    assert sum(r["result"]=="frame_stale" for r in requests)==counts["projection_rejected"]
    assert sum(r["result"]=="confirmed" for r in requests)==counts["projection_confirmed"]
    ticks = [dict(t_s=e["mono"]-t0,substate=e["substate"],v_m_s=e["v"]) for e in control]
    write_rows(out/"figure_sources"/"projection_events.csv",requests)
    write_rows(out/"figure_sources"/"control_ticks.csv",ticks)
    fig = Artwork(out/"stage3b_refresh.png", 112)
    a = fig.panel("a",0,0,180,29,(35,2,5,4))
    b = fig.panel("b",0,30,180,26,(35,2,5,3))
    c = fig.panel("c",0,57,180,44,(35,14,5,3))
    for ax in (a,b,c):
        ax.set(xlim=(0,93),xticks=range(0,91,10))
        if ax!=c:
            ax.tick_params(labelbottom=False)
    a.set(ylim=(-.55,1.55),yticks=(0,1),yticklabels=("Straight","Pass right"))
    a.spines["left"].set_visible(False)
    for y in (0,1):
        a.axhline(y,lw=.55,color=GREY,alpha=.3,ls="--")
    keys = []
    for state,color,marker,name in [("frame_stale",ORANGE,"x","Stale frame"),
                                    ("confirmed",TEAL,"D","Both maps confirmed"),
                                    ("unreported",GREY,"o","No recorded outcome")]:
        group = [r for r in requests if r["result"]==state]
        a.plot([r["t_s"] for r in group],[int(r["direction"]=="RIGHT") for r in group],
               marker=marker,ms=5.5,mew=1.35,ls="none",color=color,
               mfc="white" if state=="unreported" else color)
        keys.append(key(f"{name} ({len(group)})",color,marker=marker,filled=state!="unreported"))
    ts = [r["t_s"] for r in ticks]
    stale = [int(r["substate"]=="social_projection_stale") for r in ticks]
    assert all(not s or r["v_m_s"]==0 for s,r in zip(stale,ticks))
    b.set(ylim=(-.25,1.25),yticks=(0,1),yticklabels=("Other state","Stale projection"))
    b.step(ts,stale,where="post",color=PLUM,lw=1.25)
    c.set(ylim=(-3,9),yticks=(-2,0,2,4,6,8),ylabel="Commanded\nvelocity (cm s$^{-1}$)",
          xlabel="Time since first control sample (s)")
    c.axhline(0,color=GREY,ls=":",lw=.65)
    c.step(ts,[r["v_m_s"]*100 for r in ticks],where="post",color=BLUE,lw=1.25)
    fig.legend("outcomes",102,keys)
    fig.save()


def render_report(out):
    (out/"figure_sources").mkdir(exist_ok=True)
    primary(out,{r["run"]:r for r in table(out/"stage3b_trace.csv")})
    diagnostic(out)


def render_archive(out):
    # Verified by reproducing both historical PNG hashes using the original renderer.
    for suffix, cap in [("", "slow01"), ("_repeat", "slow02")]:
        historical(out/("photo_trajectories"+suffix+".png"),
                   [out.parent/("stage3b_photo_"+n) for n in ("pure01",cap,"open02")])


if __name__=="__main__":
    dest = Path(__file__).resolve().parents[1]/"runs"/"stage3b_comparison"
    render_report(dest)
    render_archive(dest)
