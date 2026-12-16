"""Editable vector diagram of the forecasting architecture (Figure 1)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle


def architecture():
    fig, ax = plt.subplots(figsize=(10, 9.6))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(96, 0))
    ax.axis("off")
    edge = "#446FA4"
    colors = ["#AF97C6", "#87B1D0", "#76BFB7", "#E3B76B", "#E59794", "#A6C478", "#75BED0"]
    nodes = [(0, 0), (-1, 1), (1, 1), (-1.5, 2), (-.5, 2), (.5, 2), (1.5, 2)]
    parents = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    labels = ["B", "C", "D", r"$C_1$", r"$C_2$", r"$D_1$", r"$D_2$"]

    def text(x, y, s, size=10, bold=False, **kwargs):
        ax.text(x, y, s, ha="center", va="center", fontsize=size, color="#142943",
                weight="bold" if bold else "normal", **kwargs)

    def box(x, y, w, h, label="", shade="white", size=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.55",
                                    facecolor=shade, edgecolor=edge, linewidth=.9))
        if label:
            text(x + w / 2, y + h / 2, label, size)

    def arrow(a, b, bend="arc3"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#354D66",
                    lw=1, connectionstyle=bend, shrinkA=0, shrinkB=0))

    def strip(x, y, width, symbols=False):
        for i, color in enumerate(colors):
            step = width / 7
            ax.add_patch(Rectangle((x + step*i, y-1), step-.12, 2, facecolor=color, lw=0))
            if symbols:
                text(x + step*(i+.5), y, labels[i], 9)

    def tree(x, y, scale, links, label=False):
        xy = [(x + scale*i, y + scale*j) for i, j in nodes]
        for i, j in links:
            ax.plot(*zip(xy[i], xy[j]), lw=.9, color="#607E96", ls="-" if links == parents else "--")
        for i, (xx, yy) in enumerate(xy):
            ax.add_patch(Circle((xx, yy), .31*scale, facecolor=colors[i], ec="#506478", lw=.5, zorder=3))
            if label:
                text(xx, yy, labels[i], 9, zorder=4)

    for x, y, w, h, heading in [(1, 1, 36, 26, "Hierarchical histories"),
                                (40, 1, 59, 26, "Initialization"),
                                (1, 31, 23, 64, "Temporal update"),
                                (27, 31, 43, 64, "Graph update"),
                                (73, 31, 26, 64, "Level-aware gate")]:
        box(x, y, w, h)
        text(x + w/2, y+2.7, heading, 12, True)
    tree(10, 10, 4.4, parents, True)
    xx = np.linspace(0, 1, 80)
    for i, color in enumerate(colors):
        y = 7+2.4*i
        text(20, y, labels[i], 9)
        ax.plot(22+13*xx, y+.3*np.sin(19*xx+i)+.18*np.cos(27*xx-i), color=color, lw=1.2)
    arrow((22, 24), (35, 24))
    text(24, 25.7, r"$t-L+1$", 8)
    text(34, 25.7, r"$t$", 8)
    arrow((37, 14), (40, 14))
    text(47.5, 7, "Overlapping patches", 9)
    for j, color in enumerate(colors):
        for i in range(5):
            ax.add_patch(Rectangle((42+2*i, 9+2*j), 1.87, 1.84, fc=color))
    arrow((52, 12), (56, 12))
    box(56, 10.4, 22, 3.2, "Patch + position embedding", size=9)
    arrow((78, 12), (81, 12))
    strip(81, 12, 16)
    text(89, 9, r"Patch tokens $\mathbf{P}$")
    ax.plot([37, 38.5, 38.5, 54], [19, 19, 25, 25], color="#354D66", lw=1)
    arrow((54, 25), (56, 20), "angle,angleA=90,angleB=180,rad=3")
    box(56, 18.4, 11, 3.2, "Linear", "#F0F3F5")
    arrow((67, 20), (72, 20))
    text(73, 20, "+", 16)
    text(73, 15.6, "Node Emb", 9)
    text(73, 24.4, "Level Emb", 9)
    arrow((73, 16.6), (73, 18.8))
    arrow((73, 23.4), (73, 21.3))
    arrow((74, 20), (81, 20))
    strip(81, 20, 16)
    text(89, 17, r"Initial state $\mathbf{Z}^0$")
    ax.plot([60, 60, 12.5], [27, 29, 29], lw=1, color="#354D66")
    arrow((12.5, 29), (12.5, 31))
    arrow((24, 34), (27, 34))
    arrow((70, 34), (73, 34))
    for y, label in [(90, r"$P$"), (82, r"$Z^{l-1}$"), (39, r"$Z_T^l$")]:
        strip(3.3, y, 15)
        text(21, y, label)
    text(12.5, 77.2, "+", 17)
    arrow((12.5, 81), (12.5, 78.4))
    ax.plot([3.3, 2.4, 2.4], [90, 90, 77.2], lw=1, color="#354D66")
    arrow((2.4, 77.2), (11, 77.2))
    prev = 76
    for y, label, shade in [(71, "Multi-head attention", "#FFF0C9"), (64, "Add & Norm", "#EEE9F7"),
                            (57, "Feed forward", "#CBE9E9"), (50, "Add & Norm", "#EEE9F7"),
                            (43.5, "Mean pooling", "#F4F8FC")]:
        box(3.7, y-1.55, 17.6, 3.1, label, shade, 9.4)
        arrow((12.5, prev), (12.5, y+1.55))
        prev = y-1.55
    arrow((12.5, prev), (12.5, 40))
    for a, b in [(74, 64), (61, 50)]:
        ax.plot([12.5, 2.5, 2.5], [a, a, b], color="#354D66", lw=.85)
        arrow((2.5, b), (3.7, b))

    strip(29, 90, 15)
    text(46.5, 90, r"$Z_T^l$")
    text(57.5, 90, "+   Active graphs")
    arrow((48.5, 87.5), (48.5, 84))
    links = [parents, [(0, 4), (0, 5), (1, 2), (2, 6), (3, 4)],
             [(1, 2), (0, 3), (4, 6), (1, 5), (3, 6)], [(0, 4), (1, 5), (2, 3), (2, 6)]]
    for i, name in enumerate(("Hierarchy", "Similarity", "Adaptive", "Dynamic")):
        x = 32.9+10.4*i
        tree(x, 73, 2.35, links[i])
        text(x, 81, name, 9)
    arrow((48.5, 71), (48.5, 68))
    for x, name in [(34, "1-hop"), (47.5, "2-hop"), (62.7, r"$K$-hop")]:
        text(x, 57.3, name, 10)
        for i in range(7):
            ax.add_patch(Rectangle((x-4.2+1.2*i, 59), 1.1, .6, fc=colors[i]))
            for j in range(7):
                fill = "#BDDBED" if (i == j or (i+j) % 5 == 0) else "white"
                ax.add_patch(Rectangle((x-4.2+i*1.2, 59.8+1.15*j), 1.2, 1.15, fc=fill,
                                       ec="#7EAAD0", lw=.4))
    text(55, 63.5, "…", 13)
    arrow((48.5, 55.6), (48.5, 53))
    box(33, 49.8, 31, 3.2, "Shared message projection", "#CBE9E9")
    arrow((48.5, 49.8), (48.5, 46))
    box(34, 42.8, 29, 3.2, "Source fusion")
    arrow((48.5, 42.8), (48.5, 40))
    strip(39, 39, 16)
    text(58, 39, r"$Z_G^l$")

    for i, label in enumerate(("Temporal", "Graph", "Node Emb", "Level Emb")):
        box(74.4+12*(i%2), 37.4+3.5*(i//2), 11.2, 2.7, label,
            ["#E0EDFA", "#E4F2F2", "#FFF0C9", "#FFF0C9"][i], 9)
    for x in (80, 92):
        ax.plot([x, x, 86], [43.6, 44.8, 44.8], lw=.8, color="#354D66")
    prev = 44.8
    for y, label, shade in [(46.4, "Sigmoid gate", "#EEE9F7"), (52, "Fusion + feed forward", "#CBE9E9"),
                            (57.6, "Residual add & Norm", "#EEE9F7"), (67.2, "LayerNorm", "#DBEAB9"),
                            (72.4, "Linear + last value", "#F0F3F5")]:
        arrow((86, prev), (86, y))
        box(76, y, 20, 2.8, label, shade, 9.2)
        prev = y+2.8
        if y == 57.6:
            arrow((86, prev), (86, 63))
            strip(76, 64, 16)
            text(94.6, 64, r"$Z^l$")
            prev = 65
    text(86, 77.5, "Base forecasts", 10, True)
    strip(75, 80, 22, True)
    arrow((86, 81), (86, 83))
    box(74.5, 83, 23, 3.2, "BU    TD-FP    MinT-SHR", "#E2F0CE", 9.4)
    arrow((86, 86.2), (86, 88))
    text(86, 89.4, "Coherent forecasts", 10, True)
    strip(75, 92, 22, True)
    return fig
