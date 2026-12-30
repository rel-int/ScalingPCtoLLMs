"""The style of the paper's figures: colours of the methods and matplotlib settings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLACK, GRAY, ORANGE, BLUE = "#222222", "#8A8A8A", "#E8A15B", "#3C78C3"
BP, TANPC, DPC = "#D1342C", "#3DB36B", "#8B5FBF"          # backpropagation, TanPC, ΔPC
BP_DASH = (0, (3, 1.6))


def use(legend_fontsize=19, **rc):
    """Apply the settings; `rc` overrides any of them."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 22, "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 25,
        "xtick.labelsize": 21, "ytick.labelsize": 21, "legend.fontsize": legend_fontsize, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4, "axes.edgecolor": BLACK,
        "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 5, "ytick.major.size": 5,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, **rc})
    return plt
