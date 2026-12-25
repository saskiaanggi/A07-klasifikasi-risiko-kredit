import os
import matplotlib.pyplot as plt

def simpan(nama, folder="results/figures"):
    os.makedirs(folder, exist_ok=True)
    plt.savefig(os.path.join(folder, nama), dpi=150, bbox_inches="tight")
    plt.show()
