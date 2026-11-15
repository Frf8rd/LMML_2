import pandas as pd
import matplotlib.pyplot as plt

p = pd.read_csv("purchases.csv")
g = pd.read_csv("office_price_guide.csv")

# pret pe unitate vs interval corect
d = p.merge(g, on="Product")
d["unit_price"] = d["Total_paid_eur"] / d["Quantity"]
ok = d[(d.unit_price >= d.Fair_min_eur) & (d.unit_price <= d.Fair_max_eur)]

# panou: randuri = produse (List_no 1-6), coloane = piloti (1-21)
board = (ok.groupby(["List_no", "Pilot_no"]).size().unstack(fill_value=0)
           .reindex(index=range(1, 7), columns=range(1, 22), fill_value=0) > 0)

for row in board.values:
    print("".join("#" if v else "." for v in row))

fig, ax = plt.subplots(figsize=(12, 4))
ax.imshow(board.values, cmap="gray_r", aspect="equal")
ax.set_xticks(range(21)); ax.set_xticklabels(range(1, 22))
ax.set_yticks(range(6)); ax.set_yticklabels(g.sort_values("List_no").Product)
ax.set_xlabel("Pilot_no")
ax.set_title("Panoul de Crăciun")
plt.tight_layout()
plt.savefig("board.png", dpi=150)
plt.show()