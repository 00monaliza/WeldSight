"""Результаты трёх GPU-прогонов RIAWELC (ResNet-34/ImageNet, T4), перенесены из вывода обучения в Colab.
seed 42: runs/riawelc_baseline_20261129-203039 (дважды воспроизведён с идентичными метриками)
seed 1 : runs/riawelc_baseline_20261130-080339
seed 2 : runs/riawelc_baseline_20261130-082425"""
import statistics as st
SEEDS = [42, 1, 2]
# test: (recall, CI lo, CI hi, precision, F1, AUROC) по классам; macro: recall, precision, F1, AUROC
T = {
 42: {"crack": (88.5, 83.8, 91.7, 69.0, .776, .882), "porosity": (97.1, 94.7, 98.9, 96.7, .969, .998),
      "lop": (24.8, 4.8, 52.1, 79.9, .378, .743), "macro": (70.1, 81.9, .708, .874),
      "ref": {"auc": (.875, .875, .925), "r30": (82.1, 82.1, 88.7), "r0": 75.3},
      "err": {"pe": .704, "mi": .620, "mp": .701}, "lop_img": 58.3},
 1:  {"crack": (91.0, 84.1, 95.3, 74.8, .821, .959), "porosity": (99.8, 99.4, 100.0, 95.8, .977, .999),
      "lop": (42.7, 17.0, 63.8, 89.2, .578, .937), "macro": (77.8, 86.6, .792, .965),
      "ref": {"auc": (.903, .910, .949), "r30": (85.6, 87.2, 92.4), "r0": 81.8},
      "err": {"pe": .890, "mi": .736, "mp": .871}, "lop_img": 58.3},
 2:  {"crack": (61.4, 54.3, 75.5, 77.0, .683, .909), "porosity": (99.6, 99.1, 99.9, 91.5, .953, .999),
      "lop": (22.9, 2.7, 48.5, 89.3, .365, .884), "macro": (61.3, 85.9, .667, .931),
      "ref": {"auc": (.846, .826, .897), "r30": (80.2, 75.2, 84.0), "r0": 65.5},
      "err": {"pe": .892, "mi": .568, "mp": .882}, "lop_img": 50.0},
}
VAL = {  # по эпохам
 42: {"f1": [.7314,.7144,.7636,.8994,.8527,.8398,.8516,.8850,.9015,.8922,.8731,.8645,.8764,.8893,.8952,.8310],
      "vl": [.1214,.1644,.1447,.0430,.0835,.0921,.0719,.0662,.0556,.0553,.0638,.0742,.0460,.0558,.0526,.1081]},
 1:  {"f1": [.8318,.8383,.8772,.7856,.8122,.9031,.8897,.7921,.8196,.8838,.8995,.8560,.8928],
      "vl": [.0803,.0751,.0608,.1181,.0956,.0492,.0453,.1213,.0979,.0492,.0527,.0872,.0865]},
 2:  {"f1": [.9268,.7328,.9202,.7771,.7433,.8748,.8793,.9287,.8965,.7505,.9125,.8894,.8589,.8385,.8438],
      "vl": [.0346,.1511,.0353,.0772,.2059,.0509,.0549,.0241,.0480,.2150,.0432,.0451,.0748,.1141,.0985]},
}
if __name__ == "__main__":
    def ms(v): return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"
    for k in ("crack","porosity","lop"):
        print(k, "recall", ms([T[s][k][0] for s in SEEDS]), "prec", ms([T[s][k][3] for s in SEEDS]),
              "F1", ms([T[s][k][4] for s in SEEDS]), "AUROC", ms([T[s][k][5] for s in SEEDS]))
    print("macro recall", ms([T[s]["macro"][0] for s in SEEDS]), "prec", ms([T[s]["macro"][1] for s in SEEDS]),
          "F1", ms([T[s]["macro"][2] for s in SEEDS]), "AUROC", ms([T[s]["macro"][3] for s in SEEDS]))
    for i,n in enumerate(("model","random","oracle")):
        print("ref AUC",n, ms([T[s]["ref"]["auc"][i] for s in SEEDS]))
    print("model-random AUC", [round(T[s]["ref"]["auc"][0]-T[s]["ref"]["auc"][1],3) for s in SEEDS],
          ms([T[s]["ref"]["auc"][0]-T[s]["ref"]["auc"][1] for s in SEEDS]))
    print("r30 model-random", [round(T[s]["ref"]["r30"][0]-T[s]["ref"]["r30"][1],1) for s in SEEDS])
    for m in ("pe","mi","mp"): print("err",m, ms([T[s]["err"][m] for s in SEEDS]))
    print("best val F1", [max(VAL[s]["f1"]) for s in SEEDS], "best ep", [VAL[s]["f1"].index(max(VAL[s]["f1"]))+1 for s in SEEDS])
    print("epochs", [len(VAL[s]["f1"]) for s in SEEDS])
