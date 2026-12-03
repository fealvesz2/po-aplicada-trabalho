"""Gerador do Simulador de Pênaltis para Goleiros (PO Aplicada).

Lê a base coletada da StatsBomb Open Data (`data/penaltis_statsbomb_2022_2026.csv`),
treina o modelo logístico regularizado (5-fold CV) na perspectiva do batedor
(com decisão e análise focadas no goleiro), valida a Programação Linear
(primal do goleiro, dual do batedor e Simplex) via SciPy e gera o simulador
web standalone `index.html`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

LADOS = ["Esquerda", "Centro", "Direita"]
ALTURAS_TOP_DOWN = ["Alto", "Meio", "Baixo"]
ALTURAS_ORDEM_MODELO = ["Baixo", "Meio", "Alto"]
ZONAS: list[tuple[str, str]] = [(l, a) for a in ALTURAS_ORDEM_MODELO for l in LADOS]

PE_PT_MAP = {
    "Right Foot": "Destro (pé direito)",
    "Left Foot": "Canhoto (pé esquerdo)",
}

TECNICA_PT_MAP = {
    "Diving": "Mergulhou",
    "Standing": "Ficou em pé",
}

FREQ_LADO = {"Esquerda": 0.45, "Centro": 0.10, "Direita": 0.45}
FREQ_ALTURA = {"Baixo": 0.45, "Meio": 0.40, "Alto": 0.15}
ALC_LADO = {0: 1.0, 1: 0.2, 2: 0.0}
ALC_ALTURA = {0: 1.0, 1: 0.5, 2: 0.15}

H_IDX = {"Baixo": 0, "Meio": 1, "Alto": 2}
L_IDX = {"Esquerda": 0, "Centro": 1, "Direita": 2}


def alcance(c: tuple[str, str], g: tuple[str, str]) -> float:
    """Calcula o alcance a(i, j) entre a zona do chute i e a do goleiro j."""
    dl = abs(L_IDX[c[0]] - L_IDX[g[0]])
    da = abs(H_IDX[c[1]] - H_IDX[g[1]])
    return ALC_LADO[dl] * ALC_ALTURA[da]


def simplex_primal_simplex(M: np.ndarray) -> dict[str, Any]:
    """Mesma implementação Simplex (regra de Bland) usada no navegador."""
    m, n = M.shape
    T = np.zeros((m, n + m + 1), dtype=float)
    T[:, :n] = M
    T[:, n : n + m] = np.eye(m)
    T[:, n + m] = 1.0
    obj = np.zeros(n + m + 1, dtype=float)
    obj[:n] = -1.0
    basis = [n + i for i in range(m)]

    for _ in range(1000):
        c = -1
        for j in range(n + m):
            if obj[j] < -1e-12:
                c = j
                break
        if c < 0:
            break
        r = -1
        best = float("inf")
        for i in range(m):
            if T[i, c] > 1e-12:
                q = T[i, n + m] / T[i, c]
                if q < best - 1e-12 or (abs(q - best) <= 1e-12 and basis[i] < basis[r]):
                    best = q
                    r = i
        pv = T[r, c]
        T[r] = T[r] / pv
        for i in range(m):
            if i != r and abs(T[i, c]) > 1e-15:
                T[i] = T[i] - T[i, c] * T[r]
        obj = obj - obj[c] * T[r]
        basis[r] = c

    v = 1.0 / obj[n + m]
    q = np.zeros(n, dtype=float)
    for i, b in enumerate(basis):
        if b < n:
            q[b] = T[i, n + m]
    y = q * v
    x = obj[n : n + m] * v
    return {"v": float(v), "w": float(1.0 - v), "y": y, "x": x}


def solve_lp_scipy(M: np.ndarray) -> dict[str, Any]:
    """Resolve primal do goleiro (maximizar evitar gol) e dual do batedor no SciPy."""
    n = M.shape[0]
    evitar_mat = 1.0 - M  # evitar_mat[i, j] = chance de evitar gol se batedor chuta i e goleiro vai j

    # Primal do goleiro: vars [y0..y8, w]; max w  <=>  min -w
    # -sum_j y_j (1 - M[i, j]) + w <= 0   para todo chute i
    c_gk = np.zeros(n + 1)
    c_gk[-1] = -1.0
    A_ub_gk = np.hstack([-evitar_mat, np.ones((n, 1))])
    b_ub_gk = np.zeros(n)
    A_eq = np.ones((1, n + 1))
    A_eq[0, -1] = 0.0
    b_eq = np.array([1.0])
    bounds = [(0.0, 1.0)] * n + [(None, None)]
    res_gk = linprog(c_gk, A_ub=A_ub_gk, b_ub=b_ub_gk, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res_gk.success:
        raise RuntimeError(f"SciPy falhou no primal do goleiro: {res_gk.message}")

    # Dual / problema do batedor: vars [x0..x8, v]; max v <=> min -v
    # -sum_i x_i M(i, j) + v <= 0   para toda escolha j do goleiro
    c_bat = np.zeros(n + 1)
    c_bat[-1] = -1.0
    A_ub_bat = np.hstack([-M.T, np.ones((n, 1))])
    b_ub_bat = np.zeros(n)
    res_bat = linprog(c_bat, A_ub=A_ub_bat, b_ub=b_ub_bat, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res_bat.success:
        raise RuntimeError(f"SciPy falhou no problema do batedor: {res_bat.message}")

    y_opt = res_gk.x[:n]
    w_opt = float(res_gk.x[-1])
    x_opt = res_bat.x[:n]
    v_opt = float(res_bat.x[-1])

    if abs(w_opt - (1.0 - v_opt)) > 1e-6:
        raise RuntimeError(f"Teorema minimax violado: w={w_opt} vs 1-v={1.0 - v_opt}")

    return {"y": y_opt, "x": x_opt, "w": w_opt, "v": v_opt}


def build_data_payload(csv_path: Path) -> dict[str, Any]:
    """Treina o modelo na visão do batedor (focado na decisão do goleiro) e monta o payload JSON."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    df["y"] = df["gol"].astype(int)
    df["fora"] = df["resultado"].isin(["Fora", "Fora (torto)", "Trave"]).astype(int)
    df["nao_gol"] = (1 - df["y"]).astype(int)
    df["zona_bat"] = df["lado_batedor"] + "|" + df["altura"]
    df["pe_pt"] = df["pe_chute"].map(PE_PT_MAP).fillna(df["pe_chute"])
    df["tec_gk_pt"] = df["goleiro_tecnica"].map(TECNICA_PT_MAP).fillna("Sem registro")
    df["data_br"] = pd.to_datetime(df["data"]).dt.strftime("%d/%m/%Y")

    # 1. Regressão logística regularizada com 5-fold CV estratificada
    feat_cols = ["zona_bat", "competicao_pt", "situacao", "batedor", "goleiro"]
    X = pd.get_dummies(df[feat_cols], prefix=["zona", "comp", "tipo", "batedor", "goleiro"], prefix_sep="=")
    y = df["y"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_c = None
    best_ll = float("inf")
    best_preds = None
    for C in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]:
        preds = cross_val_predict(
            LogisticRegression(C=C, max_iter=1000),
            X,
            y,
            cv=cv,
            method="predict_proba",
        )[:, 1]
        ll = float(log_loss(y, preds))
        if ll < best_ll:
            best_ll = ll
            best_c = C
            best_preds = preds

    taxa_gol = float(df["y"].mean())
    p_ingenuo = np.full_like(y, taxa_gol, dtype=float)
    metricas = {
        "n": int(len(df)),
        "taxa_gol": round(taxa_gol, 4),
        "taxa_evitar_gol": round(1.0 - taxa_gol, 4),
        "taxa_defesa": round(float(df["defendido"].mean()), 4),
        "C": best_c,
        "logloss_modelo": round(float(log_loss(y, best_preds)), 4),
        "logloss_ingenuo": round(float(log_loss(y, p_ingenuo)), 4),
        "brier_modelo": round(float(brier_score_loss(y, best_preds)), 4),
        "brier_ingenuo": round(float(brier_score_loss(y, p_ingenuo)), 4),
        "auc": round(float(roc_auc_score(y, best_preds)), 3),
    }

    modelo = LogisticRegression(C=best_c, max_iter=1000).fit(X, y)
    intercept = float(modelo.intercept_[0])
    coef = {col: round(float(val), 5) for col, val in zip(X.columns, modelo.coef_[0])}

    # 2. Taxas suavizadas por zona (visão do batedor)
    fora_zona: dict[str, float] = {}
    fracao_fora: dict[str, float] = {}
    for l, a in ZONAS:
        z_key = f"{l}|{a}"
        sub_side = df[df["lado_batedor"] == l]
        sub_zone = df[df["zona_bat"] == z_key]
        taxa_fora_lado = float(sub_side["fora"].mean())
        taxa_ng_lado = float(sub_side["nao_gol"].mean())
        f_suav = (float(sub_zone["fora"].sum()) + 10.0 * taxa_fora_lado) / (len(sub_zone) + 10.0)
        ng_suav = (float(sub_zone["nao_gol"].sum()) + 10.0 * taxa_ng_lado) / (len(sub_zone) + 10.0)
        fora_zona[z_key] = float(f_suav)
        fracao_fora[z_key] = float(min(1.0, f_suav / max(ng_suav, 1e-6)))

    # 3. Distribuições empíricas por zona (geral e por pé dominante, na visão do batedor)
    def zone_dist(sub: pd.DataFrame) -> list[float]:
        n_sub = len(sub)
        if n_sub == 0:
            return [round(1.0 / 9.0, 6)] * 9
        counts = sub["zona_bat"].value_counts()
        return [round(float(counts.get(f"{l}|{a}", 0) / n_sub), 6) for l, a in ZONAS]

    dist_geral = zone_dist(df)
    dist_pe = {
        pe: zone_dist(df[df["pe_pt"] == pe])
        for pe in ["Destro (pé direito)", "Canhoto (pé esquerdo)"]
    }

    # 4. Montar matriz média e validar PL (SciPy primal/dual vs. Simplex JS)
    pi_vec = np.array([FREQ_LADO[l] * FREQ_ALTURA[a] for l, a in ZONAS], dtype=float)
    M_avg = np.zeros((9, 9), dtype=float)
    for i, z_bat in enumerate(ZONAS):
        z_key = f"{z_bat[0]}|{z_bat[1]}"
        p = 1.0 / (1.0 + np.exp(-(intercept + coef.get(f"zona={z_key}", 0.0))))
        f = (1.0 - p) * fracao_fora[z_key]
        cob = sum(pi_vec[j] * alcance(z_bat, z_gk) for j, z_gk in enumerate(ZONAS))
        si = max(0.0, min(1.0, (1.0 - p / (1.0 - f)) / cob))
        for j, z_gk in enumerate(ZONAS):
            M_avg[i, j] = (1.0 - f) * (1.0 - si * alcance(z_bat, z_gk))

    lp_scipy = solve_lp_scipy(M_avg)
    lp_simplex = simplex_primal_simplex(M_avg)

    max_diff_y = float(np.max(np.abs(lp_scipy["y"] - lp_simplex["y"])) * 100.0)
    max_diff_x = float(np.max(np.abs(lp_scipy["x"] - lp_simplex["x"])) * 100.0)
    diff_w = abs(lp_scipy["w"] - lp_simplex["w"]) * 100.0
    print(f"Validação 5-fold CV (C={best_c}): {metricas}")
    print(f"SciPy vs Simplex -> max diff y={max_diff_y:.5f} pp, x={max_diff_x:.5f} pp, w={diff_w:.5f} pp")
    if max(max_diff_y, max_diff_x, diff_w) >= 0.01:
        raise RuntimeError("Diferença entre SciPy e Simplex excedeu 0,01 pp!")

    # 5. Listas auxiliares e histórico para o HTML
    batedores = []
    for nome, grp in df.groupby("batedor"):
        pe_mode = grp["pe_pt"].mode()
        batedores.append(
            {
                "nome": str(nome),
                "n": int(len(grp)),
                "pe": str(pe_mode.iloc[0]) if len(pe_mode) else "Destro (pé direito)",
            }
        )
    batedores.sort(key=lambda r: r["nome"])

    goleiros = [
        {"nome": str(nome), "n": int(len(grp))}
        for nome, grp in df.groupby("goleiro")
    ]
    goleiros.sort(key=lambda r: r["nome"])

    comps = [
        {"nome": str(nome), "n": int(len(grp))}
        for nome, grp in df.groupby("competicao_pt")
    ]
    comps.sort(key=lambda r: r["nome"])

    tipos = [
        {"nome": str(nome), "n": int(len(grp))}
        for nome, grp in df.groupby("situacao")
    ]
    tipos.sort(key=lambda r: r["nome"])

    hist = []
    for _, row in df.iterrows():
        hist.append(
            {
                "Batedor": str(row["batedor"]),
                "Pe": str(row["pe_pt"]),
                "Goleiro": str(row["goleiro"]),
                "Competição": str(row["competicao_pt"]),
                "Tipo": str(row["situacao"]),
                "Lado (visão do goleiro)": str(row["lado_goleiro"]),
                "Lado (visão do batedor)": str(row["lado_batedor"]),
                "Altura": str(row["altura"]),
                "Resultado": str(row["resultado"]),
                "Mandante": str(row["time_casa"]),
                "Visitante": str(row["time_fora"]),
                "Técnica do goleiro": str(row["tec_gk_pt"]),
                "Data": str(row["data_br"]),
            }
        )

    return {
        "intercept": intercept,
        "coef": coef,
        "batedores": batedores,
        "goleiros": goleiros,
        "comps": comps,
        "tipos": tipos,
        "lados": LADOS,
        "alturas": ALTURAS_TOP_DOWN,
        "metricas": metricas,
        "fora_zona": fora_zona,
        "fracao_fora": fracao_fora,
        "dist_geral": dist_geral,
        "dist_pe": dist_pe,
        "freq_lado": FREQ_LADO,
        "freq_altura": FREQ_ALTURA,
        "alc_lado": {str(k): v for k, v in ALC_LADO.items()},
        "alc_altura": {str(k): v for k, v in ALC_ALTURA.items()},
        "eq_py": {
            "goleiro": [round(float(v), 4) for v in lp_scipy["y"]],
            "batedor": [round(float(v), 4) for v in lp_scipy["x"]],
            "valor_gol": round(lp_scipy["v"], 4),
            "valor_evitar": round(lp_scipy["w"], 4),
        },
        "hist": hist,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Simulador de Pênaltis para Goleiros — Pesquisa Operacional</title>
<style>
:root{
  --bg:#f4f7f5;--card:#ffffff;--ink:#13201b;--mut:#53635c;--line:#dce4df;
  --acc:#005a3c;--acc-soft:#e6f2ec;--good:#198754;--good-soft:#eaf7f0;
  --bad:#c0392b;--bad-soft:#fdecea;--warn:#b7791f;--warn-soft:#fef6e7;
  --net:#edf2ef;--code-bg:#0f1722;--ufabc-gold:#ffd300
}
@media (prefers-color-scheme:dark){
  :root{
    --bg:#0c1411;--card:#131f1a;--ink:#e8f0ec;--mut:#95a89f;--line:#25362f;
    --acc:#3db87f;--acc-soft:#142d22;--good:#4cc282;--good-soft:#152c22;
    --bad:#ff7a6b;--bad-soft:#351b1b;--warn:#f6ad55;--warn-soft:#342714;
    --net:#192621;--code-bg:#090e15;--ufabc-gold:#f4ca38
  }
}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;font-size:15px;background:var(--bg);color:var(--ink);line-height:1.5}
body::before{content:'';display:block;height:4px;background:linear-gradient(90deg,#005a3c 0%,#005a3c 82%,var(--ufabc-gold) 82%,var(--ufabc-gold) 100%)}
header{padding:16px 18px 8px;max-width:1080px;margin:auto;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.hdr-txt{flex:1;min-width:240px}
.ufabc-brand{display:flex;align-items:center;gap:10px;padding:4px 8px;border-radius:10px}
@media (prefers-color-scheme:dark){.ufabc-brand{background:rgba(255,255,255,.92)}}
.ufabc-logo{height:52px;width:auto;display:block}
h1{font-size:1.45rem;margin:0 0 3px;letter-spacing:-.01em}
.sub{color:var(--mut);font-size:.9rem;margin:0}
nav{display:flex;gap:7px;max-width:1080px;margin:8px auto 0;padding:0 18px;overflow-x:auto}
nav button{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:9px 15px;border-radius:999px;font-size:.9rem;font-weight:500;cursor:pointer;white-space:nowrap;transition:all .15s}
nav button:hover{border-color:var(--acc)}
nav button.on{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
main{max-width:1080px;margin:auto;padding:14px 18px 44px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:14px}
.card h2{font-size:1.12rem;margin:0 0 8px;letter-spacing:-.01em}
.card h3{font-size:.98rem;margin:12px 0 6px}
.stage-head{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}
.stage-title{font-size:1.25rem;font-weight:800;margin:0 0 4px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
@media (max-width:860px){.kpi-grid{grid-template-columns:repeat(2,1fr)}.grid3{grid-template-columns:1fr}}
@media (max-width:640px){.grid2,.kpi-grid{grid-template-columns:1fr}}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;display:flex;flex-direction:column}
.kpi .kval{font-size:1.75rem;font-weight:800;line-height:1.1;color:var(--acc);margin:4px 0}
.kpi .klbl{font-size:.82rem;color:var(--mut);font-weight:600}
.kpi .ksub{font-size:.8rem;color:var(--mut);margin-top:4px;margin-bottom:8px}
.kpi .krel{margin-top:auto;padding-top:7px;border-top:1px dashed var(--line);font-size:.8rem;color:var(--ink)}
.kpi .krel b{color:var(--acc)}
.box{padding:14px;border-radius:12px;border:1px solid var(--line);background:var(--bg)}
.box h3{margin:0 0 6px;font-size:.96rem}
.box p{margin:0;font-size:.9rem}
.box-good{border-left:4px solid var(--good);background:var(--good-soft)}
.box-warn{border-left:4px solid var(--warn);background:var(--warn-soft)}
.box-bad{border-left:4px solid var(--bad);background:var(--bad-soft)}
.box-acc{border-left:4px solid var(--acc);background:var(--acc-soft)}
/* fluxo 3 passos */
.flow3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media (max-width:820px){.flow3{grid-template-columns:1fr}}
.step-card{padding:14px;border-radius:12px;border:1px solid var(--line);background:var(--bg)}
.step-num{display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;border-radius:999px;background:var(--acc);color:#fff;font-size:.82rem;font-weight:700;margin-right:6px}
/* cartoes de formula + legenda de variaveis */
.formula-card{border:1px solid var(--line);border-radius:12px;padding:15px;margin-bottom:12px;background:var(--bg)}
.formula-q{font-weight:700;font-size:.96rem;margin:0 0 8px}
.eq{background:var(--card);border-left:4px solid var(--acc);border-radius:8px;padding:10px 14px;margin:0 0 10px;font-family:"Cambria Math",Georgia,serif;font-size:1.03rem;overflow-x:auto;line-height:1.6}
.var-table{width:100%;border-collapse:collapse;font-size:.86rem;background:var(--card);border-radius:8px;overflow:hidden}
.var-table th,.var-table td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.var-table th{color:var(--mut);font-size:.78rem;text-transform:uppercase;letter-spacing:.03em;background:var(--net)}
.var-table tr:last-child td{border-bottom:none}
.vbadge{display:inline-block;padding:2px 8px;border-radius:6px;background:var(--acc-soft);color:var(--acc);font-family:ui-monospace,Menlo,Consolas,monospace;font-weight:700;font-size:.84rem;white-space:nowrap}
/* barra de filtros unificada */
.controls-bar{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;align-items:end}
@media (max-width:920px){.controls-bar{grid-template-columns:repeat(2,1fr)}}
@media (max-width:540px){.controls-bar{grid-template-columns:1fr}}
label{display:block;font-size:.78rem;color:var(--mut);font-weight:600;margin-bottom:4px}
select{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:9px;background:var(--bg);color:var(--ink);font-size:.9rem}
/* sub-abas dentro da Etapa 3 */
.subnav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.chip{padding:8px 14px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--ink);font-size:.86rem;font-weight:600;cursor:pointer}
.chip:hover{border-color:var(--acc)}
.chip.on{background:var(--acc);border-color:var(--acc);color:#fff}
/* split layout para caber sem rolagem */
.split-goal{display:grid;grid-template-columns:minmax(290px,460px) 1fr;gap:18px;align-items:start}
@media (max-width:820px){.split-goal{grid-template-columns:1fr}}
/* gol */
.gbox{display:grid;grid-template-columns:46px 1fr;gap:4px;width:100%;max-width:460px}
.gcols{display:grid;grid-template-columns:repeat(3,1fr);font-size:.76rem;color:var(--mut);text-align:center;font-weight:700}
.grows{display:grid;grid-template-rows:repeat(3,1fr);font-size:.76rem;color:var(--mut);font-weight:700;text-align:right;padding-right:4px}
.grows span{display:flex;align-items:center;justify-content:flex-end}
.goal{border:6px solid var(--ink);border-bottom:none;border-radius:5px 5px 0 0;display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(3,1fr);aspect-ratio:2.65/1;background:repeating-linear-gradient(45deg,var(--net),var(--net) 6px,transparent 6px,transparent 12px)}
.z{border:1px dashed rgba(255,255,255,.55);display:flex;flex-direction:column;align-items:center;justify-content:center;font-weight:800;font-size:.98rem;color:#fff;cursor:pointer;text-align:center;padding:2px;transition:transform .08s}
.z:hover{filter:brightness(1.06)}
.z small{font-weight:500;font-size:.64rem;opacity:.95;line-height:1.15}
.z.sel{outline:3px solid #1a56bd;outline-offset:-3px}
.z.off{background:transparent!important;color:var(--mut);font-weight:500}
.ground{height:6px;background:var(--good);opacity:.55;border-radius:3px}
.legend-bar{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:.76rem;color:var(--mut);max-width:460px}
.legend-grad{flex:1;height:8px;border-radius:999px;background:linear-gradient(90deg,hsla(8,68%,42%,.9),hsla(65,68%,42%,.9),hsla(133,68%,42%,.9))}
.big{font-size:2.45rem;font-weight:800;line-height:1.05}
.mut{color:var(--mut);font-size:.86rem}
.pill{display:inline-block;padding:4px 10px;border-radius:999px;background:var(--net);font-size:.82rem;margin:2px 4px 2px 0}
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left}
th{color:var(--mut);font-weight:600}
table.mtx td,table.mtx th{text-align:center}
table.mtx th:first-child{text-align:left}
.bar{height:22px;border-radius:6px;background:var(--acc);color:#fff;font-size:.76rem;font-weight:600;display:flex;align-items:center;padding-left:8px;min-width:36px}
.barrow{display:grid;grid-template-columns:110px 1fr;gap:8px;align-items:center;margin:6px 0;font-size:.86rem}
.hidden{display:none}
.res-Gol{color:var(--bad);font-weight:600}.res-x{color:var(--good);font-weight:600}
.scroll{overflow-x:auto}
.result{margin-top:12px;padding:14px;border-radius:12px;background:var(--net)}
.result p{margin:8px 0 0}
.scen{background:var(--acc-soft);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:.88rem;margin-bottom:12px}
a.lnk{color:var(--acc);cursor:pointer;text-decoration:underline}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.86em;background:var(--net);padding:1px 6px;border-radius:5px}
summary{cursor:pointer;font-weight:600;color:var(--acc);padding:4px 0}
ul.clean{margin:6px 0 0;padding-left:18px}
ul.clean li{margin:6px 0;font-size:.9rem}
ul.refs li{margin:6px 0;font-size:.84rem;color:var(--mut)}
.stage-footer{display:flex;justify-content:flex-end;align-items:center;gap:10px;flex-wrap:wrap;margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
/* aba jogo de penaltis */
.play-controls{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;align-items:end}
@media (max-width:920px){.play-controls{grid-template-columns:repeat(2,1fr)}}
@media (max-width:540px){.play-controls{grid-template-columns:1fr}}
.play-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.score-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}
@media (max-width:600px){.score-grid{grid-template-columns:repeat(2,1fr)}}
.score-box{padding:10px;border-radius:10px;border:1px solid var(--line);background:var(--bg);text-align:center}
.score-box .num{font-size:1.45rem;font-weight:800;line-height:1.15}
.check-inline{display:flex;align-items:center;gap:6px;margin-top:8px;font-size:.82rem;color:var(--mut);cursor:pointer;user-select:none}
.check-inline input{width:auto;margin:0;accent-color:var(--acc)}
.z.res-ok{box-shadow:inset 0 0 0 4px #198754;filter:brightness(1.08)}
.z.res-miss{box-shadow:inset 0 0 0 4px var(--ufabc-gold)}
.z.res-gol{box-shadow:inset 0 0 0 4px #c0392b}
.z.anim{transform:scale(1.04);filter:brightness(1.12)}
</style>
</head>
<body>
<header>
  <div class="hdr-txt">
    <h1>🧤 Simulador de Pênaltis para Goleiros</h1>
    <p class="sub">Pesquisa Operacional Aplicada · Engenharia de Gestão · UFABC · StatsBomb Open Data (628 pênaltis)</p>
  </div>
  <div class="ufabc-brand" title="Universidade Federal do ABC">
    <img class="ufabc-logo" src="data:image/svg+xml;base64,__UFABC_LOGO_B64__" alt="Logo oficial UFABC">
  </div>
</header>
<nav>
  <button data-t="e1" class="on">1. Cenário e Problema</button>
  <button data-t="e2">2. O Modelo</button>
  <button data-t="e3">3. Simulador e Resultados</button>
  <button data-t="e4">4. Análise Crítica</button>
  <button data-t="e5">5. Aprendizados</button>
  <button data-t="play">🎮 Jogo de Pênaltis</button>
  <button data-t="hist">Base (628)</button>
</nav>
<main>

<!-- =================================================================== -->
<!-- ETAPA 1: CONTEXTUALIZAÇÃO, PROBLEMÁTICA E JUSTIFICATIVA             -->
<!-- =================================================================== -->
<section id="t-e1">
  <div class="card">
    <div class="stage-head">
      <div class="stage-title">Contextualização, Problemática e Escolha do Modelo</div>
    </div>
    <p class="mut" style="margin:0">Em uma cobrança de pênalti, o goleiro tem menos de meio segundo para agir e precisa decidir antes de ver a trajetória da bola. Nosso projeto transforma dados reais em apoio à decisão para <b>aumentar a previsibilidade do goleiro</b> na defesa.</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="klbl">Base Real (StatsBomb)</div>
      <div class="kval">628</div>
      <div class="ksub">pênaltis (2022–2026) · 408 batedores e 197 goleiros</div>
      <div class="krel"><b>No projeto:</b> estima as chances e calibra a matriz 9×9.</div>
    </div>
    <div class="kpi">
      <div class="klbl">Tempo de Voo da Bola</div>
      <div class="kval">~0,5 s</div>
      <div class="ksub">menos que o tempo de reagir + mergulhar</div>
      <div class="krel"><b>No projeto:</b> justifica Teoria dos Jogos (decisão simultânea).</div>
    </div>
    <div class="kpi">
      <div class="klbl">Viés de Ação na Prática</div>
      <div class="kval">85,3%</div>
      <div class="ksub">dos chutes no alvo: goleiro mergulha · só 14,7% fica em pé</div>
      <div class="krel"><b>No projeto:</b> evidencia o viés humano que a PL ajuda a corrigir.</div>
    </div>
    <div class="kpi">
      <div class="klbl">Tendência do Pé Dominante</div>
      <div class="kval">56% / 51%</div>
      <div class="ksub">destros à Esq. (56,2%) · canhotos à Dir. (51,1%)</div>
      <div class="krel"><b>No projeto:</b> alimenta a previsibilidade (<code>bᵢ</code>) na Melhor Resposta.</div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>A Problemática do Goleiro</h2>
      <ul class="clean">
        <li><b>Escolha às cegas:</b> quando o batedor parte para a bola, o goleiro já precisou se comprometer com um canto ou com o centro antes de ver a direção do chute.</li>
        <li><b>O perigo do vício:</b> pular sempre no canto favorito do adversário funciona só contra batedores distraídos — se ele perceber o padrão, inverte a cobrança.</li>
        <li><b>Viés psicológico (Bar-Eli et al., 2007):</b> na prática, goleiros mergulham em <b>85,3%</b> dos chutes no alvo e só ficam em pé em 14,7% porque tomar gol parado "parece pior" para a torcida.</li>
      </ul>
    </div>
    <div class="card">
      <h2>Objetivo e Valor da Solução</h2>
      <ul class="clean">
        <li><b>Foco no time que defende:</b> dar ao goleiro e à comissão técnica uma leitura objetiva antes da cobrança (com o gol na visão da TV: Esquerda e Direita do batedor).</li>
        <li><b>Dois modos complementares de decisão:</b><br>
          1) <b>Explorar previsibilidade:</b> aproveitar tendências do pé dominante (destros batem 56,2% à Esquerda; canhotos 51,1% à Direita) e do histórico individual.<br>
          2) <b>Proteção Minimax (PL):</b> quando o batedor varia, misturar os saltos para não deixar cantos abertos.</li>
      </ul>
    </div>
  </div>

  <div class="card">
    <h2>Por que Teoria dos Jogos + Programação Linear?</h2>
    <div class="grid3">
      <div class="box box-acc">
        <h3>1. Interesses Opostos (Soma Zero)</h3>
        <p>O que o goleiro ganha evitando o gol é exatamente o que o batedor perde (<code>Evitar + Gol = 100%</code>). Uma matriz 9×9 descreve os dois lados.</p>
      </div>
      <div class="box box-acc">
        <h3>2. Decisão Simultânea e Repetida</h3>
        <p>Otimização tradicional falha porque o batedor reage. Estudos clássicos (Chiappori et al., 2002; Palacios-Huerta, 2003) provam que profissionais jogam perto do equilíbrio.</p>
      </div>
      <div class="box box-acc">
        <h3>3. Solução Exata via PL</h3>
        <p>Pelo teorema minimax (von Neumann, 1928), todo jogo de soma zero tem equilíbrio ótimo calculável exatamente com <b>Programação Linear (Simplex)</b>.</p>
      </div>
    </div>
    <div class="stage-footer">
      <button class="chip" id="goE3now">Abrir Simulador agora</button>
      <button class="chip on" id="goE2">Ver O Modelo →</button>
    </div>
  </div>
</section>

<!-- =================================================================== -->
<!-- ETAPA 2: ESTRUTURA LÓGICA, VARIÁVEIS E VALIDAÇÃO MANUAL             -->
<!-- =================================================================== -->
<section id="t-e2" class="hidden">
  <div class="card">
    <div class="stage-head">
      <div class="stage-title">Estrutura Lógica e Matemática</div>
    </div>
    <div class="flow3">
      <div class="step-card">
        <div><span class="step-num">1</span><b>Dados e Padrão</b></div>
        <p class="mut" style="margin:4px 0 0">Estimamos chance de gol (<code>pᵢ</code>) e tendência do batedor (<code>bᵢ</code>) por pé e histórico.</p>
      </div>
      <div class="step-card">
        <div><span class="step-num">2</span><b>Matriz 9 × 9</b></div>
        <p class="mut" style="margin:4px 0 0">Calculamos <code>D(j, i)</code>: chance de evitar o gol para cada par goleiro × chute.</p>
      </div>
      <div class="step-card">
        <div><span class="step-num">3</span><b>Melhor Resposta × PL</b></div>
        <p class="mut" style="margin:4px 0 0">Comparamos explorar o padrão (<code>bᵢ</code>) contra o equilíbrio Minimax (<code>w</code>).</p>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Equações e Legenda das Variáveis</h2>
    <div class="formula-card">
      <div class="eq" style="margin-bottom:8px">
        <b>① Matriz evitar gol:</b> &nbsp; D(j, i) = 1 − (1 − fᵢ) × (1 − sᵢ × a(i, j))<br>
        <b>② Previsibilidade:</b> &nbsp; Chance esperada(j) = Σᵢ bᵢ × D(j, i)<br>
        <b>③ PL do Goleiro:</b> &nbsp; <b>Max</b> w &nbsp;|&nbsp; Σⱼ yⱼ × D(j, i) ≥ w &nbsp;(∀ i), &nbsp; Σⱼ yⱼ = 1, &nbsp; yⱼ ≥ 0
      </div>
      <table class="var-table">
        <tr><th>Símbolo</th><th>Significado simples</th><th>Referência / Exemplo</th></tr>
        <tr><td><span class="vbadge">i</span> / <span class="vbadge">j</span></td><td>Zona do chute (<code>i</code>) e zona defendida pelo goleiro (<code>j</code>), de 1 a 9.</td><td>Visão do batedor (ex.: <code>Baixo · Esquerda</code>)</td></tr>
        <tr><td><span class="vbadge">fᵢ</span></td><td>Chance da bola ir <b>fora ou na trave</b> na zona <code>i</code>.</td><td>Base real suavizada (~9,9% baixo esq.)</td></tr>
        <tr><td><span class="vbadge">a(i, j)</span></td><td><b>Alcance</b> do goleiro entre onde cobriu (<code>j</code>) e a bola (<code>i</code>).</td><td>100% exata · 50% alt. vizinha · 20% col. vizinha</td></tr>
        <tr><td><span class="vbadge">sᵢ</span></td><td>Eficiência de <b>defesa direta</b> na zona <code>i</code>.</td><td>Calibrada pela regressão logística L2 (<code>pᵢ</code>)</td></tr>
        <tr><td><span class="vbadge">bᵢ</span></td><td><b>Previsibilidade:</b> frequência esperada do chute em <code>i</code>.</td><td>Histórico suavizado pelo pé (destro: 56,2% Esq.)</td></tr>
        <tr><td><span class="vbadge">yⱼ</span> / <span class="vbadge">w</span></td><td>Peso ótimo do goleiro em <code>j</code> (<code>yⱼ</code>) e <b>piso garantido</b> (<code>w</code>).</td><td>Modelo 9×9 com a base completa (628): <code>w = 22,9%</code> (≠ 26,9% do exemplo 2×2)</td></tr>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Exemplo 2 × 2 à Mão e Validação</h2>
    <div class="grid2" style="align-items:center">
      <table class="mtx">
        <tr><th>Goleiro ↓ \ Batedor →</th><th>Chuta E</th><th>Chuta D</th></tr>
        <tr><th>Cobre E</th><td><b>45%</b></td><td><b>5%</b></td></tr>
        <tr><th>Cobre D</th><td><b>8%</b></td><td><b>50%</b></td></tr>
      </table>
      <div style="display:grid;gap:8px">
        <div class="box box-good">
          <h3>Batedor imprevisível → goleiro mistura (Minimax)</h3>
          <p>Goleiro cobre <code>51,2% E / 48,8% D</code> e garante <b>w = 26,9%</b> neste exemplo 2×2, faça o batedor o que fizer (vs. 5%–8% no pior caso de pular fixo).</p>
        </div>
        <div class="box box-warn">
          <h3>Batedor previsível (70% na E)</h3>
          <p>Cobrir <b>E</b> sobe para <b>33,0%</b> (<code>0,70×45% + 0,30×5%</code>).</p>
        </div>
      </div>
    </div>
    <details style="margin-top:8px">
      <summary>Ver conta algébrica e 3 testes manuais (Calculadora / Excel Solver)</summary>
      <div class="eq" style="margin-top:8px">
        Indiferença: <code>0,45q + 0,08(1−q) = 0,05q + 0,50(1−q)</code> → <code>0,82q = 0,42</code> → <b>q = 51,2% (E)</b>, <b>w = 26,9%</b>
      </div>
      <ul class="clean">
        <li><b>Calculadora:</b> multiplique uma linha da matriz 9×9 (seção 3 · Simulador) por <code>bᵢ</code> → bate com a estratégia A.</li>
        <li><b>Indiferença:</b> multiplique <code>y*</code> por qualquer coluna da matriz → todas dão <code>≥ w</code>.</li>
        <li><b>Excel Solver:</b> maximize <code>w</code> variando <code>y₁:y₉</code> e <code>w</code>, com <code>SOMA(y)=1</code>, <code>y≥0</code>, <code>SOMARPRODUTO(y;col_i)≥w</code> (LP Simplex).</li>
      </ul>
    </details>
    <div class="stage-footer">
      <button class="chip on" id="goE3">Abrir Simulador e Resultados →</button>
    </div>
  </div>
</section>

<!-- =================================================================== -->
<!-- ETAPA 3: IMPLEMENTAÇÃO, EXECUÇÃO E RESULTADOS PRÁTICOS              -->
<!-- =================================================================== -->
<section id="t-e3" class="hidden">
  <div class="card">
    <div class="stage-head" style="margin-bottom:8px">
      <div class="stage-title" style="margin-bottom:0">Simulador Interativo e Resultados na Prática</div>
      <span class="mut">Gol na visão do batedor (como na TV)</span>
    </div>
    <div class="controls-bar">
      <div><label>Batedor adversário</label><select id="sBat"></select></div>
      <div>
        <label>Pé dominante</label>
        <select id="sPe">
          <option value="">Qualquer pé</option>
          <option value="Destro (pé direito)">Destro (pé direito)</option>
          <option value="Canhoto (pé esquerdo)">Canhoto (pé esquerdo)</option>
        </select>
      </div>
      <div><label>Seu goleiro</label><select id="sGol"></select></div>
      <div><label>Competição</label><select id="sComp"></select></div>
      <div><label>Situação</label><select id="sTipo"></select></div>
    </div>
  </div>

  <div class="subnav">
    <button class="chip on" data-sub="prev">A. Previsibilidade (Melhor Resposta)</button>
    <button class="chip" data-sub="jogo">B. Teoria dos Jogos (Equilíbrio PL)</button>
    <button class="chip" data-sub="raiox">C. Raio-X Histórico (Dados Reais)</button>
  </div>

  <!-- SUB-ABA A: PREVISIBILIDADE -->
  <div id="sub-prev">
    <div class="card">
      <div class="split-goal">
        <div>
          <h2 style="margin-bottom:4px">Toque na zona para o goleiro defender</h2>
          <p class="mut" style="margin:0 0 10px">Número = <b>chance estimada de evitar o gol</b> considerando onde esse batedor costuma chutar.</p>
          <div id="goal1"></div>
          <div class="legend-bar">
            <span>Menor chance</span>
            <div class="legend-grad"></div>
            <span>Maior chance</span>
          </div>
        </div>
        <div>
          <div class="mut">Chance esperada de evitar o gol</div>
          <div class="big" id="pSel" style="color:var(--good)">–</div>
          <div id="zSel" class="mut" style="margin:6px 0 10px"></div>
          <div id="best" style="margin-bottom:10px"></div>
          <div class="box" id="prevInfo" style="margin-bottom:10px"></div>
          <div id="pHist" class="mut" style="margin-bottom:10px"></div>
          <button class="chip on" id="goSubJogo">Comparar estratégias na Teoria dos Jogos →</button>
        </div>
      </div>
    </div>
    <div class="card hidden" id="cardHist">
      <h2>Cobranças desse batedor na base (visão do batedor)</h2>
      <div class="scroll"><table id="tHistBat"></table></div>
    </div>
  </div>

  <!-- SUB-ABA B: TEORIA DOS JOGOS -->
  <div id="sub-jogo" class="hidden">
    <div class="scen" id="scen"></div>

    <div class="card">
      <h2>Comparação de Estratégias para o Goleiro</h2>
      <div id="cmp"></div>
    </div>

    <div class="card">
      <h2>Distribuição Ótima de Equilíbrio (Programação Linear)</h2>
      <p class="mut" style="margin-top:-2px">À esquerda: com que frequência o <b>goleiro</b> deve cobrir cada zona para não ser explorado. À direita: resposta ótima teórica do <b>batedor</b>.</p>
      <div class="grid2">
        <div><b>Seu goleiro: onde defender (y*)</b><div id="goalG" style="margin-top:6px"></div></div>
        <div><b>Batedor: onde ele chutaria no equilíbrio (x*)</b><div id="goalB" style="margin-top:6px"></div></div>
      </div>
    </div>

    <div class="card">
      <div class="split-goal">
        <div>
          <h2>E se o batedor chutar em…?</h2>
          <p class="mut" style="margin-top:-2px">Toque em uma zona para ver a chance do goleiro evitar o gol sabendo que você escolheu 🧤 na estratégia A.</p>
          <div id="goalK"></div>
          <div class="legend-bar">
            <span>Pior para goleiro</span>
            <div class="legend-grad"></div>
            <span>Melhor para goleiro</span>
          </div>
        </div>
        <div>
          <div class="result" id="kOut" style="margin-top:0"></div>
          <p style="margin-top:10px"><button class="chip" id="goSubPrev">← Voltar para escolher outro canto do goleiro</button></p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Matriz Completa 9 × 9 do Cenário (Conferência Manual / Excel)</h2>
      <details>
        <summary>Abrir matriz D(j, i) com tendência do batedor (bᵢ) e pesos da PL (y*)</summary>
        <div class="scroll" style="margin-top:10px" id="mtxWrap"></div>
      </details>
    </div>
  </div>

  <!-- SUB-ABA C: RAIO-X HISTÓRICO -->
  <div id="sub-raiox" class="hidden">
    <div class="grid2">
      <div class="card">
        <h2>A. Onde o batedor chuta</h2>
        <p class="mut" style="margin-top:-4px" id="tbN"></p>
        <div id="goalTB"></div>
        <div id="tbSide" style="margin-top:10px"></div>
      </div>
      <div class="card">
        <h2>B. Defesas do goleiro por zona</h2>
        <p class="mut" style="margin-top:-4px" id="tgN"></p>
        <div id="goalTG"></div>
        <div id="tgInfo" class="result"></div>
      </div>
    </div>
    <div class="card">
      <h2>C. Mapa de Oportunidade</h2>
      <p class="mut" style="margin-top:-4px">Chutes do batedor × taxa de defesa (verde = maior chance de pegar).</p>
      <div class="split-goal">
        <div>
          <div id="goalTX"></div>
          <div class="legend-bar">
            <span>Menor</span>
            <div class="legend-grad"></div>
            <span>Maior oportunidade</span>
          </div>
        </div>
        <div>
          <div class="result" id="txInfo" style="margin-top:0"></div>
          <div id="txH2H" style="margin-top:10px"></div>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="stage-footer" style="margin-top:0;padding-top:0;border-top:none">
      <button class="chip on" id="goE4">Ver Análise Crítica →</button>
    </div>
  </div>
</section>

<!-- =================================================================== -->
<!-- ETAPA 4: ANÁLISE CRÍTICA, DESAFIOS, PREMISSAS E LIMITAÇÕES          -->
<!-- =================================================================== -->
<section id="t-e4" class="hidden">
  <div class="grid2">
    <div class="card">
      <h2>Validação Estatística (5-fold CV)</h2>
      <div id="met"></div>
    </div>
    <div class="card">
      <h2>Consistência e Premissas da Matriz</h2>
      <ul class="clean" id="prem" style="margin-top:0"></ul>
    </div>
  </div>

  <div class="card">
    <h2>Desafios, Limitações e Impacto na Decisão</h2>
    <div class="grid2">
      <div class="box box-warn">
        <h3>1. Lado do goleiro ausente nos gols</h3>
        <p>A base registra mergulho vs. em pé, mas não o lado do pulo quando sai gol (π é premissa).</p>
      </div>
      <div class="box box-warn">
        <h3>2. Poucas cobranças por jogador</h3>
        <p>A maioria tem 1–2 chutes; suavizamos pelo pé dominante para evitar ruído.</p>
      </div>
      <div class="box box-warn">
        <h3>3. Viés nos chutes altos</h3>
        <p>Chutes altos são raros (90/628) e quase sem defesas, elevando o peso teórico deles.</p>
      </div>
      <div class="box box-warn">
        <h3>4. Leitura em campo fora da base</h3>
        <p>Paradinha, cavadinha e pressão não estão nos dados; o modelo apoia, não substitui o goleiro.</p>
      </div>
    </div>
    <div class="stage-footer">
      <button class="chip on" id="goE5">Ver Aprendizados →</button>
    </div>
  </div>
</section>

<!-- =================================================================== -->
<!-- ETAPA 5: APRENDIZADOS E COMPETÊNCIAS DO ENGENHEIRO DE GESTÃO        -->
<!-- =================================================================== -->
<section id="t-e5" class="hidden">
  <div class="card">
    <div class="stage-head">
      <div class="stage-title">Aprendizados para a Engenharia de Gestão</div>
    </div>
    <div class="grid2">
      <div class="box box-good">
        <h3>1. Decisão sob Concorrência</h3>
        <p>Quando há um oponente racional (mercado ou adversário), olhar só médias falha — Teoria dos Jogos modela a reação.</p>
      </div>
      <div class="box box-acc">
        <h3>2. Dados → Estatística → PO</h3>
        <p>Integramos coleta real (628 pênaltis), regressão logística e Programação Linear (Simplex) em uma ferramenta única.</p>
      </div>
      <div class="box box-warn">
        <h3>3. Vieses Comportamentais</h3>
        <p>O <i>Action Bias</i> afasta decisões reais do ótimo matemático; dados ajudam a equilibrar intuição e risco.</p>
      </div>
      <div class="box">
        <h3>4. Foco no Usuário Final</h3>
        <p>Traduzimos equações complexas para um painel visual simples, auditável manualmente e direto para o goleiro.</p>
      </div>
    </div>
    <details style="margin-top:12px">
      <summary>Ver referências bibliográficas (8)</summary>
      <ul class="refs" style="margin-top:6px">
        <li>BAR-ELI, M. et al. Action bias among elite soccer goalkeepers. <i>J. Economic Psychology</i>, 2007.</li>
        <li>CHIAPPORI, P.-A.; LEVITT, S.; GROSECLOSE, T. Testing mixed-strategy equilibria. <i>AER</i>, 2002.</li>
        <li>HILLIER, F. S.; LIEBERMAN, G. J. <i>Introdução à Pesquisa Operacional</i>. AMGH.</li>
        <li>NASH, J. Equilibrium points in n-person games. <i>PNAS</i>, 1950.</li>
        <li>PALACIOS-HUERTA, I. Professionals play minimax. <i>Review of Economic Studies</i>, 2003.</li>
        <li>STATSBOMB. <i>StatsBomb Open Data</i>. github.com/statsbomb/open-data.</li>
        <li>TAHA, H. A. <i>Pesquisa Operacional</i>. Pearson.</li>
        <li>VON NEUMANN, J. Zur Theorie der Gesellschaftsspiele. <i>Math. Annalen</i>, 1928.</li>
      </ul>
    </details>
    <div class="stage-footer">
      <button class="chip" id="goHist">Consultar Base Completa (628) →</button>
    </div>
  </div>
</section>

<!-- =================================================================== -->
<!-- JOGO DE PÊNALTIS: SIMULADOR ESTOCÁSTICO BASEADO NO HISTÓRICO        -->
<!-- =================================================================== -->
<section id="t-play" class="hidden">
  <div class="card">
    <div class="stage-head" style="margin-bottom:8px">
      <div class="stage-title" style="margin-bottom:0">🎮 Jogo de Pênaltis (Simulação Estocástica)</div>
      <span class="mut">Gol na visão do batedor · Sorteio pelas probabilidades da base</span>
    </div>
    <div class="play-controls">
      <div><label>Batedor adversário</label><select id="gBat"></select></div>
      <div>
        <label>Pé dominante</label>
        <select id="gPe">
          <option value="">Qualquer pé</option>
          <option value="Destro (pé direito)">Destro (pé direito)</option>
          <option value="Canhoto (pé esquerdo)">Canhoto (pé esquerdo)</option>
        </select>
      </div>
      <div><label>Seu goleiro</label><select id="gGol"></select></div>
      <div>
        <label>Algoritmo do batedor</label>
        <select id="gMode">
          <option value="suav">Base histórica suavizada (recomendado)</option>
          <option value="puro">Histórico puro da base</option>
        </select>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="split-goal">
      <div>
        <h2 style="margin-bottom:4px">Escolha onde defender e simule a cobrança</h2>
        <p class="mut" style="margin:0 0 10px">Cada zona mostra a <b>chance calculada de evitar o gol</b>. Clique no gol para posicionar o goleiro (<code>🧤</code>) e dispare o chute aleatório do batedor.</p>
        <div id="goalPlay"></div>
        <label class="check-inline"><input type="checkbox" id="gHints" checked> Mostrar probabilidades no gol</label>
        <div class="legend-bar">
          <span>Menor chance</span>
          <div class="legend-grad"></div>
          <span>Maior chance</span>
        </div>
        <div class="play-actions">
          <button class="chip on" id="btnKick">⚽ Cobrar Pênalti!</button>
          <button class="chip" id="btnKickLP" title="Sorteia sua defesa pela estratégia mista ótima do Simplex (PL)">🤖 Defender pela PL</button>
          <button class="chip" id="btnSim100" title="Simula 100 cobranças na zona selecionada">📊 Simular 100 chutes</button>
          <button class="chip" id="btnResetPlay">Reiniciar placar</button>
        </div>
      </div>
      <div>
        <div id="gOutcome" class="box" style="margin-bottom:10px"></div>
        <div id="gPrevInfo" class="box" style="margin-bottom:10px"></div>
        <div id="gScore"></div>
      </div>
    </div>
  </div>

  <div class="card hidden" id="gLogWrap">
    <h2>Histórico desta sessão (últimos 20 pênaltis)</h2>
    <div class="scroll"><table id="gLog"></table></div>
  </div>
</section>

<!-- =================================================================== -->
<!-- APOIO Q&A: BASE DE DADOS COMPLETA (628 PÊNALTIS)                    -->
<!-- =================================================================== -->
<section id="t-hist" class="hidden">
  <div class="card">
    <h2>Base Completa — 628 Pênaltis da StatsBomb (visão do batedor)</h2>
    <div class="grid3" style="margin-bottom:10px">
      <div><label>Competição</label><select id="fComp"></select></div>
      <div><label>Resultado</label><select id="fRes"></select></div>
      <div>
        <label>Pé do batedor</label>
        <select id="fPe">
          <option value="">Todos</option>
          <option value="Destro (pé direito)">Destro (pé direito)</option>
          <option value="Canhoto (pé esquerdo)">Canhoto (pé esquerdo)</option>
        </select>
      </div>
    </div>
    <div class="mut" id="fCount" style="margin-bottom:8px"></div>
    <div class="scroll"><table id="tAll"></table></div>
  </div>
</section>

</main>

<script>
const D=__DATA_JSON__;
const $=s=>document.querySelector(s);
const pct=x=>(100*x).toFixed(1).replace('.',',')+'%';
const sig=z=>1/(1+Math.exp(-z));
const L3=D.lados, ROWS=D.alturas;
const ZONAS=[];['Baixo','Meio','Alto'].forEach(a=>L3.forEach(l=>ZONAS.push([l,a])));
const zi=(l,a)=>ZONAS.findIndex(z=>z[0]===l&&z[1]===a);
const batMap=Object.fromEntries(D.batedores.map(b=>[b.nome,b]));

// ---------- navegação principal e sub-abas
function tab(t){
  document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x.dataset.t===t));
  ['e1','e2','e3','e4','e5','play','hist'].forEach(k=>$('#t-'+k).classList.toggle('hidden',k!==t));
  window.scrollTo(0,0);
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.t));

function subtab(sub){
  document.querySelectorAll('.subnav button').forEach(x=>x.classList.toggle('on',x.dataset.sub===sub));
  ['prev','jogo','raiox'].forEach(k=>$('#sub-'+k).classList.toggle('hidden',k!==sub));
}
document.querySelectorAll('.subnav button').forEach(b=>b.onclick=()=>subtab(b.dataset.sub));

// ---------- gol reutilizável (na visão do batedor, como na TV)
function drawGoal(el,cells,onClick,selKey){
  let h='<div class="gbox"><div></div><div class="gcols"><span>Esquerda</span><span>Centro</span><span>Direita</span></div>';
  h+='<div class="grows"><span>Alto</span><span>Meio</span><span>Baixo</span></div><div><div class="goal">';
  ROWS.forEach(a=>L3.forEach(l=>{const c=cells(l,a);const k=l+'|'+a;
    h+=`<div class="z${c.off?' off':''}${selKey===k?' sel':''}${c.cls?' '+c.cls:''}" data-k="${k}" style="background:${c.bg||'transparent'}">${c.txt}${c.sub?`<small>${c.sub}</small>`:''}</div>`;}));
  h+='</div><div class="ground"></div></div></div>';
  $(el).innerHTML=h;
  if(onClick) $(el).querySelectorAll('.z').forEach(d=>d.onclick=()=>onClick(...d.dataset.k.split('|')));
}
function colorSave(p,minV=0.05,maxV=0.55){
  const t=Math.max(0,Math.min(1,(p-minV)/(maxV-minV)));
  return `hsla(${8+t*125},68%,42%,.88)`;
}

// ---------- seletores do cenário
function fill(sel,items,todos){
  sel.innerHTML=(todos?`<option value="">${todos}</option>`:'')+items.map(i=>`<option value="${i.nome}">${i.nome} (${i.n})</option>`).join('');
}
fill($('#sBat'),[...D.batedores].sort((a,b)=>b.n-a.n||a.nome.localeCompare(b.nome)),'Batedor médio');
fill($('#sGol'),[...D.goleiros].sort((a,b)=>b.n-a.n||a.nome.localeCompare(b.nome)),'Goleiro médio');
fill($('#gBat'),[...D.batedores].sort((a,b)=>b.n-a.n||a.nome.localeCompare(b.nome)),'Batedor médio');
fill($('#gGol'),[...D.goleiros].sort((a,b)=>b.n-a.n||a.nome.localeCompare(b.nome)),'Goleiro médio');
fill($('#sComp'),D.comps,'Todas as competições');
fill($('#sTipo'),D.tipos,'Qualquer situação');

const S=()=>({bat:$('#sBat').value,pe:$('#sPe').value,gol:$('#sGol').value,comp:$('#sComp').value,tipo:$('#sTipo').value});

function probGol(s,l,a){
  const c=D.coef;
  let z=D.intercept+(c['zona='+l+'|'+a]||0);
  if(s.comp)z+=c['comp='+s.comp]||0;
  if(s.tipo)z+=c['tipo='+s.tipo]||0;
  if(s.bat)z+=c['batedor='+s.bat]||0;
  if(s.gol)z+=c['goleiro='+s.gol]||0;
  return sig(z);
}

// ---------- matriz do jogo e perfil esperado do batedor (visão do batedor)
const H={Baixo:0,Meio:1,Alto:2}, LI={Esquerda:0,Centro:1,Direita:2};
const PI=ZONAS.map(([l,a])=>D.freq_lado[l]*D.freq_altura[a]);
const alc=(c,g)=>D.alc_lado[Math.abs(LI[c[0]]-LI[g[0]])]*D.alc_altura[Math.abs(H[c[1]]-H[g[1]])];
const GK_ACTION=(l,a)=>({Esquerda:'cobre ',Centro:'',Direita:'cobre '}[l])+(l==='Centro'?{Baixo:'o centro embaixo',Meio:'o centro em pé',Alto:'o centro no alto'}[a]:'o canto '+{Baixo:'baixo',Meio:'a meia altura',Alto:'alto'}[a]+(l==='Esquerda'?' à esquerda do gol':' à direita do gol'));
const KICK_DESC=(l,a)=>`${a} · ${l}`;

let M=[],DMAT=[],F_Z=[],S_Z=[],EQ=null,selGK=['Esquerda','Baixo'],kSel=null;

function buildModel(s){
  const sc=computeScenario(s);
  M=sc.M;DMAT=sc.DMAT;F_Z=sc.F_Z;S_Z=sc.S_Z;
}

function expectedKickerDist(s){
  const basePe=s.pe && D.dist_pe[s.pe] ? D.dist_pe[s.pe] : D.dist_geral;
  if(!s.bat) return {vec:basePe,nHist:0,rawCounts:Array(9).fill(0)};
  const rows=D.hist.filter(r=>r.Batedor===s.bat);
  const rawCounts=Array(9).fill(0);
  rows.forEach(r=>{const idx=zi(r['Lado (visão do batedor)'],r.Altura);if(idx>=0)rawCounts[idx]++;});
  const k=5, n=rows.length;
  const vec=ZONAS.map((_,i)=>(rawCounts[i]+k*basePe[i])/(n+k));
  return {vec,nHist:n,rawCounts};
}

function computeScenario(s){
  const lM=[],lFZ=[],lSZ=[];
  ZONAS.forEach(z=>{
    const p=probGol(s,z[0],z[1]);
    const f=(1-p)*D.fracao_fora[z[0]+'|'+z[1]];
    const cob=ZONAS.reduce((acc,g,j)=>acc+PI[j]*alc(z,g),0);
    const si=Math.max(0,Math.min(1,(1-p/(1-f))/cob));
    lFZ.push(f);lSZ.push(si);
    lM.push(ZONAS.map(g=>(1-f)*(1-si*alc(z,g))));
  });
  const lDMAT=ZONAS.map((_,j)=>ZONAS.map((__,i)=>1-lM[i][j]));
  return {M:lM,DMAT:lDMAT,F_Z:lFZ,S_Z:lSZ,EQ:simplex(lM)};
}

function simplex(A){
  const m=A.length,n=A[0].length,T=A.map((r,i)=>[...r,...Array.from({length:m},(_,k)=>k===i?1:0),1]);
  const obj=[...Array(n).fill(-1),...Array(m).fill(0),0];const basis=Array.from({length:m},(_,i)=>n+i);
  for(let it=0;it<1000;it++){
    let c=-1;for(let j=0;j<n+m;j++)if(obj[j]<-1e-12){c=j;break;}
    if(c<0)break;
    let r=-1,best=Infinity;for(let i=0;i<m;i++)if(T[i][c]>1e-12){const q=T[i][n+m]/T[i][c];if(q<best-1e-12||(Math.abs(q-best)<=1e-12&&basis[i]<basis[r])){best=q;r=i;}}
    const pv=T[r][c];T[r]=T[r].map(v=>v/pv);
    for(let i=0;i<m;i++)if(i!==r&&Math.abs(T[i][c])>1e-15){const f=T[i][c];T[i]=T[i].map((v,j)=>v-f*T[r][j]);}
    const f=obj[c];for(let j=0;j<=n+m;j++)obj[j]-=f*T[r][j];basis[r]=c;
  }
  const v=1/obj[n+m],q=Array(n).fill(0);basis.forEach((b,i)=>{if(b<n)q[b]=T[i][n+m];});
  return {v,w:1-v,y:q.map(x=>x*v),x:Array.from({length:m},(_,i)=>obj[n+i]*v)};
}

// ---------- ETAPA 3 · RENDERIZAÇÃO UNIFICADA
function render1(){
  const s=S();
  buildModel(s);
  const kd=expectedKickerDist(s), b=kd.vec;
  const sideSum=L3.map(l=>ZONAS.reduce((acc,z,i)=>acc+(z[0]===l?b[i]:0),0));
  const bestSideIdx=sideSum.indexOf(Math.max(...sideSum));

  // Previsibilidade
  const peInfo=s.pe||'Qualquer pé (média geral)';
  let prevTxt='';
  if(s.bat){
    prevTxt=`<p style="margin:0"><b>${s.bat}</b> (${peInfo}) · <b>${kd.nHist} cobrança(s)</b> na base. Histórico suavizado pelo padrão de batedores do mesmo pé.</p>`;
  } else {
    prevTxt=`<p style="margin:0"><b>${peInfo}:</b> ${s.pe==='Destro (pé direito)'?'destros batem mais à <b>Esquerda do gol (56,2%)</b>.':s.pe==='Canhoto (pé esquerdo)'?'canhotos batem mais à <b>Direita do gol (51,1%)</b>.':'média geral de todos os 628 pênaltis.'}</p>`;
  }
  prevTxt+=`<div style="margin-top:8px">`+
    L3.map((l,i)=>`<span class="pill">${l}: <b>${pct(sideSum[i])}</b></span>`).join('')+
    `</div><p class="mut" style="margin:6px 0 0">Canto mais provável do chute: <b>${L3[bestSideIdx]} (${pct(sideSum[bestSideIdx])})</b>.</p>`;
  $('#prevInfo').innerHTML=prevTxt;

  const evitar=[], defesa=[];
  let foraEsp=0;
  ZONAS.forEach((_,i)=>{foraEsp+=b[i]*F_Z[i];});
  ZONAS.forEach((g,j)=>{
    evitar.push(ZONAS.reduce((acc,_,i)=>acc+b[i]*DMAT[j][i],0));
    defesa.push(ZONAS.reduce((acc,c,i)=>acc+b[i]*(1-F_Z[i])*S_Z[i]*alc(c,g),0));
  });

  const minEv=Math.min(...evitar), maxEv=Math.max(...evitar);
  const jBest=evitar.indexOf(maxEv), jSel=zi(selGK[0],selGK[1]);

  drawGoal('#goal1',(l,a)=>{
    const j=zi(l,a), ev=evitar[j];
    return {txt:pct(ev),sub:j===jBest?'melhor resposta':'',bg:colorSave(ev,Math.max(0.05,minEv-0.03),Math.min(0.65,maxEv+0.03))};
  },(l,a)=>{selGK=[l,a];kSel=null;render1();},selGK.join('|'));

  $('#pSel').textContent=pct(evitar[jSel]);
  $('#zSel').innerHTML=`Zona defendida: <b>${selGK[1]} · ${selGK[0]}</b><br>Defesa direta: <b>${pct(defesa[jSel])}</b> + Fora/trave: <b>${pct(foraEsp)}</b> · Chance de gol: <b>${pct(1-evitar[jSel])}</b>`;
  $('#best').innerHTML=`<span class="pill" style="background:var(--good-soft);color:var(--good);font-weight:700">Melhor resposta: ${ZONAS[jBest][1]} · ${ZONAS[jBest][0]} (${pct(evitar[jBest])})</span>`;

  const h=D.hist.filter(r=>!s.bat||r.Batedor===s.bat), evCount=h.filter(r=>r.Resultado!=='Gol').length;
  $('#pHist').textContent=s.bat
    ? `Histórico real do batedor: não fez gol em ${evCount} de ${h.length} cobrança(s) (${pct(evCount/(h.length||1))}).`
    : `Média histórica da base: gol evitado em ${pct(D.metricas.taxa_evitar_gol)} dos ${D.metricas.n} pênaltis.`;

  $('#cardHist').classList.toggle('hidden',!s.bat);
  if(s.bat)$('#tHistBat').innerHTML=tbl(h);
  render2(evitar,jBest,kd);
  render3();
}

function tbl(rows){
  return '<tr><th>Data</th><th>Jogo</th><th>Goleiro</th><th>Pé</th><th>Zona (visão batedor)</th><th>Resultado</th></tr>'+
    rows.map(r=>`<tr><td>${r.Data}</td><td>${r.Mandante} x ${r.Visitante}<br><span class="mut">${r['Competição']}</span></td><td>${r.Goleiro}</td><td>${r.Pe.split(' ')[0]}</td><td>${r.Altura} · ${r['Lado (visão do batedor)']}</td><td class="${r.Resultado==='Gol'?'res-Gol':'res-x'}">${r.Resultado}</td></tr>`).join('');
}

function render2(evitar,jBest,kd){
  const s=S();
  EQ=simplex(M);
  const jSel=zi(selGK[0],selGK[1]), rowGK=DMAT[jSel];
  $('#scen').innerHTML=`<b>Cenário ativo:</b> ${s.bat||'Batedor médio'} (${s.pe||'qualquer pé'}) × ${s.gol||'Goleiro médio'} · ${s.comp||'todas as competições'} · ${s.tipo||'qualquer situação'} · <b>Zona fixa: 🧤 ${selGK[1]} · ${selGK[0]}</b>`;

  const worstSel=Math.min(...rowGK), worstBest=Math.min(...DMAT[jBest]), ySel=EQ.y[jSel];
  const centroTot=EQ.y[zi('Centro','Baixo')]+EQ.y[zi('Centro','Meio')]+EQ.y[zi('Centro','Alto')];
  $('#cmp').innerHTML=`<div class="grid3">
    <div class="box box-bad"><div class="mut">1. Pular fixo em ${selGK[1]} · ${selGK[0]}</div><div class="big" style="color:var(--bad)">${pct(worstSel)}</div><div class="mut">pior caso se o batedor perceber</div></div>
    <div class="box box-warn"><div class="mut">2. Explorar padrão (${ZONAS[jBest][1]} · ${ZONAS[jBest][0]})</div><div class="big" style="color:var(--warn)">${pct(evitar[jBest])}</div><div class="mut">esperado contra histórico (pior caso: ${pct(worstBest)})</div></div>
    <div class="box box-good"><div class="mut">3. Equilíbrio Minimax (PL)</div><div class="big" style="color:var(--good)">${pct(EQ.w)}</div><div class="mut"><b>garantido</b>, chute o batedor onde chutar</div></div>
  </div>
  <p style="margin:10px 0 0">${ySel>0.0005?`A zona escolhida entra no equilíbrio ótimo em <b>${pct(ySel)}</b> das vezes.`:`O equilíbrio <b>nunca</b> escolhe sua zona fixa atual porque ela deixa cantos vulneráveis.`} <span class="mut">Nota: a PL recomenda ficar no Centro em <b>${pct(centroTot)}</b> das cobranças, enquanto goleiros reais mergulham em 85,3% dos chutes no alvo (viés de ação).</span></p>`;

  drawGoal('#goalG',(l,a)=>{
    const j=zi(l,a), y=EQ.y[j];
    return y>0.0005
      ? {txt:pct(y),sub:j===jSel?'🧤 sua escolha':'',bg:`rgba(25,135,84,${0.35+0.65*Math.min(1,y*3)})`}
      : {txt:j===jSel?'🧤':'—',off:true};
  });
  drawGoal('#goalB',(l,a)=>{
    const i=zi(l,a), x=EQ.x[i];
    return x>0.0005
      ? {txt:pct(x),bg:`rgba(192,57,43,${0.35+0.65*Math.min(1,x*3)})`}
      : {txt:'—',off:true};
  });

  const iw=rowGK.indexOf(Math.min(...rowGK)), ib=rowGK.indexOf(Math.max(...rowGK));
  if(kSel===null)kSel=iw;
  drawGoal('#goalK',(l,a)=>{
    const i=zi(l,a), ev=rowGK[i];
    return {txt:pct(ev),sub:(i===jSel?'🧤 sua zona':'')+(i===iw?(i===jSel?' · ':'')+'pior caso':''),bg:colorSave(ev,0.05,0.65)};
  },(l,a)=>{kSel=zi(l,a);render1();},ZONAS[kSel].join('|'));

  $('#kOut').innerHTML=`<div class="mut">Se o goleiro ${GK_ACTION(...selGK)} e o batedor chutar em <b>${KICK_DESC(...ZONAS[kSel])}</b></div>
   <div class="big">${pct(rowGK[kSel])}</div>
   <p>de chance de <b>evitar o gol</b> (chance de gol do batedor: <b>${pct(1-rowGK[kSel])}</b>).</p>
   <p>• <b>Melhor caso:</b> ${KICK_DESC(...ZONAS[ib])} → <b>${pct(rowGK[ib])}</b><br>
   • <b>Pior caso:</b> ${KICK_DESC(...ZONAS[iw])} → <b>${pct(rowGK[iw])}</b><br>
   • <b>Média com padrão do batedor:</b> <b>${pct(evitar[jSel])}</b> (igual à estratégia A).</p>`;

  const bVec=kd.vec;
  let mh='<table class="mtx"><thead><tr><th>Goleiro ↓ \\ Batedor →</th>';
  ZONAS.forEach(([l,a])=>{mh+=`<th>${a}<br>${l.slice(0,3)}</th>`;});
  mh+='<th>Peso PL (y*)</th><th>Média c/ padrão</th><th>Pior caso</th></tr></thead><tbody>';
  mh+='<tr><th>Tendência batedor (bᵢ)</th>'+bVec.map(v=>`<td><b>${pct(v)}</b></td>`).join('')+'<td>100%</td><td>—</td><td>—</td></tr>';
  ZONAS.forEach(([l,a],j)=>{
    mh+=`<tr><th>${a} · ${l}${j===jSel?' 🧤':''}</th>`+
      DMAT[j].map(v=>`<td>${pct(v)}</td>`).join('')+
      `<td><b>${pct(EQ.y[j])}</b></td><td>${pct(evitar[j])}</td><td>${pct(Math.min(...DMAT[j]))}</td></tr>`;
  });
  mh+='</tbody></table>';
  $('#mtxWrap').innerHTML=mh;
}

const isSave=r=>r.Resultado.startsWith('Defendido');
const zkBat=r=>r['Lado (visão do batedor)']+'|'+r.Altura;
function cnt(rows){
  const c={};
  ZONAS.forEach(([l,a])=>c[l+'|'+a]={n:0,g:0,d:0});
  rows.forEach(r=>{const z=c[zkBat(r)];if(z){z.n++;if(r.Resultado==='Gol')z.g++;if(isSave(r))z.d++;}});
  return c;
}

function render3(){
  const s=S(), bat=s.bat, pe=s.pe, gol=s.gol, comp=s.comp;
  const base=D.hist.filter(r=>!comp||r['Competição']===comp);
  const RB=base.filter(r=>(!bat||r.Batedor===bat)&&(!pe||r.Pe===pe));
  const RG=base.filter(r=>!gol||r.Goleiro===gol);
  const cB=cnt(RB), cG=cnt(RG), cL=cnt(base), nB=RB.length, nG=RG.length, nL=base.length;

  const labelB=bat||(pe?`Batedores (${pe})`:'Todos os batedores');
  $('#tbN').textContent=nB?`${labelB}: ${nB} cobrança(s) na base. % de chutes em cada zona.`:'Sem cobranças com esse filtro.';
  drawGoal('#goalTB',(l,a)=>{
    const z=cB[l+'|'+a], sh=nB?z.n/nB:0;
    return z.n?{txt:pct(sh),sub:`${z.n-z.g} sem gol / ${z.n}`,bg:`rgba(26,86,189,${0.25+0.75*Math.min(1,sh*2.5)})`}:{txt:'—',off:true};
  });
  const side=L3.map(l=>RB.filter(r=>r['Lado (visão do batedor)']===l).length/(nB||1));
  const alt=['Alto','Meio','Baixo'].map(a=>RB.filter(r=>r.Altura===a).length/(nB||1));
  const ps=side.indexOf(Math.max(...side));
  $('#tbSide').innerHTML=nB
    ? L3.map((l,i)=>`<div class="barrow"><span>${l}</span><div class="bar" style="width:${Math.max(8,side[i]*100)}%">${pct(side[i])}</div></div>`).join('')+
      `<p class="mut">Lado mais visado: <b>${L3[ps]}</b> · Alturas: ${['Alto','Meio','Baixo'].map((a,i)=>a.toLowerCase()+' '+pct(alt[i])).join(', ')}.${nB<5?' ⚠️ Poucos dados: amostra pequena.':''}</p>`
    : '';

  const sv=RG.filter(isSave).length;
  const onT=RG.filter(r=>r['Técnica do goleiro']!=='Sem registro');
  const dv=onT.filter(r=>r['Técnica do goleiro']==='Mergulhou').length;
  const lgSave=base.filter(isSave).length/(nL||1);
  $('#tgN').textContent=nG?`${gol||'Todos os goleiros'}: ${nG} pênalti(s). Defesas / chutes recebidos.`:'Sem cobranças com esse filtro.';
  drawGoal('#goalTG',(l,a)=>{
    const z=cG[l+'|'+a];
    if(!z.n)return{txt:'—',off:true};
    const r=z.d/z.n;
    return{txt:`${z.d}/${z.n}`,sub:`defendeu ${pct(r)}`,bg:colorSave(r,0,0.4)};
  });
  const sideSv=L3.map(l=>{const rr=RG.filter(r=>r['Lado (visão do batedor)']===l);return[rr.filter(isSave).length,rr.length];});
  $('#tgInfo').innerHTML=nG
    ? `<p style="margin:0">Defendeu <b>${sv} de ${nG}</b> (${pct(sv/nG)}) · Média: ${pct(lgSave)}. Mergulhou em <b>${pct(dv/(onT.length||1))}</b> e ficou em pé em ${pct(1-dv/(onT.length||1))}.</p>
       <p>Defesas por lado: ${L3.map((l,i)=>`${l.toLowerCase()} ${sideSv[i][0]}/${sideSv[i][1]}`).join(' · ')}.</p>
       <p class="mut">⚠️ A base não registra para onde o goleiro pulou quando sai gol; por isso só há certeza do lado nas defesas.</p>`
    : '';

  const kB=3, kG=5;
  const share=ZONAS.map(([l,a])=>{const k=l+'|'+a;return(cB[k].n+kB*cL[k].n/(nL||1))/(nB+kB);});
  const srate=ZONAS.map(([l,a])=>{const k=l+'|'+a,lr=cL[k].n?cL[k].d/cL[k].n:lgSave;return(cG[k].d+kG*lr)/(cG[k].n+kG);});
  const opp=share.map((sh,i)=>sh*srate[i]), tot=opp.reduce((a,b)=>a+b,0), mx=Math.max(...opp);
  drawGoal('#goalTX',(l,a)=>{
    const i=zi(l,a);
    return{txt:`${pct(share[i])}`,sub:`pega ${pct(srate[i])}`,bg:colorSave(opp[i],0,mx||0.1)};
  });
  const sideShare=L3.map(l=>ZONAS.reduce((acc,z,i)=>acc+(z[0]===l?share[i]:0),0));
  const sideRate=L3.map(l=>{const w=ZONAS.map((z,i)=>z[0]===l?share[i]:0),sw=w.reduce((a,b)=>a+b,0);return w.reduce((acc,x,i)=>acc+x*srate[i],0)/(sw||1);});
  const pl=sideShare.indexOf(Math.max(...sideShare)), iz=opp.indexOf(mx);
  $('#txInfo').innerHTML=`<div class="mut">Chance histórica estimada de defesa direta</div><div class="big">${pct(tot)}</div>
   <p>Média do recorte: ${pct(lgSave)}. ${tot>lgSave*1.1?'Confronto <b>favorável ao goleiro</b>.':tot<lgSave*0.9?'Confronto <b>favorável ao batedor</b>.':'Confronto <b>equilibrado</b>.'}</p>
   <p>• Tendência principal: <b>${L3[pl]} do gol</b> (${pct(sideShare[pl])}), onde o goleiro pega ${pct(sideRate[pl])}.<br>
   • Melhor zona de oportunidade: <b>${ZONAS[iz][1]} · ${ZONAS[iz][0]}</b>.</p>`;

  const h2h=base.filter(r=>bat&&gol&&r.Batedor===bat&&r.Goleiro===gol);
  $('#txH2H').innerHTML=(bat&&gol)?(h2h.length?`<h3 style="margin-top:6px">Confrontos diretos na base</h3><div class="scroll"><table>${tbl(h2h)}</table></div>`:'<p class="mut">Esses dois nunca se enfrentaram num pênalti da base.</p>'):'';
}

$('#sBat').onchange=()=>{
  const bat=$('#sBat').value;
  if(bat && batMap[bat]) $('#sPe').value=batMap[bat].pe;
  else $('#sPe').value='';
  kSel=null;
  render1();
};
['#sPe','#sGol','#sComp','#sTipo'].forEach(x=>$(x).onchange=()=>{kSel=null;render1();});

// ---------- ETAPA 4 · MÉTRICAS E PREMISSAS
const m=D.metricas;
$('#met').innerHTML=`<table><tr><th>Métrica</th><th>Modelo</th><th>Base (${pct(m.taxa_gol)})</th></tr>
<tr><td>Log-loss (menor = melhor)</td><td><b>${m.logloss_modelo}</b></td><td>${m.logloss_ingenuo}</td></tr>
<tr><td>Brier score (menor = melhor)</td><td><b>${m.brier_modelo}</b></td><td>${m.brier_ingenuo}</td></tr>
<tr><td>AUC (0,5 = aleatório)</td><td><b>${m.auc}</b></td><td>0,5</td></tr></table>
<p class="mut" style="margin:8px 0 0">${m.n} pênaltis (C = ${m.C}): supera a média sem decorar jogadores raros.</p>`;
$('#prem').innerHTML=`
<li><b>Paridade da PL:</b> SciPy × Simplex diferem em &lt; 0,01 p.p.; no cenário médio garante <b>${pct(D.eq_py.valor_evitar)}</b> de evitar gol (base: ${pct(D.metricas.taxa_evitar_gol)}).</li>
<li><b>Goleiro base (π):</b> lado ${L3.map(l=>l.toLowerCase()+' '+pct(D.freq_lado[l])).join(', ')} · altura ${['Baixo','Meio','Alto'].map(a=>a.toLowerCase()+' '+pct(D.freq_altura[a])).join(', ')}.</li>
<li><b>Alcance a(i,j):</b> 100% exata · 50% alt. vizinha · 15% alt. oposta · 20% col. vizinha · 0% outro lado.</li>
<li><b>Suavização e visão:</b> erros suavizados por lado (peso 10); todas as zonas na visão do batedor.</li>`;

// ---------- BASE COMPLETA (628)
fill($('#fComp'),D.comps,'Todas');
$('#fRes').innerHTML='<option value="">Todos</option>'+[...new Set(D.hist.map(r=>r.Resultado))].map(r=>`<option>${r}</option>`).join('');
function renderAll(){
  const c=$('#fComp').value,r=$('#fRes').value,pe=$('#fPe').value;
  const rows=D.hist.filter(x=>(!c||x['Competição']===c)&&(!r||x.Resultado===r)&&(!pe||x.Pe===pe));
  $('#fCount').textContent=rows.length+' cobrança(s)'+(rows.length>300?' (mostrando as 300 primeiras; use os filtros)':'');
  $('#tAll').innerHTML='<tr><th>Batedor</th><th>Pé</th><th>Data</th><th>Jogo</th><th>Goleiro</th><th>Zona (visão batedor)</th><th>Resultado</th></tr>'+
   rows.slice(0,300).map(x=>`<tr><td>${x.Batedor}</td><td>${x.Pe.split(' ')[0]}</td><td>${x.Data}</td><td>${x.Mandante} x ${x.Visitante}<br><span class="mut">${x['Competição']}</span></td><td>${x.Goleiro}</td><td>${x.Altura} · ${x['Lado (visão do batedor)']}</td><td class="${x.Resultado==='Gol'?'res-Gol':'res-x'}">${x.Resultado}</td></tr>`).join('');
}
$('#fComp').onchange=$('#fRes').onchange=$('#fPe').onchange=renderAll;renderAll();

// ---------- BOTÕES DE FLUXO DA APRESENTAÇÃO
$('#goE2').onclick=()=>tab('e2');
$('#goE3now').onclick=()=>tab('e3');
$('#goE3').onclick=()=>tab('e3');
$('#goE4').onclick=()=>tab('e4');
$('#goE5').onclick=()=>tab('e5');
$('#goHist').onclick=()=>tab('hist');
$('#goSubJogo').onclick=()=>subtab('jogo');
$('#goSubPrev').onclick=()=>subtab('prev');

// ---------- ABA JOGO DE PÊNALTIS (SIMULAÇÃO ESTOCÁSTICA)
const G=()=>({bat:$('#gBat').value,pe:$('#gPe').value,gol:$('#gGol').value,comp:'',tipo:'',mode:$('#gMode').value});
const playState={selGK:['Esquerda','Baixo'],animating:false,lastRes:null,stats:{total:0,def:0,fora:0,gol:0,expSum:0},log:[]};

function getGameKickerDist(gs){
  const basePe=gs.pe && D.dist_pe[gs.pe] ? D.dist_pe[gs.pe] : D.dist_geral;
  const rows=gs.bat
    ? D.hist.filter(r=>r.Batedor===gs.bat)
    : D.hist.filter(r=>!gs.pe||r.Pe===gs.pe);
  const rawCounts=Array(9).fill(0);
  rows.forEach(r=>{const idx=zi(r['Lado (visão do batedor)'],r.Altura);if(idx>=0)rawCounts[idx]++;});
  const nHist=rows.length;
  if(gs.mode==='puro'){
    if(nHist>0) return {vec:rawCounts.map(c=>c/nHist),nHist,rawCounts,fallback:false};
    return {vec:[...basePe],nHist,rawCounts,fallback:true};
  }
  const k=5;
  const vec=gs.bat
    ? rawCounts.map((c,i)=>(c+k*basePe[i])/(nHist+k))
    : [...basePe];
  return {vec,nHist,rawCounts,fallback:false};
}

function sampleCat(probs,rng=Math.random){
  const tot=probs.reduce((a,b)=>a+b,0);
  if(tot<=0)return 0;
  const u=rng()*tot;
  let acc=0,lastPos=0;
  for(let i=0;i<probs.length;i++){
    if(probs[i]>0)lastPos=i;
    acc+=probs[i];
    if(u<acc)return i;
  }
  return lastPos;
}

function simulateOnePenalty(jGK,sc,distVec,rng=Math.random){
  const iKick=sampleCat(distVec,rng);
  const pFora=sc.F_Z[iKick];
  const pDef=(1-pFora)*sc.S_Z[iKick]*alc(ZONAS[iKick],ZONAS[jGK]);
  const pGol=sc.M[iKick][jGK];
  const u=rng();
  let outcome,evitou=true;
  if(u<pDef) outcome='Defesa';
  else if(u<pDef+pFora) outcome='Fora / Trave';
  else { outcome='Gol'; evitou=false; }
  return {iKick,jGK,pKick:distVec[iKick],pFora,pDef,pGol,outcome,evitou};
}

function renderPlay(){
  const gs=G();
  const sc=computeScenario(gs);
  const kd=getGameKickerDist(gs), b=kd.vec;
  const evitar=[], defesa=[];
  let foraEsp=0;
  ZONAS.forEach((_,i)=>{foraEsp+=b[i]*sc.F_Z[i];});
  ZONAS.forEach((g,j)=>{
    evitar.push(ZONAS.reduce((acc,_,i)=>acc+b[i]*sc.DMAT[j][i],0));
    defesa.push(ZONAS.reduce((acc,c,i)=>acc+b[i]*(1-sc.F_Z[i])*sc.S_Z[i]*alc(c,g),0));
  });
  const minEv=Math.min(...evitar), maxEv=Math.max(...evitar);
  const jBest=evitar.indexOf(maxEv), jSel=zi(playState.selGK[0],playState.selGK[1]);
  const showHints=$('#gHints').checked;
  const lr=playState.lastRes;
  const lastSingle=(lr && !lr.batch) ? lr : null;

  drawGoal('#goalPlay',(l,a)=>{
    const j=zi(l,a), ev=evitar[j];
    const isGK=(j===jSel), isBall=(lastSingle && lastSingle.iKick===j);
    const marks=(isGK?'🧤':'')+(isBall?'⚽':'');
    let cls='';
    if(isBall) cls=lastSingle.outcome==='Defesa'?'res-ok':lastSingle.outcome==='Fora / Trave'?'res-miss':'res-gol';
    if(playState.animating && isGK) cls+=(cls?' ':'')+'anim';
    if(showHints){
      return {
        txt:marks?`${marks} ${pct(ev)}`:pct(ev),
        sub:isBall?lastSingle.outcome:(j===jBest?'melhor resposta':''),
        bg:colorSave(ev,Math.max(0.05,minEv-0.03),Math.min(0.65,maxEv+0.03)),
        cls
      };
    }
    const bg=isBall
      ? (lastSingle.outcome==='Gol'?'rgba(192,57,43,.85)':lastSingle.outcome==='Fora / Trave'?'rgba(217,119,6,.85)':'rgba(25,135,84,.85)')
      : (isGK?'rgba(0,90,60,.82)':'rgba(15,23,42,.22)');
    return {
      txt:marks||(isGK?'🧤':'·'),
      sub:isBall?lastSingle.outcome:(isGK?'Sua defesa':''),
      bg,
      cls
    };
  },(l,a)=>{
    if(playState.animating)return;
    playState.selGK=[l,a];
    playState.lastRes=null;
    renderPlay();
  },playState.selGK.join('|'));

  const outEl=$('#gOutcome');
  if(playState.animating){
    outEl.className='box box-warn';
    outEl.innerHTML=`<h3 style="margin-bottom:4px">⏳ Cobrança em andamento...</h3><p class="mut">O batedor está finalizando de acordo com sua distribuição histórica (🧤 <b>${playState.selGK[1]} · ${playState.selGK[0]}</b>).</p>`;
  } else if(!lr){
    outEl.className='box box-acc';
    outEl.innerHTML=`<h3 style="margin-bottom:4px">Pronto para cobrar</h3>
      <p style="margin:0">Defesa escolhida: <b>🧤 ${playState.selGK[1]} · ${playState.selGK[0]}</b> · Chance esperada de evitar gol: <b>${pct(evitar[jSel])}</b> <span class="mut">(defesa ${pct(defesa[jSel])} + fora/trave ${pct(foraEsp)})</span>.</p>
      <p class="mut" style="margin:6px 0 0">Clique em <b>⚽ Cobrar Pênalti!</b> para o batedor sortear uma direção na base histórica, ou use <b>🤖 Defender pela PL</b> para sortear pelo equilíbrio Minimax (${pct(sc.EQ.w)}).</p>`;
  } else if(lr.batch){
    const bt=lr.batch;
    outEl.className='box box-acc';
    outEl.innerHTML=`<h3 style="margin-bottom:4px">📊 Simulação de ${bt.n} cobranças concluída</h3>
      <p style="margin:0">Defesa fixa em <b>🧤 ${ZONAS[lr.jGK][1]} · ${ZONAS[lr.jGK][0]}</b>: <b>${bt.def}</b> defesas + <b>${bt.fora}</b> fora/trave = <b>${pct(bt.evitRate)}</b> de gols evitados <span class="mut">(esperado teórico nesta zona: <b>${pct(evitar[lr.jGK])}</b>)</span>.</p>`;
  } else {
    const cls=lr.outcome==='Defesa'?'box box-good':lr.outcome==='Fora / Trave'?'box box-warn':'box box-bad';
    const title=lr.outcome==='Defesa'?'🧤 DEFESA DO GOLEIRO!':lr.outcome==='Fora / Trave'?'🟡 CHUTE PARA FORA / NA TRAVE!':'⚽ GOL DO BATEDOR!';
    outEl.className=cls;
    outEl.innerHTML=`<h3 style="margin-bottom:4px">${title}</h3>
      <p style="margin:0"><b>Sua defesa:</b> 🧤 ${ZONAS[lr.jGK][1]} · ${ZONAS[lr.jGK][0]}${lr.lpUsed?' <i>(sorteada pela PL Minimax)</i>':''}<br>
      <b>Chute do batedor:</b> ⚽ ${ZONAS[lr.iKick][1]} · ${ZONAS[lr.iKick][0]} <span class="mut">(sorteado com p = <b>${pct(lr.pKick)}</b>)</span><br>
      <span class="mut">Probabilidades do duelo: defesa ${pct(lr.pDef)} · fora/trave ${pct(lr.pFora)} · gol ${pct(lr.pGol)}</span></p>`;
  }

  const sideSum=L3.map(l=>ZONAS.reduce((acc,z,i)=>acc+(z[0]===l?b[i]:0),0));
  const bestSideIdx=sideSum.indexOf(Math.max(...sideSum));
  const peInfo=gs.pe||'Qualquer pé (média geral)';
  const modeTxt=gs.mode==='puro'
    ? (kd.fallback?'Histórico puro sem amostras → fallback para média do pé.':'Histórico puro da base (frequências empíricas exatas).')
    : 'Base histórica suavizada (prior do pé k = 5).';
  let pt=gs.bat
    ? `<p style="margin:0"><b>${gs.bat}</b> (${peInfo}) · <b>${kd.nHist} cobrança(s)</b> na base. <span class="mut">${modeTxt}</span></p>`
    : `<p style="margin:0"><b>${peInfo}</b> · <b>${kd.nHist} cobrança(s)</b> consideradas. <span class="mut">${modeTxt}</span></p>`;
  pt+=`<div style="margin-top:8px">`+
    L3.map((l,i)=>`<span class="pill">${l}: <b>${pct(sideSum[i])}</b></span>`).join('')+
    `</div><p class="mut" style="margin:6px 0 0">Tendência do sorteio: <b>${L3[bestSideIdx]} (${pct(sideSum[bestSideIdx])})</b>.</p>`;
  $('#gPrevInfo').innerHTML=pt;

  const st=playState.stats, evTot=st.def+st.fora;
  $('#gScore').innerHTML=`<div class="score-grid">
    <div class="score-box"><div class="mut">Cobranças</div><div class="num">${st.total}</div></div>
    <div class="score-box"><div class="mut">Defesas</div><div class="num" style="color:var(--good)">${st.def}</div></div>
    <div class="score-box"><div class="mut">Fora / Trave</div><div class="num" style="color:var(--warn)">${st.fora}</div></div>
    <div class="score-box"><div class="mut">Gols</div><div class="num" style="color:var(--bad)">${st.gol}</div></div>
  </div>
  <p class="mut" style="margin:8px 0 0">${st.total
    ? `Taxa real de gols evitados: <b>${pct(evTot/st.total)}</b> · Esperado teórico médio das suas escolhas: <b>${pct(st.expSum/st.total)}</b> · Garantia PL Minimax: <b>${pct(sc.EQ.w)}</b>.`
    : `Nenhuma cobrança simulada nesta sessão · Garantia PL Minimax deste confronto: <b>${pct(sc.EQ.w)}</b>.`}</p>`;

  const logWrap=$('#gLogWrap');
  logWrap.classList.toggle('hidden',playState.log.length===0);
  if(playState.log.length){
    $('#gLog').innerHTML='<tr><th>#</th><th>Batedor</th><th>Sua defesa (🧤)</th><th>Chute sorteado (⚽)</th><th>Prob. zona</th><th>Desfecho</th></tr>'+
      playState.log.map(r=>`<tr><td>${r.n}</td><td>${r.bat}</td><td>${r.gk}</td><td>${r.kick}</td><td>${pct(r.pKick)}</td><td class="${r.outcome==='Gol'?'res-Gol':'res-x'}">${r.outcome}</td></tr>`).join('');
  }
}

function recordKick(gs,res,lpUsed){
  const sc=computeScenario(gs), kd=getGameKickerDist(gs);
  const expJ=ZONAS.reduce((acc,_,i)=>acc+kd.vec[i]*sc.DMAT[res.jGK][i],0);
  playState.stats.total++;
  if(res.outcome==='Defesa') playState.stats.def++;
  else if(res.outcome==='Fora / Trave') playState.stats.fora++;
  else playState.stats.gol++;
  playState.stats.expSum+=expJ;
  playState.log.unshift({
    n:playState.stats.total,
    bat:(gs.bat||'Batedor médio')+(lpUsed?' (PL)':''),
    gk:`${ZONAS[res.jGK][1]} · ${ZONAS[res.jGK][0]}`,
    kick:`${ZONAS[res.iKick][1]} · ${ZONAS[res.iKick][0]}`,
    pKick:res.pKick,
    outcome:res.outcome
  });
  if(playState.log.length>20) playState.log.length=20;
}

function runSingleKick(useLP){
  if(playState.animating)return;
  const gs=G(), sc=computeScenario(gs), kd=getGameKickerDist(gs);
  let jGK=zi(playState.selGK[0],playState.selGK[1]);
  if(useLP){
    jGK=sampleCat(sc.EQ.y);
    playState.selGK=[...ZONAS[jGK]];
  }
  playState.animating=true;
  renderPlay();
  setTimeout(()=>{
    const res=simulateOnePenalty(jGK,sc,kd.vec);
    recordKick(gs,res,useLP);
    playState.lastRes={...res,lpUsed:useLP,batch:null};
    playState.animating=false;
    renderPlay();
  },220);
}

$('#btnKick').onclick=()=>runSingleKick(false);
$('#btnKickLP').onclick=()=>runSingleKick(true);
$('#btnSim100').onclick=()=>{
  if(playState.animating)return;
  const gs=G(), sc=computeScenario(gs), kd=getGameKickerDist(gs);
  const jGK=zi(playState.selGK[0],playState.selGK[1]);
  let def=0,fora=0,gol=0,last=null;
  for(let k=0;k<100;k++){
    const res=simulateOnePenalty(jGK,sc,kd.vec);
    recordKick(gs,res,false);
    if(res.outcome==='Defesa')def++;
    else if(res.outcome==='Fora / Trave')fora++;
    else gol++;
    last=res;
  }
  playState.lastRes={...last,jGK,lpUsed:false,batch:{n:100,def,fora,gol,evitRate:(def+fora)/100}};
  renderPlay();
};
$('#btnResetPlay').onclick=()=>{
  if(playState.animating)return;
  playState.lastRes=null;
  playState.stats={total:0,def:0,fora:0,gol:0,expSum:0};
  playState.log=[];
  renderPlay();
};
$('#gBat').onchange=()=>{
  const bat=$('#gBat').value;
  if(bat && batMap[bat]) $('#gPe').value=batMap[bat].pe;
  else $('#gPe').value='';
  playState.lastRes=null;
  renderPlay();
};
['#gPe','#gGol','#gMode'].forEach(x=>$(x).onchange=()=>{playState.lastRes=null;renderPlay();});
$('#gHints').onchange=renderPlay;

renderPlay();
render1();
</script>
</body>
</html>
"""


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    csv_path = repo_root / "data" / "penaltis_statsbomb_2022_2026.csv"
    logo_path = repo_root / "assets" / "logo_ufabc.svg"
    out_html = repo_root / "index.html"

    logo_b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    payload = build_data_payload(csv_path)
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = (
        HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
        .replace("__UFABC_LOGO_B64__", logo_b64)
    )

    out_html.write_text(html, encoding="utf-8")
    print(f"Simulador gerado com sucesso em: {out_html} ({out_html.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
