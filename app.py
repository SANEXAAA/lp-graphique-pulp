import itertools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pulp
import streamlit as st

st.set_page_config(page_title="LP Studio · PuLP + méthode graphique", page_icon="📐", layout="wide")
TOL = 1e-7
MAX_VARS = 30

VIOLET, CYAN, PINK, LIME, AMBER = "#8B5CF6", "#22D3EE", "#F472B6", "#A3E635", "#FBBF24"
LINE_COLORS = [VIOLET, PINK, AMBER, LIME, "#60A5FA", "#FB7185", "#34D399", "#C084FC"]
SYM_LATEX = {"<=": r"\leq", ">=": r"\geq", "=": "="}

# ---------- Style ----------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 2rem; max-width: 1300px; }}
.hero {{ font-size: 2.4rem; font-weight: 800; letter-spacing: -0.02em;
  background: linear-gradient(90deg, {CYAN}, {VIOLET} 55%, {PINK});
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.sub {{ color: #94A3B8; margin-bottom: 1.2rem; }}
.card {{ background: linear-gradient(145deg, rgba(139,92,246,.14), rgba(34,211,238,.06));
  border: 1px solid rgba(255,255,255,.08); border-radius: 18px; padding: 16px 18px; }}
.card .lab {{ color: #94A3B8; font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; }}
.card .val {{ font-size: 1.8rem; font-weight: 800; color: #F8FAFC; }}
.card.glow {{ box-shadow: 0 0 28px rgba(139,92,246,.35); border-color: rgba(139,92,246,.55); }}
</style>
""",
    unsafe_allow_html=True,
)


def carte(label, valeur, glow=False):
    return f'<div class="card {"glow" if glow else ""}"><div class="lab">{label}</div><div class="val">{valeur}</div></div>'


# ---------- Gestion des tableaux selon n ----------
def noms_x(n):
    return [f"x{i}" for i in range(1, n + 1)]


def ajuster(df, n, extra):
    """Adapte un tableau au nombre de variables n en gardant les valeurs déjà saisies."""
    out = pd.DataFrame(index=df.index)
    for c in noms_x(n):
        out[c] = df[c] if c in df.columns else 0.0
    for c in extra:
        out[c] = df[c]
    return out


DEF_OBJ = pd.DataFrame({"x1": [3.0], "x2": [2.0]})
DEF_CONS = pd.DataFrame(
    {"x1": [1.0, 1.0, 1.0], "x2": [1.0, 3.0, 0.0], "sens": ["<=", "<=", "<="], "b": [4.0, 6.0, 3.0]}
)

ss = st.session_state
if "n" not in ss:
    ss.n, ss.ver = 2, 0
    ss.base_obj, ss.base_cons = DEF_OBJ.copy(), DEF_CONS.copy()
    ss.last_obj, ss.last_cons = DEF_OBJ.copy(), DEF_CONS.copy()

# ---------- En-tête & barre latérale ----------
st.markdown('<div class="hero">LP Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub">Programmation linéaire à n variables · résolution PuLP · méthode graphique interactive (n = 2)</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Paramètres")
    n = int(st.number_input("Nombre de variables n", min_value=1, max_value=MAX_VARS, value=ss.n, step=1))
    sens = st.radio("Objectif", ["Maximiser", "Minimiser"], horizontal=True)
    type_var = st.selectbox("Type des variables", ["Continues", "Entières", "Binaires"])
    st.caption("Toutes les variables sont ≥ 0. Ajoutez des lignes au tableau des contraintes avec le « + » en bas.")

if n != ss.n:  # changement de n : on conserve ce qui existe
    ss.base_obj = ajuster(ss.last_obj, n, [])
    ss.base_cons = ajuster(ss.last_cons, n, ["sens", "b"])
    ss.n, ss.ver = n, ss.ver + 1

# ---------- Saisie ----------
st.markdown("### 📝 Saisie du problème")
st.markdown("**Fonction objectif : coefficients des variables**")
obj_df = st.data_editor(ss.base_obj, hide_index=True, use_container_width=True, key=f"obj_{ss.ver}")
st.markdown("**Contraintes : coefficients, sens et second membre**")
cfg = {"sens": st.column_config.SelectboxColumn("sens", options=["<=", ">=", "="], required=True),
       "b": st.column_config.NumberColumn("b (2ᵉ membre)")}
cons_df = st.data_editor(ss.base_cons, num_rows="dynamic", use_container_width=True,
                         column_config=cfg, key=f"cons_{ss.ver}")
ss.last_obj, ss.last_cons = obj_df.copy(), cons_df.copy()

X = noms_x(n)
c = [float(pd.to_numeric(obj_df.iloc[0][x], errors="coerce") if pd.notna(obj_df.iloc[0][x]) else 0.0) for x in X]
contraintes = []
for _, r in cons_df.iterrows():
    if pd.isna(r.get("b")) or pd.isna(r.get("sens")):
        continue
    a = np.array([0.0 if pd.isna(r[x]) else float(r[x]) for x in X])
    if np.allclose(a, 0):
        continue
    contraintes.append((a, r["sens"], float(r["b"])))

if not contraintes:
    st.info("Ajoutez au moins une contrainte non nulle.")
    st.stop()


def terme(coefs):
    parts = [f"{v:g}x_{{{i + 1}}}" for i, v in enumerate(coefs) if abs(v) > 1e-12]
    return " + ".join(parts).replace("+ -", "- ") or "0"


if n <= 6:
    lignes = [f"{terme(a)} {SYM_LATEX[s]} {b:g}" for a, s, b in contraintes]
    corps = r" \\ ".join(lignes)
    st.latex(rf"\text{{{sens}}}\; z = {terme(c)} \quad \text{{s.c.}}\quad \begin{{cases}} {corps} \\ x_i \geq 0 \end{{cases}}")


# ---------- Méthode graphique (n = 2) ----------
def satisfait(pt, cons):
    if pt[0] < -TOL or pt[1] < -TOL:
        return False
    for a1, a2, s, b in cons:
        v = a1 * pt[0] + a2 * pt[1]
        if (s == "<=" and v > b + TOL) or (s == ">=" and v < b - TOL) or (s == "=" and abs(v - b) > TOL):
            return False
    return True


def sommets(cons):
    droites = [(a1, a2, b) for a1, a2, _, b in cons] + [(1, 0, 0), (0, 1, 0)]
    pts = set()
    for (a1, a2, b), (e1, e2, d) in itertools.combinations(droites, 2):
        M = np.array([[a1, a2], [e1, e2]], dtype=float)
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        p = np.linalg.solve(M, np.array([b, d], dtype=float))
        if satisfait(p, cons):
            pts.add((round(float(p[0]), 9), round(float(p[1]), 9)))
    return [np.array(p) for p in pts]


def trier_polygone(pts):
    ctr = np.mean(pts, axis=0)
    return sorted(pts, key=lambda p: np.arctan2(p[1] - ctr[1], p[0] - ctr[0]))


def graphique_2d(sens, c1, c2, cons2):
    S = sommets(cons2)
    if not S:
        st.error("Région admissible vide : problème infaisable.")
        return None
    L = max(10.0, 1.3 * max(max(p) for p in S))
    poly = trier_polygone(sommets(cons2 + [(1, 0, "<=", L), (0, 1, "<=", L)]))
    valeurs = [c1 * p[0] + c2 * p[1] for p in S]
    idx = int(np.argmax(valeurs) if sens == "Maximiser" else np.argmin(valeurs))
    opt, zopt = S[idx], valeurs[idx]

    zmin, zmax = min(valeurs), max(valeurs)
    marge = max(1.0, 0.25 * (zmax - zmin))
    st.markdown("##### 🎚️ Faites glisser la droite d'isovaleur z")
    if zmax - zmin < 1e-9:
        z_cur = zopt
    else:
        z_cur = st.slider("z", float(zmin - marge), float(zmax + marge), float(zopt),
                          step=float((zmax - zmin) / 200 or 0.1), label_visibility="collapsed")

    fig = go.Figure()
    xs = np.array([0, L])
    fig.add_trace(go.Scatter(x=[p[0] for p in poly] + [poly[0][0]], y=[p[1] for p in poly] + [poly[0][1]],
                             fill="toself", fillcolor="rgba(34,211,238,0.16)", line=dict(color=CYAN, width=2.5),
                             name="Région admissible", hoverinfo="skip"))
    for i, (a1, a2, s, b) in enumerate(cons2, 1):
        col = LINE_COLORS[(i - 1) % len(LINE_COLORS)]
        nom = f"C{i}: {a1:g}x₁ + {a2:g}x₂ {s} {b:g}"
        if abs(a2) > 1e-12:
            x, y = xs, (b - a1 * xs) / a2
        else:
            x, y = [b / a1] * 2, [0, L]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=2.2), name=nom))
    if abs(c2) > 1e-12:
        fig.add_trace(go.Scatter(x=xs, y=(z_cur - c1 * xs) / c2, mode="lines",
                                 line=dict(color="#F8FAFC", width=2.5, dash="dot"), name=f"z = {z_cur:.2f}"))
    elif abs(c1) > 1e-12:
        fig.add_trace(go.Scatter(x=[z_cur / c1] * 2, y=[0, L], mode="lines",
                                 line=dict(color="#F8FAFC", width=2.5, dash="dot"), name=f"z = {z_cur:.2f}"))
    fig.add_trace(go.Scatter(x=[p[0] for p in S], y=[p[1] for p in S], mode="markers",
                             marker=dict(size=20, color="rgba(255,255,255,0.12)"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[p[0] for p in S], y=[p[1] for p in S], mode="markers",
                             marker=dict(size=9, color="#F8FAFC", line=dict(color=VIOLET, width=2)),
                             customdata=valeurs, name="Sommets",
                             hovertemplate="x₁=%{x:.3f}<br>x₂=%{y:.3f}<br>z=%{customdata:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[opt[0]], y=[opt[1]], mode="markers+text",
                             marker=dict(size=22, symbol="star", color=AMBER, line=dict(color="white", width=1.5)),
                             text=[f"  optimum z={zopt:.2f}"], textposition="middle right",
                             textfont=dict(color=AMBER, size=13), name="Optimum"))
    norme = np.hypot(c1, c2)
    if norme > 1e-12:
        sg = 1 if sens == "Maximiser" else -1
        fig.add_annotation(x=opt[0] + sg * c1 / norme * L * 0.12, y=opt[1] + sg * c2 / norme * L * 0.12,
                           ax=opt[0], ay=opt[1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowwidth=3, arrowcolor=PINK)
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,26,43,0.65)",
                      height=640, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(title="x₁", range=[0, L], gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                      yaxis=dict(title="x₂", range=[0, L], gridcolor="rgba(255,255,255,0.06)", zeroline=False,
                                 scaleanchor="x", scaleratio=1),
                      legend=dict(orientation="h", y=-0.12, bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    return opt, zopt


zopt_graph = None
if n == 2:
    st.markdown("### 📐 Méthode graphique")
    if type_var != "Continues":
        st.caption("La région tracée est la relaxation continue ; PuLP applique ensuite l'intégralité demandée.")
    cons2 = [(a[0], a[1], s, b) for a, s, b in contraintes]
    res = graphique_2d(sens, c[0], c[1], cons2)
    if res:
        zopt_graph = res[1]
else:
    st.info(f"La méthode graphique n'est possible qu'avec **2 variables** (n = {n}). "
            "PuLP résout le problème ci-dessous ; passez n à 2 pour voir le graphique.")


# ---------- Résolution PuLP (n quelconque) ----------
def resoudre_pulp(sens, c, contraintes, type_var):
    cat = {"Continues": "Continuous", "Entières": "Integer", "Binaires": "Binary"}[type_var]
    prob = pulp.LpProblem("PL", pulp.LpMaximize if sens == "Maximiser" else pulp.LpMinimize)
    xs = [pulp.LpVariable(f"x{i + 1}", 0, None, cat) for i in range(len(c))]
    prob += pulp.lpSum(ci * xi for ci, xi in zip(c, xs))
    noms = []
    for i, (a, s, b) in enumerate(contraintes, 1):
        expr = pulp.lpSum(float(ai) * xi for ai, xi in zip(a, xs))
        prob += (expr <= b if s == "<=" else expr >= b if s == ">=" else expr == b), f"C{i}"
        noms.append(f"C{i}")
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return prob, xs, noms


st.markdown("### 🔧 Résolution avec PuLP (CBC)")
prob, xs, noms = resoudre_pulp(sens, c, contraintes, type_var)
statut = pulp.LpStatus[prob.status]

if statut != "Optimal":
    st.error(f"Statut PuLP : {statut} (problème infaisable ou non borné)")
    st.stop()

vals = [v.value() or 0.0 for v in xs]
zstar = pulp.value(prob.objective)
st.markdown(carte("Valeur optimale z*", f"{zstar:.4f}", glow=True), unsafe_allow_html=True)
if zopt_graph is not None and type_var == "Continues":
    if abs(zopt_graph - zstar) < 1e-6:
        st.success("✅ Le solveur confirme l'optimum graphique.")
    else:
        st.warning("⚠️ Écart entre graphique et PuLP (région peut-être non bornée).")

g1, g2 = st.columns(2)

# Valeurs des variables
fig_v = go.Figure(go.Bar(x=X, y=vals, marker=dict(color=vals, colorscale=[[0, VIOLET], [1, CYAN]]),
                         text=[f"{v:.3g}" for v in vals], textposition="outside"))
fig_v.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,26,43,0.65)",
                    title="Solution optimale", height=380, margin=dict(l=10, r=10, t=40, b=10))
g1.plotly_chart(fig_v, use_container_width=True, config={"displaylogo": False})

# Utilisation des contraintes
lhs = [float(np.dot(a, vals)) for a, _, _ in contraintes]
bs = [b for _, _, b in contraintes]
fig_c = go.Figure()
fig_c.add_trace(go.Bar(y=noms, x=bs, orientation="h", name="Second membre b", marker_color="rgba(139,92,246,0.45)"))
fig_c.add_trace(go.Bar(y=noms, x=lhs, orientation="h", name="Valeur atteinte", marker_color=CYAN))
fig_c.update_layout(template="plotly_dark", barmode="overlay", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(19,26,43,0.65)", title="Utilisation des contraintes", height=380,
                    margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
g2.plotly_chart(fig_c, use_container_width=True, config={"displaylogo": False})

with st.expander("📋 Valeurs des variables", expanded=True):
    dj = [getattr(v, "dj", None) for v in xs] if type_var == "Continues" else [None] * n
    st.dataframe(pd.DataFrame({"Variable": X, "Valeur": vals, "Coefficient c": c, "Coût réduit": dj}).round(4),
                 hide_index=True, use_container_width=True)

with st.expander("📈 Analyse des contraintes"):
    pis = [prob.constraints[k].pi if type_var == "Continues" else None for k in noms]
    st.dataframe(pd.DataFrame({"Contrainte": noms, "Valeur atteinte": lhs, "b": bs,
                               "Marge (slack)": [prob.constraints[k].slack for k in noms],
                               "Prix dual": pis}).round(4), hide_index=True, use_container_width=True)
    if type_var != "Continues":
        st.caption("Prix duaux et coûts réduits indisponibles pour un problème en variables entières/binaires.")
