"""RadIA: aplicación web de triaje de radiografías de tórax."""
import hashlib
import html
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from radia import lectura, registro
from radia.informe import generar_pdf
from radia.motor import Motor
from radia.red import superponer

RAIZ = Path(__file__).parent
MAX_ARCHIVOS = 12
MUESTRA = 30        # casos mínimos para dar un estado a los KPI clínicos
GRUPOS = {"Adultos": "adulto", "Niños de 1 a 5 años": "pediatrico"}
COLOR = {"Alta": "#B3261E", "Media": "#A15C00", "Baja": "#1F6F54"}
FONDO = {"Alta": "#FBE9E7", "Media": "#FDF1DC", "Baja": "#E5F3ED"}

st.set_page_config(page_title="RadIA · Triaje de tórax", page_icon="🩻", layout="wide")
st.html("""<style>
.block-container{padding-top:3.2rem;max-width:1240px}
.res{padding:18px 20px;border-radius:6px;margin-bottom:14px}
.res .p{font-size:.95rem;font-weight:600}
.res .t{font-size:1.65rem;font-weight:700;line-height:1.2;margin:2px 0 10px;color:#0B2545}
.barra{position:relative;height:12px;border-radius:6px;background:#fff;box-shadow:inset 0 0 0 1px #0B254533}
.barra i{position:absolute;left:0;top:0;bottom:0;border-radius:6px}
.barra b{position:absolute;top:-5px;bottom:-5px;width:2px;background:#0B2545}
.esc{position:relative;font-size:.88rem;line-height:1.45;color:#33475E;margin-top:12px}
.aviso{background:#fff;border:1px solid #CBD8E3;border-radius:6px;padding:12px 14px;font-size:.9rem;line-height:1.5}
.kpi{width:100%;border-collapse:collapse;font-size:.98rem}
.kpi th{text-align:left;font-weight:600;color:#33475E;border-bottom:2px solid #0B2545;padding:8px 10px}
.kpi td{border-bottom:1px solid #CBD8E3;padding:10px;vertical-align:top}
.kpi td.n,.kpi th.n{text-align:right;font-variant-numeric:tabular-nums}
.est{font-weight:600;white-space:nowrap}
</style>""")


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_motor():
    return Motor()


motor = cargar_motor()
info = motor.info
st.session_state.setdefault("casos", {})      # huella -> Resultado (solo memoria de la sesión)
st.session_state.setdefault("errores", {})


def coma(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


def procesar(nombre, datos, origen, poblacion):
    """Analiza una vez cada archivo. Devuelve su huella, o None si falló."""
    huella = hashlib.sha256(datos).hexdigest()[:16] + poblacion
    if huella in st.session_state.casos:
        return huella
    if huella in st.session_state.errores:
        return None
    try:
        r = motor.analizar(datos, poblacion)
    except lectura.ArchivoInvalido as e:
        st.session_state.errores[huella] = f"{nombre}: {e}"
        registro.guardar_error("ER-" + uuid.uuid4().hex[:6].upper(), origen)
        return None
    r.nombre = nombre
    st.session_state.casos[huella] = r
    registro.guardar(r, origen)
    return huella


def tarjeta(r):
    p, u = r.indice * 100, r.umbral * 100
    c, f = COLOR[r.prioridad], FONDO[r.prioridad]
    st.html(f"""<div class="res" style="background:{f}">
      <div class="p" style="color:{c}">Prioridad {r.prioridad.lower()}</div>
      <div class="t">{r.etiqueta}</div>
      <div class="barra" role="img" aria-label="Índice de sospecha {p:.0f} de 100, alerta desde {u:.0f}">
        <i style="width:{p:.1f}%;background:{c}"></i><b style="left:{u:.1f}%"></b></div>
      <div class="esc">Índice de sospecha <strong>{p:.0f}</strong> de 100. Alerta desde {u:.0f}. No es una probabilidad de enfermedad.</div>
    </div>""")


def detalle(r):
    izq, der = st.columns([1.75, 1], gap="large")
    with der:
        if r.fuera_dominio:
            st.html('<div class="res" style="background:#EEF4F8"><div class="p" style="color:#33475E">No evaluable</div>'
                    '<div class="t" style="margin:2px 0">Imagen fuera de rango</div></div>')
            st.error("Esta imagen no se parece a las radiografías con que se entrenó el modelo. "
                     "No se entrega resultado. Revisa que sea una placa frontal de tórax.", icon=":material/block:")
        else:
            tarjeta(r)
        ver = st.toggle("Mostrar mapa de calor", value=r.sospechoso and not r.fuera_dominio, key=f"m{r.id}")
        op = st.slider("Intensidad del mapa", 10, 90, 50, 5, format="%d%%", key=f"o{r.id}", disabled=not ver)
        if r.fuera_dominio:
            pass
        elif r.sospechoso:
            st.markdown(f"**Dónde mirar primero:** {r.zona}.")
        else:
            st.markdown("Un resultado sin hallazgo **no descarta** enfermedad. Si la clínica no calza, revisa la placa.")
        campos = (f"Se eliminaron {len(r.eliminados)} campos: {'; '.join(r.eliminados)}."
                  if r.eliminados else "El archivo no traía metadatos identificatorios.")
        st.caption(f"{campos} La imagen se procesó en memoria y no se guarda. "
                   f"Tiempo de análisis: {coma((r.ms_lectura + r.ms_inferencia) / 1000, 2)} s.")
        st.markdown("**¿Qué ves tú en la placa?**")
        crit = st.segmented_control("Tu criterio", ["Sospechosa", "Sin hallazgo"], key=f"c{r.id}",
                                    label_visibility="collapsed", default=r.criterio)
        if crit != r.criterio:
            r.criterio = crit
            registro.anotar_criterio(r.id, {"Sospechosa": "sospechoso", "Sin hallazgo": "normal"}.get(crit))
        if crit:
            st.caption("Guardado. Tu criterio alimenta la exactitud y la sensibilidad del cuadro de mando.")
        st.download_button("Descargar informe PDF", generar_pdf(r, info), f"triaje_{r.id}.pdf",
                           "application/pdf", icon=":material/download:", key=f"d{r.id}")
    with izq:
        st.image(superponer(r.pixeles, r.mapa, op / 100) if ver else r.pixeles, width="stretch")
        if ver:
            st.caption("Grad-CAM++: en rojo, lo que más pesó en la respuesta. No delimita una lesión. "
                       "Izquierda y derecha se refieren a la imagen, no al paciente.")


def pagina_analizar():
    st.title("Triaje de radiografías de tórax")
    st.markdown("Sube una o varias placas frontales. RadIA las ordena por prioridad y marca dónde mirar primero.")
    subidos = st.file_uploader("Radiografías en JPG, PNG o DICOM", type=["jpg", "jpeg", "png", "dcm"],
                               accept_multiple_files=True, key="subidor")
    grupo = st.segmented_control("Pacientes", list(GRUPOS), default="Adultos", required=True, key="grupo")
    pob = GRUPOS[grupo]
    lista = []
    if subidos:
        if len(subidos) > MAX_ARCHIVOS:
            st.warning(f"Se analizan hasta {MAX_ARCHIVOS} placas por tanda. Las demás quedaron fuera.")
        with st.spinner("Analizando…"):
            lista = [procesar(a.name, a.getvalue(), "subida", pob) for a in subidos[:MAX_ARCHIVOS]]
    else:
        ejemplos = sorted((RAIZ / "ejemplos" / pob).glob("*.*g"))
        if ejemplos and st.button("Probar con placas de ejemplo", icon=":material/play_arrow:"):
            st.session_state.demo = True
        if st.session_state.get("demo"):
            with st.spinner("Analizando…"):
                lista = [procesar(e.name, e.read_bytes(), "ejemplo", pob) for e in ejemplos]
    for e in st.session_state.errores.values():
        st.error(e, icon=":material/error:")
    if not subidos:
        st.session_state.errores = {}
    casos = [st.session_state.casos[h] for h in dict.fromkeys(lista) if h]
    if not casos:
        return
    casos.sort(key=lambda r: (r.fuera_dominio, -r.indice))
    actual = casos[0]
    if len(casos) > 1:
        n = sum(r.sospechoso and not r.fuera_dominio for r in casos)
        st.subheader(f"Lista de trabajo: {n} de {len(casos)} con hallazgo sospechoso")
        tabla = pd.DataFrame({
            "Orden": range(1, len(casos) + 1),
            "Prioridad": [r.prioridad for r in casos],
            "Resultado": [r.etiqueta for r in casos],
            "Índice de sospecha": [None if r.fuera_dominio else r.indice * 100 for r in casos],
            "Caso": [r.id for r in casos], "Archivo": [r.nombre for r in casos]})
        sel = st.dataframe(
            tabla, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
            key="lista", column_config={"Índice de sospecha": st.column_config.ProgressColumn(
                format="%.0f", min_value=0, max_value=100)})
        filas = sel.selection.rows
        if filas and filas[0] < len(casos):
            actual = casos[filas[0]]
        st.caption("Marca una fila para abrir la placa.")
    st.subheader(f"Caso {actual.id}")
    detalle(actual)


def _estado(v, meta, amarillo, mayor=True):
    if v is None:
        return "Sin datos", "#5B6B7E"
    ok, medio = (v >= meta, v >= amarillo) if mayor else (v < meta, v <= amarillo)
    return ("Cumple", "#1F6F54") if ok else ("Alerta", "#A15C00") if medio else ("Crítico", "#B3261E")


def pagina_mando():
    st.title("Cuadro de mando")
    st.markdown("Los indicadores salen solo de la bitácora de esta instalación. "
                "Los que nadie ha medido todavía aparecen sin datos.")
    df = registro.leer()
    k = registro.indicadores(df)

    def f(v, s, d=1):
        return "–" if v is None else f"{v:.{d}f}{s}".replace(".", ",")
    n = k["revisados"]
    rev = f"{n} {'caso' if n == 1 else 'casos'} con criterio anotado. Se necesitan {MUESTRA} para dar un estado"

    def clinico(v, meta, amarillo):
        return ("Muestra chica", "#5B6B7E") if 0 < n < MUESTRA else _estado(v, meta, amarillo)
    filas = [
        ("KPI-01", "Exactitud frente al criterio médico", "≥ 85,0%", f(k["exactitud"], "%"),
         clinico(k["exactitud"], 85, 80), rev),
        ("KPI-02", "Sensibilidad frente al criterio médico", "≥ 90,0%", f(k["sensibilidad"], "%"),
         clinico(k["sensibilidad"], 90, 85), rev),
        ("KPI-03", "Tiempo de análisis en el servidor", "&lt; 10,0 s", f(k["latencia_s"], " s", 2),
         _estado(k["latencia_s"], 10, 15, False), f"Promedio de {k['n']} análisis; no incluye la subida del archivo"),
        ("KPI-04", "Disponibilidad (uptime)", "≥ 99,0%", "–", _estado(None, 99, 97),
         "Se mide con un monitor externo, por ejemplo UptimeRobot"),
        ("KPI-05", "Reducción del tiempo de triaje", "≥ 30,0%", "–", _estado(None, 30, 20),
         "Requiere cronometrar el triaje con y sin RadIA en un centro"),
        ("KPI-06", "Adopción en el centro piloto", "≥ 70,0%", "–", _estado(None, 70, 50),
         "Requiere el total de atenciones respiratorias del centro"),
    ]
    cuerpo = "".join(
        f"<tr><td>{c}</td><td>{n}<br><span style='color:#5B6B7E;font-size:.88rem'>{o}</span></td>"
        f"<td class=n>{m}</td><td class=n>{v}</td><td class=est style='color:{e[1]}'>{e[0]}</td></tr>"
        for c, n, m, v, e, o in filas)
    st.html("<table class=kpi><tr><th>Código</th><th>Indicador</th><th class=n>Meta</th>"
            f"<th class=n>Medido</th><th>Estado</th></tr>{cuerpo}</table>")
    if k["fuera_dominio"] is not None:
        st.markdown(f"Imágenes fuera de rango: **{f(k['fuera_dominio'], '%')}**. "
                    "Si sube de forma sostenida, un equipo de rayos X nuevo puede estar entregando placas "
                    "distintas a las del entrenamiento.")
    st.subheader("Bitácora")
    if df.empty:
        st.info("Todavía no hay análisis. Sube una placa en Analizar y aparecerá aquí.")
        return
    vista = df.assign(fecha=pd.to_datetime(df.fecha).dt.tz_convert("America/Santiago").dt.strftime("%d-%m-%Y %H:%M"),
                      indice=(df.indice * 100).round(), s=((df.ms_lectura + df.ms_inferencia) / 1000).round(2))
    vista = vista[["fecha", "id", "poblacion", "formato", "resultado", "prioridad", "indice", "s",
                   "campos_eliminados", "criterio_medico", "estado"]]
    vista.columns = ["Fecha", "Caso", "Pacientes", "Formato", "Resultado", "Prioridad", "Índice", "Segundos",
                     "Campos eliminados", "Criterio anotado", "Estado"]
    st.dataframe(vista, hide_index=True, width="stretch")
    st.download_button("Descargar bitácora CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       "bitacora_radia.csv", "text/csv", icon=":material/download:")


def pagina_modelo():
    st.title("Desempeño del modelo")
    st.markdown("Medido sobre placas que el modelo nunca vio, separadas por paciente.")
    t = info["test"]
    orden = [("pediatrico", "Niños de 1 a 5 años"), ("adulto", "Adultos")]

    def n1(v):
        return f"{v:.1f}%".replace(".", ",")
    fil = "".join(
        f"<tr><td>{nom}<br><span style='color:#5B6B7E;font-size:.88rem'>{t[c]['n']} placas de prueba</span></td>"
        f"<td class=n>{n1(t[c]['exactitud'])}</td>"
        f"<td class=n>{n1(t[c]['sensibilidad'])}<br><span style='color:#5B6B7E;font-size:.88rem'>"
        f"IC 95%: {n1(t[c]['ic_sensibilidad'][0])} a {n1(t[c]['ic_sensibilidad'][1])}</span></td>"
        f"<td class=n>{n1(t[c]['especificidad'])}</td><td class=n>{coma(t[c]['auc'], 3)}</td></tr>"
        for c, nom in orden)
    st.html("<table class=kpi><tr><th>Población</th><th class=n>Exactitud</th><th class=n>Sensibilidad</th>"
            f"<th class=n>Especificidad</th><th class=n>AUC</th></tr>{fil}</table>")
    st.subheader("Matrices de confusión")
    for col, (c, nom) in zip(st.columns(2, gap="large"), orden):
        m = t[c]
        col.html(f"""<table class=kpi><caption style="text-align:left;font-weight:600;padding:6px 10px">{nom}</caption>
          <tr><th></th><th class=n>RadIA: sospechosa</th><th class=n>RadIA: sin hallazgo</th></tr>
          <tr><td>Con neumonía</td><td class=n>{m['vp']}</td><td class=n>{m['fn']} omitidas</td></tr>
          <tr><td>Sin neumonía</td><td class=n>{m['fp']} falsas alarmas</td><td class=n>{m['vn']}</td></tr></table>""")
    st.subheader("Límites que debes conocer")
    st.markdown("\n".join(f"- {html.escape(x)}" for x in info["limites"]))
    st.subheader("Ficha técnica")
    st.markdown("\n".join(f"- **{a}:** {b}" for a, b in info["ficha"].items()))


with st.sidebar:
    st.markdown("### RadIA\nCopiloto visual de triaje")
    st.html("<div class=aviso><strong>Prototipo académico.</strong> No es un dispositivo médico ni reemplaza "
            "el criterio clínico. No subas placas de pacientes reales.</div>")
st.navigation([
    st.Page(pagina_analizar, title="Analizar", icon=":material/radiology:", default=True),
    st.Page(pagina_mando, title="Cuadro de mando", icon=":material/monitoring:", url_path="mando"),
    st.Page(pagina_modelo, title="Desempeño del modelo", icon=":material/fact_check:", url_path="modelo"),
]).run()
