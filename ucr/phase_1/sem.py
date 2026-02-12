import os
import re
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class SemConfig:
    csv_candidates: tuple = (os.path.join("ucr", "phase_1", "datos.csv"), "datos.csv")


def coalesce_path(*candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def normalize_text(value: str) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    try:
        import unicodedata

        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
    except Exception:
        pass
    return text


def split_multi(value: str):
    if pd.isna(value):
        return []
    parts = [item.strip() for item in str(value).split(";")]
    return [item for item in parts if item]


def has_keyword(tokens, pattern):
    if not tokens:
        return False
    regex = re.compile(pattern)
    return any(regex.search(item) for item in tokens)


def make_binary_from_tokens(tokens_list, pattern):
    return [1 if has_keyword(tokens, pattern) else 0 for tokens in tokens_list]


def cronbach_alpha(df: pd.DataFrame) -> float:
    data = df.dropna().to_numpy(dtype=float)
    if data.size == 0:
        return float("nan")
    item_vars = data.var(axis=0, ddof=1)
    total_var = data.sum(axis=1).var(ddof=1)
    k = data.shape[1]
    if k <= 1 or total_var == 0:
        return float("nan")
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)


def load_data(cfg: SemConfig) -> pd.DataFrame:
    csv_path = coalesce_path(*cfg.csv_candidates)
    if not csv_path:
        raise FileNotFoundError(
            "Could not find datos.csv. Run from repo root or place the file in the working directory."
        )
    return pd.read_csv(csv_path, encoding="utf-8", dtype=str)


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    freq_col = "(0) ¿Con cuánta frecuencia utiliza el servicio del bus interno de la Universidad de Costa Rica?"
    no_use_label = "Nunca lo he utilizado o no lo he usado recientemente"

    raw = raw[raw[freq_col] != no_use_label].copy()

    unused_cols = [
        "Marca temporal",
        "(A1) Seleccione los motivos más importantes por los que no utiliza el servicio del bus interno del campus universitario",
        "Comentarios sobre el servicio del bus interno",
        "Persona que aplica la encuesta",
    ]
    raw = raw.drop(columns=[c for c in unused_cols if c in raw.columns])

    name_map = {
        "(0) ¿Con cuánta frecuencia utiliza el servicio del bus interno de la Universidad de Costa Rica?": "Frecuencia_uso",
        "(B1) En mi experiencia, el servicio del bus interno CUMPLE CON SUS HORARIOS sin retrasos significativos": "Cumple_horarios",
        "(B2) La frecuencia de viajes en el horario del servicio de bus interno es ADECUADA para mis necesidades": "Frecuencia_adecuada",
        "(B3) En mi experiencia, el tamaño y la capacidad de carga de personas pasajeras de los autobuses es SUFICIENTE para cubrir la demanda": "Capacidad_suficiente",
        "(B4) Considero que la trayectoria de las rutas y las paradas del bus interno dentro del campus están BIEN DISTRIBUIDAS para mis necesidades": "Paradas_bien_distribuidas",
        "(B10) Considero que las paradas del bus interno SON SUFICIENTES para mis necesidades": "Paradas_suficientes",
        "(B5) Considero que el servicio de bus interno es ACCESIBLE para personas con discapacidad o movilidad reducida": "Accesible",
        "(B6) Siento SEGURIDAD mientras viajo en el bus interno": "Seguridad_bus",
        "(B7) Siento SEGURIDAD mientras espero en cualquiera de las paradas del bus interno": "Seguridad_paradas",
        "(B8) En mi experiencia, la limpieza y el mantenimiento de los autobuses son SATISFACTORIOS": "Limpieza_bus",
        "(B9) En mi criterio, el diseño y el estado de las paradas son SATISFACTORIOS": "Diseño_paradas",
        "(B11) En mi experiencia, la calidad de la atención prestada por parte del personal del bus interno es SATISFACTORIA": "Atencion_personal",
        "(B12) ¿Ha presenciado o experimentado situaciones de inseguridad, incómodas o peligrosas dentro del autobús?": "Evento_bus",
        "(B13) ¿Ha presenciado o experimentado situaciones de inseguridad, incómodas o peligrosas en alguna de sus paradas?": "Evento_paradas",
        "(B14) ¿Cuáles de las siguientes características considera más importantes en una parada del bus?": "Caracteristicas_paradas",
        "(B15) En general, evalúo el servicio de bus interno como SATISFACTORIO": "Satisfaccion_servicio",
        "(C1) Considero que la información disponible sobre horarios y rutas del bus interno es SATISFACTORIA": "Informacion",
        "(C2) COMPRENDO adecuadamente el funcionamiento del bus interno": "Comprension_funcionamiento",
        "(C3) Para utilizarlo, CONSIDERO NECESARIO tener acceso a la información del servicio del bus interno": "Informacion_necesidad",
        "(C4) ¿Ha utilizado aplicaciones de planificación de viajes en transporte público?": "Aplicaciones_uso",
        "(C5) ¿Cómo le gustaría informarse acerca del servicio del bus interno? ": "Como_informarse",
        "(C6) ¿Por cuáles medios le gustaría dar retroalimentación sobre el servicio del bus interno?": "Retroalimentacion",
        "(D1) ¿Por cuántos años ha sido parte de la comunidad universitaria?": "Anos_ucr",
        "(D2) ¿Dónde se encuentra su centro de trabajo o estudio dentro del campus universitario Rodrigo Facio?": "Finca",
        "(D3) Género": "Genero",
        "(D4) ¿Cuál es su rol principal dentro de la universidad?": "Rol",
    }

    missing_cols = [c for c in name_map if c not in raw.columns]
    if missing_cols:
        raise ValueError(
            "Missing expected columns in datos.csv: " + ", ".join(missing_cols)
        )

    base = raw.rename(columns=name_map)

    freq_norm = base["Frecuencia_uso"].map(normalize_text)
    base["Frecuencia_uso"] = np.where(
        freq_norm.str.contains("ocasionalmente"),
        "Ocasionalmente",
        np.where(freq_norm.str.contains("regularmente"), "Regularmente", np.nan),
    )

    def si_no_norm(series: pd.Series) -> pd.Series:
        n = series.map(normalize_text)
        return np.where(n == "si", "Si", np.where(n == "no", "No", np.nan))

    base["Evento_bus"] = si_no_norm(base["Evento_bus"])
    base["Evento_paradas"] = si_no_norm(base["Evento_paradas"])
    base["Aplicaciones_uso"] = si_no_norm(base["Aplicaciones_uso"])

    finca_norm = base["Finca"].map(normalize_text)
    base["Finca"] = np.where(
        finca_norm.str.contains("finca 1"),
        "Finca_1",
        np.where(
            finca_norm.str.contains("finca 2"),
            "Finca_2",
            np.where(
                finca_norm.str.contains("finca 3"),
                "Finca_3",
                np.where(finca_norm.str.contains("no aplica"), "No_aplica", np.nan),
            ),
        ),
    )

    genero_norm = base["Genero"].map(normalize_text)
    base["Genero"] = np.where(
        genero_norm.str.contains("femenino"),
        "Femenino",
        np.where(
            genero_norm.str.contains("masculino"),
            "Masculino",
            np.where(genero_norm.str.contains("no binario"), "NB_Otros", np.nan),
        ),
    )

    rol_norm = base["Rol"].map(normalize_text)
    base["Rol"] = np.where(
        rol_norm.str.contains("estudiante"),
        "Estudiante",
        np.where(
            rol_norm.str.contains("personal") | rol_norm.str.contains("no pertenece"),
            "Personal AyD",
            np.nan,
        ),
    )

    car_tokens = (
        base["Caracteristicas_paradas"]
        .map(split_multi)
        .map(lambda items: [normalize_text(item) for item in items])
    )

    car_patterns = {
        "Asientos_o_bancos": r"asientos|bancos",
        "Iluminacion_adecuada": r"iluminacion adecuada",
        "Zona_de_espera_limpia": r"zona de espera limpia",
        "Basureros_y_depositos_de_material_reciclable": r"basureros y depositos",
        "Espacio_para_la_libre_circulacion": r"espacio para la libre circulacion",
        "Tomacorrientes_para_conectar_dispositivos_electronicos": r"tomacorrientes",
        "Techo_o_estructura_que_ofrezca_proteccion_contra_elementos": r"techo o estructura que ofrezca proteccion",
        "Seguridad": r"seguridad|policia",
    }

    caracteristicas = pd.DataFrame(
        {
            name: make_binary_from_tokens(car_tokens, pattern)
            for name, pattern in car_patterns.items()
        }
    )

    known_patterns = re.compile("|".join(car_patterns.values()))
    otros = [
        1 if tokens and any(not known_patterns.search(item) for item in tokens) else 0
        for tokens in car_tokens
    ]
    caracteristicas["Otros"] = otros

    inf_tokens = (
        base["Como_informarse"]
        .map(split_multi)
        .map(lambda items: [normalize_text(item) for item in items])
    )

    informarse = pd.DataFrame(
        {
            "Redes_sociales": make_binary_from_tokens(inf_tokens, r"redes sociales"),
            "SMS": make_binary_from_tokens(inf_tokens, r"sms|mensajes sms"),
            "Web": make_binary_from_tokens(inf_tokens, r"pagina web|pagina web|web"),
            "Pantallas": make_binary_from_tokens(inf_tokens, r"pantallas informativas"),
            "Aplicacion": make_binary_from_tokens(inf_tokens, r"aplicacion|app"),
            "Chat": make_binary_from_tokens(inf_tokens, r"whatsapp|telegram"),
            "Impreso": make_binary_from_tokens(
                inf_tokens, r"material impreso|mapas|letreros"
            ),
            "Ninguna": make_binary_from_tokens(
                inf_tokens, r"ninguna forma|de ninguna forma|ninguna"
            ),
        }
    )

    ret_tokens = (
        base["Retroalimentacion"]
        .map(split_multi)
        .map(lambda items: [normalize_text(item) for item in items])
    )

    retroalimentacion = pd.DataFrame(
        {
            "Correo": make_binary_from_tokens(ret_tokens, r"correo"),
            "Mensajeria": make_binary_from_tokens(ret_tokens, r"whatsapp|mensajeria"),
            "Telefonia": make_binary_from_tokens(
                ret_tokens, r"central telefonica|telefon"
            ),
            "Formulario": make_binary_from_tokens(ret_tokens, r"formulario"),
            "Buzon": make_binary_from_tokens(ret_tokens, r"buzon"),
            "App": make_binary_from_tokens(ret_tokens, r"aplicacion|app"),
        }
    )

    drop_cols = [
        base.columns[14],
        base.columns[20] if len(base.columns) > 20 else None,
        base.columns[21] if len(base.columns) > 21 else None,
    ]
    drop_cols = [c for c in drop_cols if c is not None]

    base2 = pd.concat(
        [base.drop(columns=drop_cols), caracteristicas, informarse, retroalimentacion],
        axis=1,
    )

    base2["Anos_ucr"] = pd.to_numeric(base2["Anos_ucr"], errors="coerce")

    for col in [
        "Finca",
        "Frecuencia_uso",
        "Evento_bus",
        "Evento_paradas",
        "Aplicaciones_uso",
        "Genero",
        "Rol",
    ]:
        base2[col] = base2[col].astype("category")

    base2["Finca"] = base2["Finca"].cat.set_categories(
        ["Finca_1", "Finca_2", "Finca_3", "No_aplica"]
    )
    base2["Genero"] = base2["Genero"].cat.set_categories(
        ["Femenino", "Masculino", "NB_Otros"]
    )
    base2["Rol"] = base2["Rol"].cat.set_categories(["Estudiante", "Personal AyD"])
    base2["Frecuencia_uso"] = base2["Frecuencia_uso"].cat.set_categories(
        ["Ocasionalmente", "Regularmente"]
    )

    likert_cols = [
        "Cumple_horarios",
        "Frecuencia_adecuada",
        "Capacidad_suficiente",
        "Paradas_bien_distribuidas",
        "Paradas_suficientes",
        "Accesible",
        "Seguridad_bus",
        "Seguridad_paradas",
        "Limpieza_bus",
        "Diseño_paradas",
        "Atencion_personal",
        "Satisfaccion_servicio",
        "Informacion",
        "Comprension_funcionamiento",
        "Informacion_necesidad",
    ]

    for col in likert_cols:
        base2[col] = pd.Categorical(
            base2[col], categories=["1", "2", "3", "4", "5"], ordered=True
        )

    binary_cols = (
        list(caracteristicas.columns)
        + list(informarse.columns)
        + list(retroalimentacion.columns)
    )
    for col in binary_cols:
        base2[col] = pd.Categorical(base2[col], categories=[0, 1], ordered=False)

    base2["Web"] = pd.Categorical(base2["Web"], categories=[0, 1])

    base2["Anos_ucr"] = base2["Anos_ucr"].clip(upper=8)
    base2["Anos_ucr"] = pd.Categorical(base2["Anos_ucr"], ordered=True)

    return base2


def run_mice(base2: pd.DataFrame) -> pd.DataFrame:
    try:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
    except Exception as exc:
        raise RuntimeError(
            "scikit-learn is required for MICE-like imputation."
        ) from exc

    df = base2.copy()

    def to_numeric_series(series):
        if series.dtype.name == "category":
            codes = series.cat.codes.replace(-1, np.nan)
            return codes
        return pd.to_numeric(series, errors="coerce")

    numeric_df = df.apply(to_numeric_series)

    imputer = IterativeImputer(random_state=555, sample_posterior=True, max_iter=10)
    imputed = imputer.fit_transform(numeric_df)
    base3 = pd.DataFrame(imputed, columns=df.columns)

    return base3


def pca_and_rotation(base3: pd.DataFrame):
    from sklearn.decomposition import PCA

    pca_cols = [
        "Cumple_horarios",
        "Frecuencia_adecuada",
        "Paradas_bien_distribuidas",
        "Paradas_suficientes",
        "Accesible",
        "Seguridad_bus",
        "Seguridad_paradas",
        "Limpieza_bus",
        "Atencion_personal",
        "Informacion",
        "Comprension_funcionamiento",
    ]

    basepca = base3[pca_cols].apply(pd.to_numeric, errors="coerce")
    basepca = basepca.dropna()

    pca = PCA()
    scores = pca.fit_transform(basepca)
    loadings = pd.DataFrame(pca.components_.T, index=pca_cols)

    rotation = None
    try:
        from factor_analyzer.rotator import Rotator

        rotator = Rotator(method="oblimin")
        rotation = rotator.fit_transform(loadings.iloc[:, :5].to_numpy())
        rotation = pd.DataFrame(rotation, index=pca_cols)
    except Exception:
        rotation = None

    return pca, scores, loadings, rotation


def run_sem(base3: pd.DataFrame):
    import semopy

    model = """
frecuencia =~ Frecuencia_adecuada + Cumple_horarios
paradas =~ Paradas_bien_distribuidas + Paradas_suficientes
seguridad =~ Seguridad_bus + Seguridad_paradas + Limpieza_bus + Atencion_personal
informacion =~ Informacion + Comprension_funcionamiento

informacion ~ paradas
frecuencia ~ informacion + paradas
Satisfaccion_servicio ~ frecuencia + paradas + seguridad + Accesible
"""

    sem_df = base3.copy()
    sem_df = sem_df.apply(pd.to_numeric, errors="coerce")

    model_obj = semopy.Model(model)
    model_obj.fit(sem_df)
    stats = semopy.calc_stats(model_obj)
    return model_obj, stats


def main():
    cfg = SemConfig()
    raw = load_data(cfg)
    base2 = preprocess(raw)

    print("base2 shape:", base2.shape)

    base3 = run_mice(base2)
    print("base3 shape:", base3.shape)

    pca, scores, loadings, rotation = pca_and_rotation(base3)
    print("PCA variance:", pca.explained_variance_ratio_)
    print("PCA loadings:\n", loadings)
    if rotation is not None:
        print("Rotated loadings:\n", rotation)
    else:
        print("Rotation skipped (factor_analyzer not installed).")

    pca_cols = [
        "Cumple_horarios",
        "Frecuencia_adecuada",
        "Paradas_bien_distribuidas",
        "Paradas_suficientes",
        "Accesible",
        "Seguridad_bus",
        "Seguridad_paradas",
        "Limpieza_bus",
        "Atencion_personal",
        "Informacion",
        "Comprension_funcionamiento",
    ]
    basepca = base3[pca_cols].apply(pd.to_numeric, errors="coerce")

    print("Cronbach alpha (1-2):", cronbach_alpha(basepca.iloc[:, 0:2]))
    print("Cronbach alpha (3-4):", cronbach_alpha(basepca.iloc[:, 2:4]))
    print("Cronbach alpha (6-9):", cronbach_alpha(basepca.iloc[:, 5:9]))
    print("Cronbach alpha (10-11):", cronbach_alpha(basepca.iloc[:, 9:11]))

    model_obj, stats = run_sem(base3)
    print(stats)


if __name__ == "__main__":
    main()
