suppressPackageStartupMessages({
    library(mice)
    library(GPArotation)
    library(psych)
    library(ltm)
    library(lavaan)
})

options(stringsAsFactors = FALSE)

normalize_text <- function(x) {
    x <- ifelse(is.na(x), "", x)
    x <- trimws(x)
    tolower(iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT"))
}

split_multi <- function(x) {
    x <- ifelse(is.na(x), "", x)
    parts <- strsplit(x, ";", fixed = TRUE)
    lapply(parts, function(items) {
        items <- trimws(items)
        items[items != ""]
    })
}

has_keyword <- function(tokens, pattern) {
    sapply(tokens, function(items) {
        if (length(items) == 0) {
            return(FALSE)
        }
        any(grepl(pattern, items))
    })
}

make_binary_from_tokens <- function(tokens, pattern) {
    as.integer(has_keyword(tokens, pattern))
}

coalesce_path <- function(...) {
    candidates <- c(...)
    candidates[file.exists(candidates)][1]
}

# Load data
csv_path <- coalesce_path(
    file.path("ucr", "phase_1", "datos.csv"),
    "datos.csv"
)
if (is.na(csv_path)) {
    stop("Could not find datos.csv. Run from repo root or place the file in the working directory.")
}

raw <- read.csv(
    csv_path,
    check.names = FALSE,
    stringsAsFactors = FALSE,
    fileEncoding = "UTF-8"
)

# Drop non-users and unused columns
freq_col <- "(0) ¿Con cuánta frecuencia utiliza el servicio del bus interno de la Universidad de Costa Rica?"
no_use_label <- "Nunca lo he utilizado o no lo he usado recientemente"

raw <- raw[raw[[freq_col]] != no_use_label, , drop = FALSE]

unused_cols <- c(
    "Marca temporal",
    "(A1) Seleccione los motivos más importantes por los que no utiliza el servicio del bus interno del campus universitario",
    "Comentarios sobre el servicio del bus interno",
    "Persona que aplica la encuesta"
)
raw <- raw[, setdiff(names(raw), unused_cols), drop = FALSE]

# Rename columns to match the analysis pipeline
name_map <- c(
    "(0) ¿Con cuánta frecuencia utiliza el servicio del bus interno de la Universidad de Costa Rica?" = "Frecuencia_uso",
    "(B1) En mi experiencia, el servicio del bus interno CUMPLE CON SUS HORARIOS sin retrasos significativos" = "Cumple_horarios",
    "(B2) La frecuencia de viajes en el horario del servicio de bus interno es ADECUADA para mis necesidades" = "Frecuencia_adecuada",
    "(B3) En mi experiencia, el tamaño y la capacidad de carga de personas pasajeras de los autobuses es SUFICIENTE para cubrir la demanda" = "Capacidad_suficiente",
    "(B4) Considero que la trayectoria de las rutas y las paradas del bus interno dentro del campus están BIEN DISTRIBUIDAS para mis necesidades" = "Paradas_bien_distribuidas",
    "(B10) Considero que las paradas del bus interno SON SUFICIENTES para mis necesidades" = "Paradas_suficientes",
    "(B5) Considero que el servicio de bus interno es ACCESIBLE para personas con discapacidad o movilidad reducida" = "Accesible",
    "(B6) Siento SEGURIDAD mientras viajo en el bus interno" = "Seguridad_bus",
    "(B7) Siento SEGURIDAD mientras espero en cualquiera de las paradas del bus interno" = "Seguridad_paradas",
    "(B8) En mi experiencia, la limpieza y el mantenimiento de los autobuses son SATISFACTORIOS" = "Limpieza_bus",
    "(B9) En mi criterio, el diseño y el estado de las paradas son SATISFACTORIOS" = "Diseño_paradas",
    "(B11) En mi experiencia, la calidad de la atención prestada por parte del personal del bus interno es SATISFACTORIA" = "Atencion_personal",
    "(B12) ¿Ha presenciado o experimentado situaciones de inseguridad, incómodas o peligrosas dentro del autobús?" = "Evento_bus",
    "(B13) ¿Ha presenciado o experimentado situaciones de inseguridad, incómodas o peligrosas en alguna de sus paradas?" = "Evento_paradas",
    "(B14) ¿Cuáles de las siguientes características considera más importantes en una parada del bus?" = "Caracteristicas_paradas",
    "(B15) En general, evalúo el servicio de bus interno como SATISFACTORIO" = "Satisfaccion_servicio",
    "(C1) Considero que la información disponible sobre horarios y rutas del bus interno es SATISFACTORIA" = "Informacion",
    "(C2) COMPRENDO adecuadamente el funcionamiento del bus interno" = "Comprension_funcionamiento",
    "(C3) Para utilizarlo, CONSIDERO NECESARIO tener acceso a la información del servicio del bus interno" = "Informacion_necesidad",
    "(C4) ¿Ha utilizado aplicaciones de planificación de viajes en transporte público?" = "Aplicaciones_uso",
    "(C5) ¿Cómo le gustaría informarse acerca del servicio del bus interno? " = "Como_informarse",
    "(C6) ¿Por cuáles medios le gustaría dar retroalimentación sobre el servicio del bus interno?" = "Retroalimentacion",
    "(D1) ¿Por cuántos años ha sido parte de la comunidad universitaria?" = "Anos_ucr",
    "(D2) ¿Dónde se encuentra su centro de trabajo o estudio dentro del campus universitario Rodrigo Facio?" = "Finca",
    "(D3) Género" = "Genero",
    "(D4) ¿Cuál es su rol principal dentro de la universidad?" = "Rol"
)

missing_cols <- setdiff(names(name_map), names(raw))
if (length(missing_cols) > 0) {
    stop("Missing expected columns in datos.csv: ", paste(missing_cols, collapse = ", "))
}

base <- raw
names(base)[match(names(name_map), names(base))] <- name_map

# Normalize categorical fields
freq_norm <- normalize_text(base$Frecuencia_uso)
base$Frecuencia_uso <- ifelse(grepl("ocasionalmente", freq_norm), "Ocasionalmente",
    ifelse(grepl("regularmente", freq_norm), "Regularmente", NA)
)

si_no_norm <- function(x) {
    n <- normalize_text(x)
    ifelse(grepl("^si$", n), "Si", ifelse(grepl("^no$", n), "No", NA))
}

base$Evento_bus <- si_no_norm(base$Evento_bus)
base$Evento_paradas <- si_no_norm(base$Evento_paradas)
base$Aplicaciones_uso <- si_no_norm(base$Aplicaciones_uso)

finca_norm <- normalize_text(base$Finca)
base$Finca <- ifelse(grepl("finca 1", finca_norm), "Finca_1",
    ifelse(grepl("finca 2", finca_norm), "Finca_2",
        ifelse(grepl("finca 3", finca_norm), "Finca_3",
            ifelse(grepl("no aplica", finca_norm), "No_aplica", NA)
        )
    )
)

genero_norm <- normalize_text(base$Genero)
base$Genero <- ifelse(grepl("femenino", genero_norm), "Femenino",
    ifelse(grepl("masculino", genero_norm), "Masculino",
        ifelse(grepl("no binario", genero_norm), "NB_Otros", NA)
    )
)

rol_norm <- normalize_text(base$Rol)
base$Rol <- ifelse(grepl("estudiante", rol_norm), "Estudiante",
    ifelse(grepl("personal", rol_norm) | grepl("no pertenece", rol_norm), "Personal AyD", NA)
)

# Build Caracteristicas from multi-select
car_tokens <- lapply(split_multi(base$Caracteristicas_paradas), normalize_text)

car_patterns <- list(
    Asientos_o_bancos = "asientos|bancos",
    Iluminacion_adecuada = "iluminacion adecuada",
    Zona_de_espera_limpia = "zona de espera limpia",
    Basureros_y_depositos_de_material_reciclable = "basureros y depositos",
    Espacio_para_la_libre_circulacion = "espacio para la libre circulacion",
    Tomacorrientes_para_conectar_dispositivos_electronicos = "tomacorrientes",
    Techo_o_estructura_que_ofrezca_proteccion_contra_elementos = "techo o estructura que ofrezca proteccion",
    Seguridad = "seguridad|policia"
)

Caracteristicas <- data.frame(
    Asientos_o_bancos = make_binary_from_tokens(car_tokens, car_patterns$Asientos_o_bancos),
    Basureros_y_depositos_de_material_reciclable = make_binary_from_tokens(car_tokens, car_patterns$Basureros_y_depositos_de_material_reciclable),
    Espacio_para_la_libre_circulacion = make_binary_from_tokens(car_tokens, car_patterns$Espacio_para_la_libre_circulacion),
    Iluminacion_adecuada = make_binary_from_tokens(car_tokens, car_patterns$Iluminacion_adecuada),
    Seguridad = make_binary_from_tokens(car_tokens, car_patterns$Seguridad),
    Techo_o_estructura_que_ofrezca_proteccion_contra_elementos = make_binary_from_tokens(car_tokens, car_patterns$Techo_o_estructura_que_ofrezca_proteccion_contra_elementos),
    Tomacorrientes_para_conectar_dispositivos_electronicos = make_binary_from_tokens(car_tokens, car_patterns$Tomacorrientes_para_conectar_dispositivos_electronicos),
    Zona_de_espera_limpia = make_binary_from_tokens(car_tokens, car_patterns$Zona_de_espera_limpia)
)

known_patterns <- paste(unlist(car_patterns), collapse = "|")
Otros <- as.integer(sapply(car_tokens, function(items) {
    if (length(items) == 0) {
        return(FALSE)
    }
    any(!grepl(known_patterns, items))
}))
Caracteristicas$Otros <- Otros

# Build Informarse from multi-select
inf_tokens <- lapply(split_multi(base$Como_informarse), normalize_text)

Informarse <- data.frame(
    Redes_sociales = make_binary_from_tokens(inf_tokens, "redes sociales"),
    SMS = make_binary_from_tokens(inf_tokens, "sms|mensajes sms"),
    Web = make_binary_from_tokens(inf_tokens, "pagina web|p[ae]gina web|web"),
    Pantallas = make_binary_from_tokens(inf_tokens, "pantallas informativas"),
    Aplicacion = make_binary_from_tokens(inf_tokens, "aplicacion|app"),
    Chat = make_binary_from_tokens(inf_tokens, "whatsapp|telegram"),
    Impreso = make_binary_from_tokens(inf_tokens, "material impreso|mapas|letreros"),
    Ninguna = make_binary_from_tokens(inf_tokens, "ninguna forma|de ninguna forma|ninguna")
)

# Build Retroalimentacion from multi-select
ret_tokens <- lapply(split_multi(base$Retroalimentacion), normalize_text)

Retroalimentacion <- data.frame(
    Correo = make_binary_from_tokens(ret_tokens, "correo"),
    Mensajeria = make_binary_from_tokens(ret_tokens, "whatsapp|mensajeria"),
    Telefonia = make_binary_from_tokens(ret_tokens, "central telefonica|telefon"),
    Formulario = make_binary_from_tokens(ret_tokens, "formulario"),
    Buzon = make_binary_from_tokens(ret_tokens, "buzon"),
    App = make_binary_from_tokens(ret_tokens, "aplicacion|app")
)

# MICE prep
base2 <- data.frame(
    base[, -c(15, 21, 22)],
    Caracteristicas,
    Informarse,
    Retroalimentacion
)

md.pattern(base2, rotate.names = TRUE)
str(base2)

base2$Anos_ucr <- as.numeric(trimws(base2$Anos_ucr))
base2$Finca <- as.factor(base2$Finca)
base2$Frecuencia_uso <- as.factor(base2$Frecuencia_uso)
base2$Evento_bus <- as.factor(base2$Evento_bus)
base2$Evento_paradas <- as.factor(base2$Evento_paradas)
base2$Aplicaciones_uso <- as.factor(base2$Aplicaciones_uso)
base2$Genero <- as.factor(base2$Genero)
base2$Rol <- as.factor(base2$Rol)

levels(base2$Finca) <- c("Finca_1", "Finca_2", "Finca_3", "No_aplica")
levels(base2$Genero) <- c("Femenino", "Masculino", "NB_Otros")
levels(base2$Rol) <- c("Estudiante", "Personal AyD")
levels(base2$Frecuencia_uso) <- c("Ocasionalmente", "Regularmente")

order_5 <- function(x) {
    ordered(x, levels = c("1", "2", "3", "4", "5"))
}

likert_cols <- c(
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
    "Informacion_necesidad"
)
base2[likert_cols] <- lapply(base2[likert_cols], order_5)

binary_cols <- c(names(Caracteristicas), names(Informarse), names(Retroalimentacion))
base2[binary_cols] <- lapply(base2[binary_cols], as.factor)

base2$Web <- factor(base2$Web, levels = c(0, 1))

base2$Anos_ucr <- ifelse(base2$Anos_ucr <= 7, base2$Anos_ucr, 8)
base2$Anos_ucr <- as.ordered(base2$Anos_ucr)

# Resultado MICE
summary(base2)
imp <- mice(base2, m = 5, seed = 555)
base3 <- complete(imp)
summary(base3)

# PCA
pca_cols <- c(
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
    "Comprension_funcionamiento"
)
basepca <- base3[, pca_cols]
basepca <- data.frame(lapply(basepca, as.numeric))

pca1 <- prcomp(basepca)

pca1$rotation
summary(pca1)
pca1$sdev**2

# Rotacion
n <- 5
pca.rot <- GPFoblq(pca1$rotation[, 1:n])
summary(pca.rot)

# Cronbach
cronbach.alpha(basepca[, 1:2])
cronbach.alpha(basepca[, 3:4])
cronbach.alpha(basepca[, 6:9])
cronbach.alpha(basepca[, 10:11])

# SEM
modelo <- "
frecuencia=~ NA*Frecuencia_adecuada+Cumple_horarios

paradas=~ NA*Paradas_bien_distribuidas+Paradas_suficientes

seguridad=~Seguridad_bus+Seguridad_paradas+Limpieza_bus+ Atencion_personal

informacion=~NA*Informacion+Comprension_funcionamiento

frecuencia~~1*frecuencia
paradas~~1*paradas
informacion~~1*informacion
"
fit01 <- sem(modelo, data = base3)
summary(fit01, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)
fit.windices <- c("cfi", "tli", "gfi", "agfi", "rmsea", "srmr", "wrmr")
fitMeasures(fit01, fit.windices)

base.num <- data.frame(lapply(base3, as.numeric))
base.num$Finca2 <- as.numeric(base3$Finca == "Finca_2")
base.num$Finca3 <- as.numeric(base3$Finca == "Finca_3")
base.num$Masculino <- as.numeric(base3$Genero == "Masculino")
base.num$NB_otro <- as.numeric(base3$Genero == "NB_Otros")

modelo2 <- "
frecuencia=~ NA*Frecuencia_adecuada+Cumple_horarios

paradas=~ NA*Paradas_bien_distribuidas+Paradas_suficientes

seguridad=~Seguridad_bus+Seguridad_paradas+Limpieza_bus+ Atencion_personal

informacion=~NA*Informacion+Comprension_funcionamiento

frecuencia~~1*frecuencia
paradas~~1*paradas
informacion~~1*informacion

informacion~paradas
frecuencia~ informacion+paradas
Satisfaccion_servicio ~ frecuencia+paradas+seguridad+Accesible
"

fit02 <- sem(modelo2, data = base.num)
summary(fit02, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)
fit.windices <- c("cfi", "tli", "gfi", "agfi", "rmsea", "srmr")
chisq.df <- fitMeasures(fit02, fit.measures = "chisq") / fitMeasures(fit02, fit.measures = "df")
fitMeasures(fit02, fit.windices)
chisq.df

modelo3 <- "
frecuencia=~ NA*Frecuencia_adecuada+Cumple_horarios

paradas=~ NA*Paradas_bien_distribuidas+Paradas_suficientes

seguridad=~Seguridad_bus+Seguridad_paradas+Limpieza_bus+ Atencion_personal

informacion=~NA*Informacion+Comprension_funcionamiento

frecuencia~~1*frecuencia
paradas~~1*paradas
informacion~~1*informacion

## Regresion ##

informacion~ paradas+Anos_ucr+Finca2
frecuencia~ informacion+paradas+Finca2+Rol
Satisfaccion_servicio ~ frecuencia+paradas+seguridad+Accesible

"

fit03 <- sem(modelo3, data = base.num)
summary(fit03, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)
fit.windices <- c("cfi", "tli", "gfi", "agfi", "rmsea", "srmr")
chisq.df <- fitMeasures(fit03, fit.measures = "chisq") / fitMeasures(fit03, fit.measures = "df")
fitMeasures(fit03, fit.windices)
chisq.df

base3$ucr_anos <- as.numeric(base3$Anos_ucr)
base3$Finca2 <- as.numeric(ifelse(base3$Finca == "Finca_2", 1, 0))
base3$Finca3 <- as.numeric(ifelse(base3$Finca == "Finca_3", 1, 0))

base3$Masculino <- as.numeric(ifelse(base3$Genero == "Masculino", 1, 0))
base3$NB_otro <- as.numeric(ifelse(base3$Genero == "NB_Otros", 1, 0))
base3[binary_cols] <- lapply(base3[binary_cols], as.numeric)

modelo4 <- "
frecuencia=~ NA*Frecuencia_adecuada+Cumple_horarios

paradas=~ NA*Paradas_bien_distribuidas+Paradas_suficientes

seguridad=~Seguridad_bus+Seguridad_paradas+Limpieza_bus+ Atencion_personal

informacion=~NA*Informacion+Comprension_funcionamiento

frecuencia~~1*frecuencia
paradas~~1*paradas
informacion~~1*informacion

## Regresion ##
informacion~Finca3+Chat+Telefonia+Buzon

seguridad~informacion+NB_otro
frecuencia~informacion+Finca2+Masculino
paradas~informacion+ucr_anos+Finca2+Masculino+Iluminacion_adecuada+Techo_o_estructura_que_ofrezca_proteccion_contra_elementos+Tomacorrientes_para_conectar_dispositivos_electronicos
Satisfaccion_servicio~ frecuencia+seguridad+paradas


"
fit01 <- sem(modelo4, data = base3)
summary(fit01, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)
fit.windices <- c("cfi", "tli", "gfi", "agfi", "rmsea", "srmr", "wrmr")
fitMeasures(fit01, fit.windices)

modelo4 <- "
frecuencia=~ NA*Frecuencia_adecuada+Cumple_horarios

paradas=~ NA*Paradas_bien_distribuidas+Paradas_suficientes

seguridad=~Seguridad_bus+Seguridad_paradas+Limpieza_bus+ Atencion_personal

informacion=~NA*Informacion+Comprension_funcionamiento

frecuencia~~1*frecuencia
paradas~~1*paradas
informacion~~1*informacion

## Regresion ##

seguridad~informacion
frecuencia~informacion
paradas~informacion
Satisfaccion_servicio~ frecuencia+seguridad+paradas


"
fit01 <- sem(modelo4, data = base3)
summary(fit01, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)
fit.windices <- c("cfi", "tli", "gfi", "agfi", "rmsea", "srmr", "wrmr")
fitMeasures(fit01, fit.windices)
