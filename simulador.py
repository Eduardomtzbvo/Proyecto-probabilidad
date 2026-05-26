# =========================================================
# PROYECTO SEGUNDO PARCIAL
# SIMULADOR DE DISTRIBUCIONES DE PROBABILIDAD
# =========================================================
# REQUISITOS:
# pip install numpy matplotlib scipy pandas
#
# EJECUCIÓN:
# python simulador.py
# =========================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.stats import (
    binom,
    poisson,
    geom,
    norm,
    uniform,
    expon
)

# =========================================================
# ESTILO DE GRAFICAS
# =========================================================

plt.style.use('ggplot')

# =========================================================
# FUNCION PARA MOSTRAR ESTADISTICAS
# =========================================================

def mostrar_estadisticas(
    datos,
    media_teorica,
    var_teorica,
    tamaño
):

    media_sim = np.mean(datos)

    # Varianza y desviación muestral
    var_sim = np.var(datos, ddof=1)
    desv_sim = np.std(datos, ddof=1)

    desv_teorica = np.sqrt(var_teorica)

    tabla = pd.DataFrame({

        "Concepto": [
            "Media",
            "Varianza",
            "Desviación estándar",
            "Tamaño de muestra"
        ],

        "Valor teórico": [
            round(media_teorica, 4),
            round(var_teorica, 4),
            round(desv_teorica, 4),
            tamaño
        ],

        "Valor simulado": [
            round(media_sim, 4),
            round(var_sim, 4),
            round(desv_sim, 4),
            tamaño
        ],

        "Diferencia": [
            round(abs(media_teorica - media_sim), 4),
            round(abs(var_teorica - var_sim), 4),
            round(abs(desv_teorica - desv_sim), 4),
            "-"
        ]
    })

    print("\n================================================")
    print("RESULTADOS")
    print("================================================")

    print(tabla)

    print("\nInterpretación:")
    print("A mayor tamaño de muestra, los valores")
    print("simulados tienden a aproximarse a los")
    print("valores teóricos.")
    print("Las diferencias observadas se deben")
    print("a la aleatoriedad de la simulación.")

    print("================================================\n")


# =========================================================
# FUNCION PARA GRAFICAS DISCRETAS
# =========================================================

def grafica_discreta(
    datos,
    x_teorico,
    valores_teoricos,
    titulo
):

    valores, frecuencias = np.unique(
        datos,
        return_counts=True
    )

    probabilidades = frecuencias / len(datos)

    plt.figure(figsize=(10, 6))

    # Barras simuladas
    plt.bar(
        valores,
        probabilidades,
        alpha=0.7,
        label="Simulación"
    )

    # Línea teórica
    plt.plot(
        x_teorico,
        valores_teoricos,
        'ro-',
        linewidth=2,
        label="Teórico"
    )

    plt.xticks(x_teorico)

    plt.title(titulo)
    plt.xlabel("Valores")
    plt.ylabel("Probabilidad")

    plt.legend()
    plt.grid(True)

    plt.show()
    plt.close()


# =========================================================
# FUNCION PARA GRAFICAS CONTINUAS
# =========================================================

def grafica_continua(
    datos,
    x,
    pdf,
    titulo
):

    plt.figure(figsize=(10, 6))

    plt.hist(
        datos,
        bins='auto',
        density=True,
        alpha=0.7,
        label="Simulación"
    )

    plt.plot(
        x,
        pdf,
        'r',
        linewidth=2,
        label="Teórico"
    )

    plt.title(titulo)
    plt.xlabel("Valores")
    plt.ylabel("Densidad")

    plt.legend()
    plt.grid(True)

    plt.show()
    plt.close()


# =========================================================
# DISTRIBUCION BINOMIAL
# =========================================================

def distribucion_binomial():

    print("\n--- DISTRIBUCIÓN BINOMIAL ---")

    try:

        n = int(input("Ingrese número de ensayos (n): "))
        p = float(input("Ingrese probabilidad de éxito (p): "))
        tamaño = int(input("Ingrese tamaño de muestra: "))

        if p < 0 or p > 1:
            print("ERROR: p debe estar entre 0 y 1")
            return

        if n <= 0 or tamaño <= 0:
            print("ERROR: valores mayores que 0")
            return

        datos = np.random.binomial(
            n,
            p,
            tamaño
        )

        media_teorica = n * p

        var_teorica = n * p * (1 - p)

        mostrar_estadisticas(
            datos,
            media_teorica,
            var_teorica,
            tamaño
        )

        x = np.arange(0, n + 1)

        pmf = binom.pmf(x, n, p)

        print("\nGenerando gráfica...")

        grafica_discreta(
            datos,
            x,
            pmf,
            "Distribución Binomial"
        )

    except:
        print("ERROR: entrada inválida")


# =========================================================
# DISTRIBUCION POISSON
# =========================================================

def distribucion_poisson():

    print("\n--- DISTRIBUCIÓN POISSON ---")

    try:

        lam = float(input("Ingrese lambda: "))
        tamaño = int(input("Ingrese tamaño de muestra: "))

        if lam <= 0 or tamaño <= 0:
            print("ERROR: valores mayores que 0")
            return

        datos = np.random.poisson(
            lam,
            tamaño
        )

        media_teorica = lam
        var_teorica = lam

        mostrar_estadisticas(
            datos,
            media_teorica,
            var_teorica,
            tamaño
        )

        x = np.arange(
            0,
            max(datos) + 1
        )

        pmf = poisson.pmf(x, lam)

        print("\nGenerando gráfica...")

        grafica_discreta(
            datos,
            x,
            pmf,
            "Distribución Poisson"
        )

    except:
        print("ERROR: entrada inválida")


# =========================================================
# DISTRIBUCION GEOMETRICA
# =========================================================

def distribucion_geometrica():

    print("\n--- DISTRIBUCIÓN GEOMÉTRICA ---")

    try:

        p = float(input("Ingrese probabilidad de éxito (p): "))
        tamaño = int(input("Ingrese tamaño de muestra: "))

        if p <= 0 or p > 1:
            print("ERROR: p debe estar entre 0 y 1")
            return

        if tamaño <= 0:
            print("ERROR: tamaño inválido")
            return

        datos = np.random.geometric(
            p,
            tamaño
        )

        media_teorica = 1 / p

        var_teorica = (1 - p) / (p ** 2)

        mostrar_estadisticas(
            datos,
            media_teorica,
            var_teorica,
            tamaño
        )

        limite = min(max(datos), 30)

        x = np.arange(1, limite + 1)

        pmf = geom.pmf(x, p)

        print("\nGenerando gráfica...")

        grafica_discreta(
            datos,
            x,
            pmf,
            "Distribución Geométrica"
        )

    except:
        print("ERROR: entrada inválida")


# =========================================================
# DISTRIBUCION NORMAL
# =========================================================

def distribucion_normal():

    print("\n--- DISTRIBUCIÓN NORMAL ---")

    try:

        mu = float(input("Ingrese media (μ): "))
        sigma = float(input("Ingrese desviación estándar (σ): "))
        tamaño = int(input("Ingrese tamaño de muestra: "))

        if sigma <= 0 or tamaño <= 0:
            print("ERROR: valores mayores que 0")
            return

        datos = np.random.normal(
            mu,
            sigma,
            tamaño
        )

        media_teorica = mu

        var_teorica = sigma ** 2

        mostrar_estadisticas(
            datos,
            media_teorica,
            var_teorica,
            tamaño
        )

        x = np.linspace(
            mu - 4 * sigma,
            mu + 4 * sigma,
            1000
        )

        pdf = norm.pdf(
            x,
            mu,
            sigma
        )

        print("\nGenerando gráfica...")

        grafica_continua(
            datos,
            x,
            pdf,
            "Distribución Normal"
        )

    except:
        print("ERROR: entrada inválida")


# =========================================================
# DISTRIBUCION UNIFORME
# =========================================================

def distribucion_uniforme():

    print("\n--- DISTRIBUCIÓN UNIFORME ---")

    try:

        a = float(input("Ingrese límite inferior (a): "))
        b = float(input("Ingrese límite superior (b): "))
        tamaño = int(input("Ingrese tamaño de muestra: "))

        if b <= a:
            print("ERROR: b debe ser mayor que a")
            return

        if tamaño <= 0:
            print("ERROR: tamaño inválido")
            return

        datos = np.random.uniform(
            a,
            b,
            tamaño
        )

        media_teorica = (a + b) / 2

        var_teorica = ((b - a) ** 2) / 12

        mostrar_estadisticas(
            datos,
            media_teorica,
            var_teorica,
            tamaño
        )

        x = np.linspace(a, b, 1000)

        pdf = uniform.pdf(
            x,
            a,
            b - a
        )

        print("\nGenerando gráfica...")

        grafica_continua(
            datos,
            x,
            pdf,
            "Distribución Uniforme"
        )

    except:
        print("ERROR: entrada inválida")


# =========================================================
# DISTRIBUCION EXPONENCIAL
# =========================================================

def distribucion_exponencial():

    print("\n--- DISTRIBUCIÓN EXPONENCIAL ---")

    try:

        lam = float(input("Ingrese lambda: "))
        tamaño = int(input("Ingrese tamaño de muestra: "))

        if lam <= 0:
            print("ERROR: lambda debe ser positiva")
            return

        if tamaño <= 0:
            print("ERROR: tamaño inválido")
            return

        datos = np.random.exponential(
            1 / lam,
            tamaño
        )

        media_teorica = 1 / lam

        var_teorica = 1 / (lam ** 2)

        mostrar_estadisticas(
            datos,
            media_teorica,
            var_teorica,
            tamaño
        )

        x = np.linspace(
            0,
            np.percentile(datos, 99),
            1000
        )

        pdf = expon.pdf(
            x,
            scale=1 / lam
        )

        print("\nGenerando gráfica...")

        grafica_continua(
            datos,
            x,
            pdf,
            "Distribución Exponencial"
        )

    except:
        print("ERROR: entrada inválida")


# =========================================================
# MENU PRINCIPAL
# =========================================================

def menu():

    while True:

        print("\n================================================")
        print("SIMULADOR DE DISTRIBUCIONES")
        print("================================================")

        print("1. Binomial")
        print("2. Poisson")
        print("3. Geométrica")
        print("4. Normal")
        print("5. Uniforme")
        print("6. Exponencial")
        print("7. Salir")

        opcion = input("\nSeleccione una opción: ")

        if opcion == "1":

            distribucion_binomial()

        elif opcion == "2":

            distribucion_poisson()

        elif opcion == "3":

            distribucion_geometrica()

        elif opcion == "4":

            distribucion_normal()

        elif opcion == "5":

            distribucion_uniforme()

        elif opcion == "6":

            distribucion_exponencial()

        elif opcion == "7":

            print("\nPrograma finalizado.")
            break

        else:

            print("\nOpción inválida.")


# =========================================================
# EJECUCION DEL PROGRAMA
# =========================================================

menu()