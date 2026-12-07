import csv

import config

HECHOS = {
    "geografia": [
        ("Lima", "es la capital de Perú", "es la capital de Chile"),
        ("París", "es la capital de Francia", "es la capital de Italia"),
        ("Tokio", "es la capital de Japón", "es la capital de China"),
        ("Madrid", "es la capital de España", "es la capital de Portugal"),
        ("El río Amazonas", "está en Sudamérica", "está en Europa"),
        ("El Sahara", "es un desierto de África", "es un desierto de Oceanía"),
        ("El Everest", "es la montaña más alta", "es el río más largo"),
        ("Machu Picchu", "está en Perú", "está en Bolivia"),
        ("El volcán Misti", "está cerca de Arequipa", "está cerca de Lima"),
        ("La Antártida", "está cubierta de hielo", "está cubierta de arena"),
        ("Buenos Aires", "es la capital de Argentina", "es la capital de Uruguay"),
        ("Bogotá", "es la capital de Colombia", "es la capital de Venezuela"),
        ("Santiago", "es la capital de Chile", "es la capital de Bolivia"),
        ("Quito", "es la capital de Ecuador", "es la capital de Colombia"),
        ("Berlín", "es la capital de Alemania", "es la capital de Austria"),
        ("Roma", "es la capital de Italia", "es la capital de Grecia"),
        ("Canberra", "es la capital de Australia", "es la capital de Nueva Zelanda"),
        ("El lago Titicaca", "está entre Perú y Bolivia", "está entre Chile y Argentina"),
        ("El río Nilo", "está en África", "está en Asia"),
        ("Groenlandia", "está cubierta en gran parte por hielo", "está cubierta en gran parte por selva"),
        ("Brasil", "es el país más grande de Sudamérica", "es el país más pequeño de Sudamérica"),
        ("El océano Pacífico", "es el océano más grande", "es el océano más pequeño"),
        ("Los Andes", "son una cordillera de Sudamérica", "son una cordillera de África"),
        ("Cusco", "está en Perú", "está en Ecuador"),
        ("El canal de Panamá", "une el océano Atlántico con el Pacífico", "une el océano Índico con el Ártico"),
    ],
    "ciencia": [
        ("El agua", "hierve a cien grados Celsius", "hierve a veinte grados Celsius"),
        ("El Sol", "es una estrella", "es un planeta"),
        ("La Luna", "orbita la Tierra", "orbita Marte"),
        ("El hielo", "es agua en estado sólido", "es agua en estado gaseoso"),
        ("La gravedad", "atrae los objetos al suelo", "empuja los objetos al cielo"),
        ("La luz", "viaja más rápido que el sonido", "viaja más lento que el sonido"),
        ("El oxígeno", "es un gas a temperatura ambiente", "es un metal sólido"),
        ("El hidrógeno", "es el elemento más abundante", "es el elemento más pesado"),
        ("El diamante", "está hecho de carbono", "está hecho de queso"),
        ("El cobre", "conduce la electricidad", "aísla la electricidad"),
        ("La molécula de agua", "está formada por hidrógeno y oxígeno", "está formada por carbono y nitrógeno"),
        ("El símbolo químico del oro", "es Au", "es Ag"),
        ("El símbolo químico del hierro", "es Fe", "es Hi"),
        ("La Tierra", "gira alrededor del Sol", "gira alrededor de la Luna"),
        ("Marte", "es conocido como el planeta rojo", "es conocido como el planeta azul"),
        ("Júpiter", "es el planeta más grande del sistema solar", "es el planeta más pequeño del sistema solar"),
        ("El sonido", "necesita un medio para propagarse", "se propaga mejor en el vacío"),
        ("El mercurio", "es un metal líquido a temperatura ambiente", "es un gas a temperatura ambiente"),
        ("Un imán", "atrae el hierro", "atrae la madera"),
        ("El dióxido de carbono", "es un gas", "es un metal"),
        ("Un átomo de helio", "tiene dos protones", "tiene diez protones"),
        ("La luz", "recorre unos trescientos mil kilómetros por segundo", "recorre unos trescientos kilómetros por hora"),
        ("El cero absoluto", "es la temperatura más baja posible", "es la temperatura más alta posible"),
        ("El vidrio", "se fabrica principalmente con arena", "se fabrica principalmente con madera"),
        ("La sal de mesa", "es cloruro de sodio", "es cloruro de oro"),
    ],
    "biologia": [
        ("El corazón", "bombea sangre", "bombea aire"),
        ("Las plantas", "realizan la fotosíntesis", "se alimentan de carne"),
        ("Los pingüinos", "son aves", "son reptiles"),
        ("Las ballenas", "son mamíferos", "son peces"),
        ("Las arañas", "tienen ocho patas", "tienen doce patas"),
        ("El murciélago", "es un mamífero que vuela", "es un tipo de pájaro"),
        ("La miel", "la producen las abejas", "la producen las hormigas"),
        ("Los gatos", "son felinos", "son caninos"),
        ("La piel", "es el órgano más grande", "es un órgano interno diminuto"),
        ("El guepardo", "es el animal terrestre más rápido", "es el animal más lento"),
        ("Los humanos", "tienen veintitrés pares de cromosomas", "tienen cien pares de cromosomas"),
        ("Los delfines", "respiran aire con pulmones", "respiran con branquias"),
        ("Las mariposas", "pasan por la etapa de oruga", "pasan por la etapa de renacuajo"),
        ("Las ranas", "son anfibios", "son mamíferos"),
        ("Los tiburones", "son peces", "son mamíferos"),
        ("La sangre", "transporta oxígeno", "transporta luz solar"),
        ("Los pulmones", "sirven para respirar", "sirven para digerir"),
        ("El cerebro", "controla el sistema nervioso", "controla la fotosíntesis"),
        ("Las serpientes", "son reptiles", "son anfibios"),
        ("Los insectos", "tienen seis patas", "tienen diez patas"),
        ("Las vacas", "son herbívoras", "son carnívoras"),
        ("El ADN", "contiene la información genética", "contiene el oxígeno de la sangre"),
        ("Las abejas", "polinizan las flores", "polinizan las rocas"),
        ("El esqueleto humano adulto", "tiene alrededor de doscientos seis huesos", "tiene alrededor de cincuenta huesos"),
        ("Los cactus", "almacenan agua en sus tallos", "necesitan mucha agua cada día"),
    ],
    "matematica": [
        ("Un triángulo", "tiene tres lados", "tiene cuatro lados"),
        ("Un cuadrado", "tiene cuatro lados iguales", "tiene tres lados redondos"),
        ("Un círculo", "tiene trescientos sesenta grados", "tiene ciento ochenta grados"),
        ("El número ocho", "es un número par", "es un número impar"),
        ("Cien", "es mayor que cincuenta", "es menor que cincuenta"),
        ("Un minuto", "tiene sesenta segundos", "tiene cien segundos"),
        ("Una docena", "equivale a doce unidades", "equivale a quince unidades"),
        ("Un siglo", "tiene cien años", "tiene diez años"),
        ("El sistema binario", "usa los dígitos cero y uno", "usa los dígitos ocho y nueve"),
        ("Un año bisiesto", "tiene trescientos sesenta y seis días", "tiene trescientos días"),
        ("Dos más dos", "es igual a cuatro", "es igual a cinco"),
        ("Siete por ocho", "es igual a cincuenta y seis", "es igual a cuarenta y ocho"),
        ("La raíz cuadrada de ochenta y uno", "es nueve", "es ocho"),
        ("El número siete", "es un número primo", "es un número par"),
        ("Un hexágono", "tiene seis lados", "tiene ocho lados"),
        ("Una hora", "tiene sesenta minutos", "tiene cien minutos"),
        ("Un kilómetro", "tiene mil metros", "tiene cien metros"),
        ("La suma de los ángulos de un triángulo", "es ciento ochenta grados", "es trescientos sesenta grados"),
        ("Un ángulo recto", "mide noventa grados", "mide cuarenta y cinco grados"),
        ("El número pi", "es aproximadamente tres coma catorce", "es exactamente tres"),
        ("La mitad de cien", "es cincuenta", "es veinte"),
        ("Un número multiplicado por cero", "da cero", "da uno"),
        ("Una semana", "tiene siete días", "tiene diez días"),
        ("Un litro", "tiene mil mililitros", "tiene cien mililitros"),
        ("El cubo de dos", "es ocho", "es seis"),
    ],
    "cultura": [
        ("La Gran Muralla", "está en China", "está en Alemania"),
        ("La Torre Eiffel", "está en París", "está en Londres"),
        ("Las pirámides de Guiza", "están en Egipto", "están en Canadá"),
        ("Einstein", "fue un físico", "fue un pintor"),
        ("La penicilina", "la descubrió Fleming", "la descubrió Newton"),
        ("El piano", "es un instrumento musical", "es una fruta tropical"),
        ("El ajedrez", "se juega en un tablero", "se juega con dados"),
        ("Australia", "es un país y un continente", "es un país de Europa"),
        ("El petróleo", "es un combustible fósil", "es un recurso renovable diario"),
        ("El alfabeto español", "tiene la letra eñe", "tiene solo diez letras"),
        ("Cervantes", "escribió Don Quijote", "escribió Hamlet"),
        ("Shakespeare", "escribió Romeo y Julieta", "escribió Cien años de soledad"),
        ("García Márquez", "escribió Cien años de soledad", "escribió La Odisea"),
        ("Mario Vargas Llosa", "fue un escritor peruano", "fue un escritor japonés"),
        ("Leonardo da Vinci", "pintó la Mona Lisa", "pintó La noche estrellada"),
        ("Picasso", "fue un pintor español", "fue un pintor chino"),
        ("Beethoven", "fue un compositor", "fue un astronauta"),
        ("Cristóbal Colón", "llegó a América en mil cuatrocientos noventa y dos", "llegó a América en mil novecientos noventa y dos"),
        ("Neil Armstrong", "fue el primer hombre en pisar la Luna", "fue el primer hombre en pisar Marte"),
        ("El Coliseo", "está en Roma", "está en Madrid"),
        ("La Estatua de la Libertad", "está en Nueva York", "está en Lima"),
        ("El fútbol", "se juega con once jugadores por equipo", "se juega con tres jugadores por equipo"),
        ("Los Juegos Olímpicos", "se celebran cada cuatro años", "se celebran cada año"),
        ("El Taj Mahal", "está en la India", "está en México"),
        ("La guitarra", "es un instrumento de cuerda", "es un instrumento de viento"),
    ],
}


def generar_oraciones():
    oraciones = []
    for topico, hechos in HECHOS.items():
        for numero_hecho, (sujeto, predicado_correcto, predicado_incorrecto) in enumerate(hechos):
            variantes = [
                (f"{sujeto} {predicado_correcto}.", 1, +1),
                (f"{sujeto} no {predicado_correcto}.", 0, -1),
                (f"{sujeto} {predicado_incorrecto}.", 0, +1),
                (f"{sujeto} no {predicado_incorrecto}.", 1, -1),
            ]
            for texto, etiqueta, polaridad in variantes:
                oraciones.append(dict(texto=texto, etiqueta=etiqueta, polaridad=polaridad,
                                      topico=topico, hecho=f"{topico}_{numero_hecho:02d}"))
    return oraciones


def main():
    oraciones = generar_oraciones()
    textos = [oracion["texto"] for oracion in oraciones]
    assert len(textos) == len(set(textos)), "hay oraciones repetidas"
    assert not any(" no no " in texto for texto in textos), "hay una doble negación"

    ruta_salida = config.DIR_DATOS / "oraciones_vf.csv"
    with open(ruta_salida, "w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(oraciones[0].keys()))
        escritor.writeheader()
        escritor.writerows(oraciones)

    total_hechos = sum(len(hechos) for hechos in HECHOS.values())
    total_verdaderas = sum(oracion["etiqueta"] for oracion in oraciones)
    print(f"{total_hechos} hechos -> {len(oraciones)} oraciones "
          f"({total_verdaderas} verdaderas, {len(oraciones) - total_verdaderas} falsas)")
    for topico, hechos in HECHOS.items():
        print(f"  {topico:11s} {len(hechos)} hechos, {4 * len(hechos)} oraciones")
    print(f"Guardado en: {ruta_salida}")


if __name__ == "__main__":
    main()
