CASO 1  ·  TÉCNICAS DE ENSAMBLE

¿Qué reservas se van a cancelar? Bagging, Random Forest y Boosting para la gestión hotelera

Técnicas a aplicar: árbol de decisión (línea base), Bagging, Random Forest, AdaBoost y Gradient Boosting (LightGBM o XGBoost, opcional).

Ficha del caso

Dataset

Hotel Booking Demand

Fuente

Antonio, de Almeida y Nunes (2019), Data in Brief. Disponible en Kaggle ("Hotel booking demand") y en el repositorio TidyTuesday de GitHub.

Tamaño

119 390 reservas · 32 columnas: 40 060 del hotel resort y 79 330 del hotel de ciudad

Periodo y lugar

Reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, en dos hoteles de Portugal

Tarea

Clasificación binaria: ¿la reserva se cancelará?

Carga en Python

import pandas as pd

url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"

hoteles = pd.read_csv(url)

1. Contexto

En hotelería, una habitación que queda vacía por una cancelación de último minuto es ingreso perdido para siempre: esa noche no se puede volver a vender. Por eso los hoteles practican el overbooking: aceptan más reservas que habitaciones, apostando a que algunas se cancelarán. Si se equivocan y llegan todos, deben reubicar a un huésped en otro hotel, con costo económico y daño a la reputación.

Una cadena con un hotel resort y un hotel de ciudad en Portugal tiene más de un tercio de sus reservas canceladas. Su gerente de Revenue Management quiere un modelo que, al momento de recibir una reserva, estime la probabilidad de que se cancele. Con esa estimación decidirá cuánto overbooking aceptar, a quién pedir un depósito y a quién contactar antes de la llegada.

Su misión: auditar los datos, comparar un árbol de decisión con cuatro ensambles (Bagging, Random Forest, AdaBoost y Gradient Boosting) y recomendar una política de overbooking para cada hotel, con su costo esperado y sus riesgos.

2. Diccionario de datos

Cada fila es una reserva. Los datos son reales; se eliminaron los datos que identificaban al hotel y al cliente.

Variable

Tipo

Descripción

Valores o unidades

hotel

Categórica

Hotel de la reserva.

Resort Hotel, City Hotel

is_canceled

Binaria (objetivo)

¿La reserva fue cancelada?

1 = sí, 0 = no

lead_time

Numérica

Días entre la fecha en que se hizo la reserva y la fecha de llegada.

Días

arrival_date_year, _month, _week_number, _day_of_month

Fecha (4 columnas)

Año, mes, semana del año y día de llegada.

2015 a 2017; January a December; 1 a 53; 1 a 31

stays_in_weekend_nights

Numérica

Noches de fin de semana (sábado o domingo) de la estadía.

Número

stays_in_week_nights

Numérica

Noches de lunes a viernes de la estadía.

Número

adults, children, babies

Numérica (3 columnas)

Número de adultos, niños y bebés.

Número

meal

Categórica

Plan de comidas reservado.

BB = desayuno; HB = media pensión; FB = pensión completa; SC y Undefined = sin plan

country

Categórica

País de origen del huésped.

Código ISO de 3 letras (por ejemplo PRT, GBR, FRA)

market_segment

Categórica

Segmento de mercado.

Online TA, Offline TA/TO, Groups, Direct, Corporate, Complementary, Aviation, Undefined

distribution_channel

Categórica

Canal de distribución de la reserva.

TA/TO, Direct, Corporate, GDS, Undefined

is_repeated_guest

Binaria

¿El huésped ya se había alojado antes?

1 = sí, 0 = no

previous_cancellations

Numérica

Reservas anteriores del cliente que canceló.

Número

previous_bookings_not_canceled

Numérica

Reservas anteriores del cliente que no canceló.

Número

reserved_room_type

Categórica

Tipo de habitación reservada (código anonimizado).

Letras A a L, P

assigned_room_type

Categórica

Tipo de habitación asignada. Puede diferir de la reservada por razones operativas o pedido del huésped.

Letras A a L, P

booking_changes

Numérica

Cambios hechos a la reserva hasta el check-in o la cancelación.

Número

deposit_type

Categórica

Tipo de depósito para garantizar la reserva.

No Deposit; Non Refund (pago total, no reembolsable); Refundable (parcial)

agent

Identificador

Agencia de viajes que hizo la reserva.

Código numérico; vacío si no hubo agencia

company

Identificador

Empresa que hizo la reserva o paga.

Código numérico; vacío en la mayoría de filas

days_in_waiting_list

Numérica

Días en lista de espera antes de confirmar la reserva.

Días

customer_type

Categórica

Tipo de cliente.

Transient, Transient-Party, Contract, Group

adr

Numérica

Tarifa diaria promedio: total de cargos de alojamiento dividido entre las noches.

Euros por noche

required_car_parking_spaces

Numérica

Estacionamientos solicitados.

Número

total_of_special_requests

Numérica

Pedidos especiales (cama doble, piso alto, etc.).

Número

reservation_status

Categórica

Último estado de la reserva.

Canceled, Check-Out, No-Show

reservation_status_date

Fecha

Fecha en que se registró el último estado.

aaaa-mm-dd

Advertencias sobre los datos

Variables que delatan la respuesta. reservation_status coincide exactamente con is_canceled (Canceled y No-Show son cancelaciones; Check-Out no). Hay otras variables que solo se conocen después y deben detectar ustedes.

Filas repetidas. Hay miles de filas idénticas. Como no hay identificador de reserva, no es obvio si son duplicados o reservas distintas de un mismo grupo.

Valores raros. Existen reservas con 0 adultos, 0 niños y 0 bebés, una tarifa adr negativa y una tarifa de varios miles de euros.

Un dato que contradice la intuición. Las reservas con depósito no reembolsable se cancelan casi siempre. Antes de usar esa variable, piensen por qué.

Variables sensibles. country identifica la nacionalidad del huésped. Usarla para decidir condiciones de reserva tiene implicancias éticas.

3. Preguntas analíticas

Respondan las cinco preguntas en orden. Cada una combina un paso técnico con una decisión que deben justificar. No basta con mostrar el resultado del código: expliquen qué significa y qué harían con él.

Pregunta 1. Auditoría de los datos antes de modelar

Un modelo con datos mal preparados puede parecer excelente y no servir para nada.

Calculen la tasa de cancelación global y por hotel, y la exactitud de un modelo que siempre predice "no se cancela".

Identifiquen todas las variables que no se conocen al momento de la reserva. Revisen reservation_status, reservation_status_date, assigned_room_type y booking_changes, y decidan cuáles excluir.

Decidan qué hacer con las filas repetidas, las reservas sin huéspedes, los valores atípicos de adr y los vacíos de agent y company. Justifiquen cada decisión.

Para pensar: Las reservas "Non Refund" se cancelan casi siempre, aunque el huésped pierde su dinero. ¿Qué explicación de negocio o de registro de datos podría haber detrás?

Pregunta 2. Del árbol al Bagging

El árbol de decisión es fácil de explicar, pero inestable.

Entrenen un árbol sin límite de profundidad y otro con max_depth entre 4 y 8. Reporten AUC, recall y precisión de la clase "cancela".

Entrenen un BaggingClassifier con n_estimators de 10, 50, 100 y 300. Comparen la media y la desviación estándar del AUC en validación cruzada con la del árbol único.

Comparen la estimación out-of-bag con la de validación cruzada.

Para pensar: Si el árbol profundo tiene casi 100% de exactitud en entrenamiento, ¿qué les dice eso? ¿Por qué el promedio de muchos árboles así generaliza mejor?

Pregunta 3. Random Forest e importancia de variables

Random Forest agrega azar en las variables que mira cada corte.

Comparen Random Forest con max_features igual a 'sqrt', 0.5 y None (equivale a bagging).

Comparen la importancia por impureza con la importancia por permutación. Presten atención a country y agent, que tienen muchas categorías.

Interpreten las cinco variables más importantes en lenguaje de negocio.

Para pensar: ¿Por qué la importancia por impureza tiende a favorecer variables con muchas categorías? ¿Cuál de las dos importancias le mostrarían al gerente?

Pregunta 4. AdaBoost, Gradient Boosting y validación en el tiempo

El modelo se usará con reservas futuras, no con reservas mezcladas al azar.

Entrenen con las llegadas de 2015 y 2016, y prueben con las de 2017.

Entrenen AdaBoost y Gradient Boosting (y opcionalmente LightGBM). Grafiquen el AUC de entrenamiento y de validación frente al número de árboles y apliquen early stopping.

Comparen los cinco modelos con la validación temporal y con una aleatoria. ¿Cambia el ranking?

Para pensar: Si los modelos rinden peor en 2017 que en la validación aleatoria, ¿qué cambió en el negocio o en los datos?

Pregunta 5. Política de overbooking

El gerente no necesita un AUC: necesita saber cuántas habitaciones extra vender.

Supongan que una habitación vacía por cancelación cuesta el adr de la reserva, y que reubicar a un huésped cuesta 2 veces ese adr. Con el modelo elegido, elijan el umbral de probabilidad que minimiza el costo total por hotel.

Para una fecha de llegada de 2017, sumen las probabilidades de cancelación de sus reservas y comparen el número esperado de cancelaciones con el real.

Entrenen el modelo con y sin country. ¿Cuánto pierde el modelo sin esa variable? ¿Recomendarían pedir depósitos distintos según la nacionalidad?

Para pensar: ¿Deben tener el hotel resort y el de ciudad la misma política? ¿Qué diferencias en sus clientes lo justifican?

4. Entregables

Notebook (Python, Jupyter o Colab) que corra de principio a fin, con celdas de texto que expliquen cada decisión.

Informe ejecutivo de máximo 2 páginas dirigido a un gerente no técnico: hallazgos, recomendación y riesgos.

Respuesta escrita a cada una de las 5 preguntas analíticas, con las tablas o gráficos que la sustentan.

Tabla comparativa de los cinco modelos (validación temporal) y la política de overbooking propuesta para cada hotel.

5. Rúbrica de evaluación (0 a 15 puntos)

Cinco criterios de 3 puntos cada uno. En cada criterio se asigna el puntaje del nivel que mejor describe el trabajo: Avanzado = 3, Intermedio = 2, Básico = 1, y 0 si el criterio no se presenta.

Criterio

Avanzado (3 pts)

Intermedio (2 pts)

Básico (1 pt)

Auditoría y preparación de datos

Detecta y excluye todas las variables posteriores a la reserva con argumentos, decide con criterio sobre duplicados y atípicos, y explica la paradoja de Non Refund.

Excluye reservation_status y limpia los datos, pero no revisa otras variables posteriores o justifica poco sus decisiones.

Modela con variables que delatan la respuesta o sin revisar la calidad de los datos.

Aplicación de Bagging y Random Forest

Compara árbol, bagging y RF con validación cruzada y OOB, interpreta la reducción de varianza y contrasta importancia por impureza y por permutación.

Entrena los modelos y compara métricas, con una explicación general de por qué mejoran.

Entrena algún ensamble sin comparación sistemática.

Aplicación de Boosting

Compara AdaBoost y Gradient Boosting con curvas de aprendizaje y early stopping, y explica el efecto del learning rate.

Entrena ambos boostings y reporta métricas, con poco análisis de hiperparámetros.

Entrena un solo boosting con valores por defecto.

Validación y decisión

Usa validación temporal, compara con la aleatoria, elige un umbral con la matriz de costos y valida la predicción de cancelaciones por fecha.

Usa métricas adecuadas y elige un umbral, pero solo con validación aleatoria o sin validar por fecha.

Evalúa solo con exactitud o no llega a una decisión.

Recomendación, ética y comunicación

Propone una política diferenciada por hotel, cuantifica su beneficio, analiza el uso de country y la comunica con claridad.

Propone una política razonable y menciona la ética sin medir su efecto.

Recomendación genérica; no aborda variables sensibles.

Nivel global

Puntaje total

Qué significa

Avanzado

13 a 15

Domina las técnicas, compara con rigor y traduce los resultados en decisiones de negocio justificadas y críticas.

Intermedio

9 a 12

Aplica correctamente las técnicas y compara resultados, pero la interpretación o la validación son parciales.

Básico

0 a 8

Ejecuta parte de los modelos sin justificar decisiones; la interpretación es descriptiva o incompleta.

Referencias

Antonio, N., de Almeida, A. y Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

Kaggle: Hotel booking demand. https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand · TidyTuesday (2020-02-11): https://github.com/rfordatascience/tidytuesday

Breiman, L. (1996). Bagging predictors. Machine Learning. · Breiman, L. (2001). Random forests. Machine Learning.

Freund, Y. y Schapire, R. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. Journal of Computer and System Sciences. · Friedman, J. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics.
