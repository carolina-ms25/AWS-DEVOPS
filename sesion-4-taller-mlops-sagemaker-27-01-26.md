### **Sesion 4 - Taller: Despliegue de Modelos de IA con AWS SageMaker y Hugging Face**

**Objetivo del Taller:**
En este taller, aprenderás el flujo de trabajo fundamental de MLOps para desplegar un modelo de Machine Learning. Configuraremos un entorno de desarrollo profesional en AWS SageMaker, tomaremos un modelo de análisis de sentimiento pre-entrenado de la popular plataforma Hugging Face, y lo desplegaremos como un endpoint de inferencia seguro y escalable. Al finalizar, serás capaz de enviar texto a tu propio servicio de IA y recibir predicciones en tiempo real.
---

### **Parte 1: Configuración del Entorno de SageMaker**

Nuestro primer objetivo es preparar el espacio de trabajo en la nube. En SageMaker, esto implica crear un "Dominio", que actúa como nuestro centro de operaciones de ML, y un "Perfil de Usuario" para acceder a las herramientas de desarrollo.

**Paso 1: Crear un Dominio de SageMaker**
1.  Ingresa a la consola de administración de AWS.
2.  En la barra de búsqueda de servicios, escribe **"Amazon SageMaker AI"** y selecciónalo.
3.  En el menú de navegación de la izquierda, busca la sección **"Admin configurations"** y haz clic en **"Domains"**.
4.  Haz clic en el botón **"Create domain"**.
5.  Para simplificar la configuración, selecciona **"Quick setup"**. Esta opción creará automáticamente los roles de IAM y la configuración de red necesarios con las mejores prácticas de AWS.
6.  Haz clic en **"Submit"**. El proceso de creación tardará unos minutos. Sabrás que ha terminado cuando el estado del dominio cambie a **"Ready"**.

**Paso 2: Crear un Perfil de Usuario**
Ahora que tenemos el dominio, necesitamos un perfil de usuario para poder lanzar nuestro entorno de desarrollo.
1.  Una vez que el dominio esté en estado "Ready", haz clic en su nombre para ver los detalles.
2.  Dentro de la página de detalles del dominio, busca y haz clic en la pestaña **"User profiles"**.
3.  Haz clic en el botón azul **"Add user"**.
4.  Aparecerá un asistente de configuración:
    *   **General settings:** Asigna un nombre al usuario (puedes usar el nombre por defecto). Verifica que haya un **Execution role** seleccionado. El que se creó con el dominio debería aparecer automáticamente. Haz clic en **"Next"**.
    *   **Studio settings:** Puedes dejar las configuraciones de las aplicaciones como Code Editor y MLFlow con sus valores por defecto. Haz clic en **"Next"**.
    *   **Data and storage settings:** Mantén la opción por defecto **"Inherit settings from domain"**. Esto asegura que tu espacio de trabajo utilice el almacenamiento compartido configurado para el dominio. Haz clic en **"Next"**.
    *   **Review and create:** Revisa el resumen de tu configuración y haz clic en **"Submit"** para finalizar la creación del perfil. (Si aparece un mensaje en rojo en la parte superior y luego desaparece, es un comportamiento normal en esta configuración)

---

### **Parte 2: Lanzamiento del Entorno de Desarrollo (SageMaker Studio)**

SageMaker Studio es un Entorno de Desarrollo Integrado (IDE) basado en la web que centraliza todas las herramientas necesarias para el Machine Learning.

**Paso 3: Lanzar SageMaker Studio**
1.  En la pestaña "User profiles", verás el usuario que acabas de crear.
2.  Selecciónalo y haz clic en el botón **"Launch"**. En el menú desplegable que aparece, elige **"Studio"**.
3.  La primera vez que inicies Studio, puede tardar unos minutos en prepararse.

**Paso 4: Crear un Espacio de JupyterLab**
Dentro de Studio, trabajaremos en "Spaces", que son entornos de desarrollo persistentes.
1.  Una vez que SageMaker Studio haya cargado, verás una interfaz de bienvenida. En el panel izquierdo, bajo la sección "Applications", haz clic en el icono de **JupyterLab**.
2.  En la página principal de JupyterLab, busca y haz clic en el botón **"+ Create JupyterLab space"**.
3.  Aparecerá una ventana emergente:
    *   **Name:** Dale un nombre descriptivo a tu espacio, como `mi-espacio-mlops`.
    *   **Sharing:** Deja la opción **"Private"** seleccionada.
4.  Haz clic en **"Create space"**.
5.  El sistema comenzará a crear tu espacio. Verás el estado "Starting". Espera a que el estado cambie a **"Running"**.
6.  Una vez que esté "Running", haz clic en el botón **"Open JupyterLab"**. Se abrirá una nueva pestaña con la interfaz clásica de JupyterLab, lista para que empecemos a codificar.

---

### **Parte 3: Despliegue Programático de un Modelo**

¡Es hora de la acción! Usaremos un notebook de Jupyter para escribir y ejecutar el código que desplegará nuestro modelo.

**Paso 5: Preparar el Notebook**
1.  Dentro de la interfaz de JupyterLab, verás una pestaña llamada "Launcher".
2.  En la sección "Notebook", haz clic en el icono de **"Python 3 (ipykernel)"**. Esto creará y abrirá un nuevo archivo de notebook en blanco.

**Paso 6: Instalar las Dependencias Necesarias**
En la primera celda del notebook, escribe y ejecuta el siguiente código para instalar la librería de Hugging Face. El `-q` es para una instalación "silenciosa".
```python
!pip install transformers
```
En una segunda celda, asegúrate de tener la última versión del SDK de SageMaker.
```python
!pip install sagemaker -U
```

**Paso 7: Escribir el Código de Despliegue**
Ahora, en una nueva celda, vamos a pegar y ejecutar el código principal. Este código le dice a SageMaker que descargue un modelo específico de Hugging Face, lo empaquete en un contenedor y lo despliegue en un servidor listo para recibir peticiones.


Ejecuta cada celda (presionando `Shift + Enter`). Verás el mensaje "Iniciando el despliegue...". Durante el despliegue, la celda mostrará un asterisco `[*]` y verás guiones y puntos en la salida.

Copia y pega el siguiente código en una celda:
```python
import sagemaker
import boto3
from sagemaker.huggingface import HuggingFaceModel

try:
	role = sagemaker.get_execution_role()
except ValueError:
	iam = boto3.client('iam')
	role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']

# Hub Model configuration. https://huggingface.co/models
hub = {
	'HF_MODEL_ID':'cardiffnlp/twitter-roberta-base-sentiment-latest',
	'HF_TASK':'text-classification'
}

# create Hugging Face Model Class
huggingface_model = HuggingFaceModel(
	transformers_version='4.51.3',
	pytorch_version='2.6.0',
	py_version='py312',
	env=hub,
	role=role, 
)
```

ESTE COMANDO SOLO EJECUTALO UNA VEZ
```python
# deploy model to SageMaker Inference
predictor = huggingface_model.deploy(
	initial_instance_count=1, # number of instances
	instance_type='ml.m5.xlarge' # ec2 instance type
)
```

Con este comando podrás validar el uso del módelo
```python
predictor.predict({
	"inputs": "I like you. I love you",
})
```

---

### **Parte 4: Probar y Verificar el Endpoint**

Si la celda anterior se ejecutó sin errores, ¡felicidades! Has desplegado tu modelo. Ahora vamos a probarlo.

**Paso 8: Realizar Predicciones (Inferencia)**
El objeto `predictor` que creamos está ahora conectado a tu endpoint activo. Podemos usarlo para enviarle datos.
1.  En una nueva celda, prueba con una frase positiva:
    ```python
    predictor.predict({
        "inputs": "I am so happy to learn MLOps with AWS SageMaker!",
    })
    ```
    La salida debería ser algo similar a `[{'label': 'positive', 'score': 0.9...}]`.

2.  Ahora, prueba con una frase negativa en otra celda:
    ```python
    predictor.predict({
        "inputs": "I am upset, because my favorite soccer team lost.",
    })
    ```
    La salida debería ser `[{'label': 'negative', 'score': 0.9...}]`.

**Paso 9 (Opcional pero recomendado): Verificar en la Consola de AWS**
Es una buena práctica ver los recursos que tu código ha creado.
1.  Vuelve a la pestaña de la consola de AWS.
2.  Navega a **Amazon SageMaker**.
3.  En el menú de la izquierda, ve a **Inference -> Endpoints**.
4.  Verás en la lista un nuevo endpoint con un nombre largo (ej. `huggingface-pytorch-inference-2025...`). Su estado debe ser **"InService"**, lo que confirma que está activo y listo para recibir peticiones.

---

### **Parte 5: Limpieza de Recursos (Paso Esencial)**

**¡MUY IMPORTANTE!** Los endpoints de SageMaker activos incurren en costos por cada hora que están en funcionamiento. Es crucial eliminarlos cuando termines de usarlos.

**Paso 10: Eliminar el Endpoint**
La forma más sencilla es hacerlo directamente desde el notebook.
1.  Vuelve a tu notebook de JupyterLab.
2.  En una nueva celda, ejecuta el siguiente comando:
    ```python
    predictor.delete_endpoint()
    print("Endpoint eliminado.")
    ```
3.  Esto enviará una solicitud a AWS para destruir el endpoint. El proceso de eliminación puede tardar unos minutos. Puedes verificar en la consola de AWS (en la sección de Endpoints) que desaparece de la lista.

**Paso 11: Detener el Espacio de JupyterLab**
El espacio de JupyterLab también utiliza una instancia de cómputo que tiene un costo.
1.  Guarda tu notebook.
2.  Vuelve a la pestaña principal de SageMaker Studio (donde creaste el espacio).
3.  En la sección de JupyterLab, busca tu espacio (`mi-espacio-mlops`).
4.  Haz clic en el botón **"Stop"** para apagar la instancia de cómputo. El espacio seguirá existiendo, pero no generará costos mientras esté detenido.
5.  Si deseas eliminar el space: Abre: **Doamin**, ve a **Space Management**, seleccionar el space y darle click al botón naranja: **Delete**