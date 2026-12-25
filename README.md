# Kurimoto Navigator 0.9.0 [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25613292.svg)](https://doi.org/10.5281/zenodo.25613292)

**Extensión de 3D Slicer para investigación académica en navegación endoluminal virtual y trazado bronquial tomográfico. No validada para uso clínico. No utilizar para guiar biopsias, broncoscopias ni tratamientos.**

[Instalación](#instalación) · [Limitaciones](#limitaciones) · [Citación](#citación) · [Plan de validación](docs/VALIDATION.md)

![Kurimoto Navigator — esquema de luz bronquial](platforms/linux/share/Slicer-5.12/KurimotoNavigator-icon.png)

Kurimoto Navigator es una extensión independiente que permite estudiar la anatomía bronquial derivada de la tomografía computarizada (TC) y explorar ejes geométricos candidatos hacia una diana pulmonar marcada por el usuario. Genera localmente vistas endoluminales, esquemas sincronizados y revisión tomográfica multiplanar. Su nombre reconoce el método de trazado bronquial descrito por Noriaki Kurimoto y Katsuhiko Morita.

**Desarrollado por Jaime Alberto Barreto Menéndez, neumólogo intervencionista, Hospital Universitario de Santander, Bucaramanga, Colombia.** La afiliación profesional no implica aval institucional. El proyecto tampoco está afiliado ni avalado por los autores del libro, su editorial o el proyecto 3D Slicer.

## Descargas

Se conservan sin modificaciones los instaladores de la versión 0.9.0, fechados el 21 de diciembre de 2026. Ambas variantes comparten el motor de inferencia, extracción de ejes y dibujo, con configuraciones propias de cada sistema operativo. No contienen estudios clínicos ni pesos de los modelos de IA.

| Sistema operativo | Paquete para 3D Slicer 5.12.4, revisión 34645, x86-64 |
| --- | --- |
| Ubuntu / Linux | [Descargar paquete tar.gz](installers/34645-linux-amd64-KurimotoNavigator-0.9.0-2026-12-21.tar.gz) |
| Windows | [Descargar paquete zip](installers/34645-win-amd64-KurimotoNavigator-0.9.0-2026-12-21.zip) |

[Sumas de verificación SHA-256](installers/SHA256SUMS.txt).

## Instalación

1. Instala [3D Slicer](https://www.slicer.org/) 5.12.4 (revisión 34645, 64 bits).
2. Descarga el instalador correspondiente al sistema operativo, sin descomprimirlo.
3. Abre el gestor de extensiones de Slicer (**Extensions Manager → Install from file**), selecciona el paquete y reinicia Slicer.
4. Abre Kurimoto Navigator y comprueba que se muestra la versión 0.9.0.
5. Si es necesario, pulsa **Configurar motor IA (primera instalación)**. La configuración verifica y descarga dependencias y el modelo externo de segmentación en un directorio local privado. Puede requerir conexión a internet, espacio de almacenamiento y tiempo. Utiliza una cuenta normal, no de administrador o root.
6. Carga una TC de tórax de cortes finos, marca la diana, prepara la revisión local y ejecuta el análisis. Revisa la máscara y la geometría propuesta sobre la TC original antes de explorar el visor virtual y el atlas.
7. Si el navegador no se abre automáticamente, busca el archivo HTML de navegación dentro de la carpeta local de resultados.

[Instrucciones para Linux](platforms/linux/LEEME-0.9.0.txt) · [Instrucciones para Windows](platforms/windows/LEEME-0.9.0.txt).

## Funcionalidades

- Marcación manual de la diana e inicialización traqueal opcional.
- Segmentación de la luz bronquial asistida por IA (modelo externo de TotalSegmentator/nnU-Net).
- Extracción experimental del eje y medición de la distancia a la diana.
- Reconstrucción endoluminal virtual de la luz predicha.
- Esquemas bronquiales sincronizados con las vistas, indicador del eje candidato y revisión tomográfica de estaciones.
- Pausa opcional en estaciones geométricas y anotaciones anatómicas locales.

## Limitaciones

La máscara predicha puede ser incompleta o incorrecta. La conectividad, identidad bronquial, orientación y proximidad de un eje a la diana no demuestran accesibilidad anatómica ni seguridad procedimental. El eje puede terminar antes de alcanzar la diana; el programa no reconstruye continuaciones no observadas. La punta roja representa un extremo estimado visible en la imagen, no necesariamente la lesión. Las vistas son superficies sintéticas, no imágenes endoscópicas reales. La máscara y la TC requieren revisión independiente. Esta versión es un prototipo de investigación, sin afirmaciones de rendimiento clínico. La instalación y compatibilidad pueden variar. Véase el [plan de validación](docs/VALIDATION.md).

## Privacidad y seguridad

El procesamiento está diseñado para ejecutarse localmente. La configuración inicial descarga dependencias y el modelo externo por internet. Las carpetas locales de casos contienen potencialmente datos clínicos sensibles. No compartas TC, DICOM, escenas, imágenes de pacientes, identificadores ni registros con información sensible en GitHub. Revisa cualquier registro antes de compartirlo.

## Organización del código

- `platforms/linux/`: código y metadatos exactos del paquete Linux.
- `platforms/windows/`: código y metadatos exactos del paquete Windows.
- `installers/`: instaladores congelados y sus sumas SHA-256.

Esta distribución aún no constituye una extensión lista para compilar y presentar al catálogo oficial de 3D Slicer. La siguiente fase de ingeniería comprende una compilación multiplataforma unificada, versionado reproducible, automatización de pruebas y revisión para el catálogo.

## Citación

Si utilizas este software con fines de investigación, cita el repositorio y la versión 0.9.0 (véase `CITATION.cff`). Cita también el método original y los proyectos externos pertinentes. Consulta las [referencias y dependencias](docs/REFERENCES.md).

## Comentarios y reporte de errores

Comunica problemas reproducibles, versión del sistema operativo y de Slicer, y mensajes de error sin datos sensibles. Utiliza ejemplos sintéticos cuando sea posible. La validación clínica y la utilización para decisiones asistenciales quedan fuera del alcance de esta versión.

## Cómo citar este software

Barreto Menéndez, J. A. (2026). *Kurimoto Navigator: software de navegación bronquial endoluminal virtual y trazado bronquial tomográfico* (versión 0.9.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25613292

## Contribuciones
Al enviar una contribución, usted declara que tiene derecho a hacerlo y autoriza a Jaime Alberto Barreto Menéndez, de forma gratuita, mundial e irrevocable, a usarla, modificarla, distribuirla y licenciarla, incluso comercialmente, como parte de Kurimoto Navigator. Usted conserva la autoría de su aporte.

## Contacto

Para consultas, sugerencias, colaboraciones o solicitudes de autorización
para uso comercial, puede comunicarse con el autor:

**Jaime Alberto Barreto Menéndez**

- WhatsApp: [+57 316 362 5862](https://wa.me/573163625862)
- Correo: [jaime.alberto.barreto.menendez@gmail.com](mailto:jaime.alberto.barreto.menendez@gmail.com)

Por favor, escriba en español. No envíe imágenes ni datos que permitan identificar pacientes.
