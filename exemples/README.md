# Fotos d'exemple

Tres fotos de la partició de **test** (no s'han fet servir mai per entrenar ni per triar paràmetres), amb densitats de
peces diferents, per provar la demostració sense descarregar el dataset:

| Fitxer | Fitxer original del dataset | Peces anotades |
|---|---|---|
| `G091_IMG095.jpg` | `G091_IMG095_jpg.rf.33978615cba438bcc215501cc04648eb.jpg` | 13 (densitat baixa) |
| `G099_IMG059.jpg` | `G099_IMG059_jpg.rf.34839b930c72d6788c135392f0319333.jpg` | 22 (densitat mitjana) |
| `G091_IMG008.jpg` | `G091_IMG008_jpg.rf.44b5a2682cd87317add8b4993fa3c8c5.jpg` | 32 (totes les peces, densitat alta) |

Des de l'arrel del repositori:

```
python -m CODI.integracio.analitzar_tauler exemples/G099_IMG059.jpg --sortida G099_IMG059_analisi.png
```

`resultat_G099_IMG059.jpg` és la figura que genera aquesta ordre (foto amb el tauler i les deteccions, vista
rectificada i matriu 8 × 8).

## Atribució

Les fotos són del dataset *New Dataset* (versió 2), publicat a Roboflow Universe per un usuari de Roboflow:
https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2. Es distribueixen sota la llicència
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
S'han copiat sense cap modificació; només se n'ha escurçat el nom del fitxer. La figura `resultat_G099_IMG059.jpg` és
una obra derivada (la foto amb les prediccions del nostre sistema superposades) i es distribueix amb la mateixa
llicència.
