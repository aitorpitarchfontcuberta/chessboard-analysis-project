---
titol: Anàlisi automàtica d'un tauler d'escacs
subtitol: Informe del projecte
assignatura: Processament d'Imatge i Vídeo (PIV) · Image and Video Processing Group, TSC
autors: Aitor Pitarch i Miquel Navarro
centre: ETSETB · Universitat Politècnica de Catalunya
curs: Curs 2026-2027
versio: Versió final
---

<!--
NOTES PER A QUI EDITI AQUEST FITXER (Claude Code):
- Aquest Markdown és la FONT de l'informe. El Word es genera amb:
    .venv\Scripts\python -m CODI.informe.generar_informe
  No editeu mai INFORME/informe.docx a mà.
- Escriviu en català, en primera persona del plural («hem fet», «hem decidit»), amb to didàctic:
  primer QUÈ hem fet, després PER QUÈ, i què n'hem après. Cada concepte nou té un requadre «Per entendre-ho» (línies amb >).
- Cada resultat ha de citar d'on surt: notebook i secció, p. ex. `NOTEBOOKS/01_preparacio_dades.ipynb` §5.3.
- Les figures es desen a RESULTATS/figures/ i s'insereixen amb ![peu](RESULTATS/figures/nom.png).
- Els números de l'informe s'han de copiar de les sortides reals dels notebooks, mai inventar-los.
- Versió final (fase 6): els requadres «Per entendre-ho» són a l'annex C i el seguiment per fases, a l'annex D.
  Si es canvia un resultat, cal revisar també la taula de comparacions (secció 5.10), l'annex B i INFORME/guia_oral.md.
-->

# Com llegir aquest informe

Aquest informe explica **què hem fet, per què ho hem fet així i què n'hem après** en el projecte d'anàlisi automàtica d'un tauler d'escacs. Segueix les vuit seccions que demana l'enunciat. La secció 5.10 resumeix en una taula les comparacions obligatòries, amb la xifra principal de cadascuna i la secció on s'explica.

El treball pràctic és en uns notebooks de Jupyter, un per etapa, que contenen el codi executat, les sortides i les figures. Cada resultat de l'informe cita el notebook i la secció d'on surt (per exemple, `NOTEBOOKS/05_integracio.ipynb` §7.3). Els notebooks també estan exportats en HTML a la carpeta `INFORME/`, per consultar-los sense executar-los. Aquest informe no repeteix el codi: n'explica el raonament i remet a la secció concreta del notebook on es pot veure cada resultat.

| Notebook | Contingut |
|---|---|
| `NOTEBOOKS/01_preparacio_dades.ipynb` | Etapa 1: lectura del dataset, mapatge d'etiquetes, exploració, particions i verificació de coordenades |
| `NOTEBOOKS/02_classificacio_peces.ipynb` | Etapa 2: CNN de classificació de peces |
| `NOTEBOOKS/03_localitzacio_tauler.ipynb` | Etapa 3: localització i rectificació del tauler (configuració inicial, variant, perfils i Fourier, valoració visual i localitzador per a l'etapa 5) |
| `NOTEBOOKS/04_deteccio_colab.ipynb` | Etapa 4: exportació i entrenament del detector a Google Colab (registre de l'entrenament, executat amb GPU) |
| `NOTEBOOKS/04_deteccio_peces.ipynb` | Etapa 4: avaluació del detector en local (inferència, mètriques pròpies, tria del llindar i de la NMS, test, errors i peces capturades) |
| `NOTEBOOKS/05_integracio.ipynb` | Etapa 5: punt de suport, filtratge espacial, CNN sobre les deteccions, sistema complet, assignació a caselles, matriu 8 × 8 i `analitzar_tauler` |

El codi reutilitzable que criden els notebooks és a la carpeta `CODI/` (un subpaquet per etapa) i els resultats que es conserven (partició, figures, models) són a `RESULTATS/`.

Els conceptes tècnics que fem servir (fuita de dades, homografia, IoU, NMS, punt de suport…) s'expliquen amb paraules senzilles als requadres «Per entendre-ho» de l'**annex C**; al text, una línia en cursiva indica on n'hi ha un. L'**annex A** és un glossari breu, l'**annex B** recull les preguntes que ens poden fer a l'oral amb la resposta que donaríem, i l'**annex D** conserva el seguiment per fases i el guió de la revisió intermèdia.

# 1. Objectiu i sistema proposat

L'objectiu del projecte és que, a partir d'una **fotografia** d'un tauler d'escacs, el sistema sigui capaç de:

1. localitzar el tauler (només la quadrícula de joc, sense el marc amb lletres i números);
2. detectar les peces que hi ha **sobre** el tauler;
3. reconèixer cada peça (tipus i color, és a dir, 12 classes);
4. construir una representació **8 × 8** de les caselles.

Hem dividit el problema en cinc etapes, tal com proposa l'enunciat. Cada etapa té una entrada i una sortida ben definides, de manera que es poden desenvolupar i avaluar per separat i, al final, encadenar-les.

| # | Etapa | Entrada | Sortida | Tècnica principal |
|---|---|---|---|---|
| 1 | Preparació de dades | Dataset COCO | Particions i etiquetes verificades | Anàlisi de dades |
| 2 | Classificació | Retall d'una peça | 12 probabilitats | CNN entrenada des de zero |
| 3 | Localització del tauler | Foto completa | 4 cantonades + vista rectificada | Processat clàssic (vores, Hough, homografia) |
| 4 | Detecció | Foto completa | Caixes «peça» + confiança | Detector preentrenat ajustat |
| 5 | Integració | Sortides de 2, 3 i 4 | Matriu 8 × 8 | Filtrat espacial + homografia |

*Per entendre-ho (annex C): per què separem detecció i classificació.*

L'esquema següent mostra com s'encadenen les etapes a l'etapa 5 (secció 4.4). La foto original entra a dues branques independents: la localització del tauler (etapa 3), que en dona les cantonades, la homografia H i una marca de fallada, i el detector (etapa 4), que en dona les caixes de les peces amb la seva confiança. Les dues branques s'ajunten al **punt de suport**: cada caixa es redueix a un punt de la seva base, que es porta a la vista rectificada amb H i decideix si la detecció és sobre el tauler. Les caixes conservades es retallen **de la foto original** i passen per la CNN (etapa 2). Finalment, cada peça s'assigna a una casella i es construeix la matriu 8 × 8. Les dues puntuacions, la confiança del detector i la probabilitat del classificador, es mantenen separades fins al final.

![Esquema del sistema complet. Blau: etapes desenvolupades per separat; taronja: passos de la integració; verd: sortida. Les fletxes indiquen què passa d'una etapa a la següent.](RESULTATS/figures/integracio_esquema_sistema.png)

[[SALT]]

# 2. Dades i protocol

## 2.1 El dataset

Fem servir la **versió 2** del dataset *New Dataset* de Roboflow Universe (`test-t6dds/new-dataset-lv9sg`), descarregat en format **COCO JSON**. El dataset es distribueix amb llicència **CC BY 4.0**, que ens obliga a citar-ne la font (vegeu la secció 8).

Les xifres principals, comprovades a `NOTEBOOKS/01_preparacio_dades.ipynb` §1, són:

- **2.077 imatges** i **43.142 caixes** anotades, totes dins una única carpeta `train/`.
- **13 categories** al JSON, de les quals la `0 · Chess-Pieces` és una supercategoria genèrica de Roboflow **sense cap anotació**. Per tant, treballem amb **12 classes efectives**: 6 tipus de peça × 2 colors.
- Imatges quadrades de gran resolució: 1.447 de 3.024 × 3.024 píxels i 630 de 3.072 × 3.072 píxels.
- Cada fitxer porta el prefix d'un **grup** (`G000`, `G006`…); hi ha 20 grups d'unes 100 imatges cadascun.

*Per entendre-ho (annex C): el format COCO.*

**Limitacions de les anotacions** que condicionen tot el projecte:

- Només hi ha anotades les peces **sobre el tauler**. Les peces capturades, que són fora, no tenen caixa: si el detector en troba una, comptarà com a **fals positiu**.
- No hi ha màscares de segmentació, ni cantonades del tauler, ni posició de les 64 caselles. Per això la detecció es pot avaluar numèricament, però la reconstrucció 8 × 8 només es pot avaluar **visualment**.

## 2.2 Mapatge de categories

Els models no treballen amb noms com `white-rook`, sinó amb números de classe. Per això hem definit un **mapatge explícit** de les categories del JSON a les etiquetes que farem servir. El criteri és `etiqueta = id COCO − 1`, excloent la categoria `0 · Chess-Pieces`, que no té cap anotació (`NOTEBOOKS/01_preparacio_dades.ipynb` §2.1). L'hem triat perquè és el més senzill, conserva l'ordre del JSON i es desfà trivialment.

| id COCO | Nom COCO | Etiqueta | Nom | Abreviatura |
|---|---|---|---|---|
| 1 | black-bishop | 0 | alfil negre | AN |
| 2 | black-king | 1 | rei negre | RN |
| 3 | black-knight | 2 | cavall negre | CN |
| 4 | black-pawn | 3 | peó negre | PN |
| 5 | black-queen | 4 | dama negra | DN |
| 6 | black-rook | 5 | torre negra | TN |
| 7 | white-bishop | 6 | alfil blanc | AB |
| 8 | white-king | 7 | rei blanc | RB |
| 9 | white-knight | 8 | cavall blanc | CB |
| 10 | white-pawn | 9 | peó blanc | PB |
| 11 | white-queen | 10 | dama blanca | DB |
| 12 | white-rook | 11 | torre blanca | TB |

A partir de les mateixes imatges i de la mateixa partició en tenim **dues versions**:

- **Classificador (etapa 2)**: les 12 classes de la taula, amb etiquetes 0–11.
- **Detector (etapa 4)**: totes les caixes reassignades a una **única classe «peça»** (etiqueta 0). El detector només ha de dir *on* hi ha una peça; *quina* és ho decideix el classificador.

Les abreviatures segueixen l'exemple de les diapositives (`TB` = torre blanca, `PN` = peó negre): **R** rei, **D** dama, **T** torre, **A** alfil, **C** cavall, **P** peó, i **B** blanc o **N** negre. Les fem servir a les figures i les farem servir a la matriu 8 × 8 final.

*Per entendre-ho (annex C): per què les etiquetes han d'anar de 0 a 11.*

Hem definit el mapatge **una sola vegada**, a `CODI/dades/etiquetes.py`, i n'hem desat una còpia a `RESULTATS/particions/etiquetes.json`, perquè el puguin llegir també programes que no importin el nostre codi (per exemple, el notebook de Colab de l'etapa 4). Si cada notebook fes el seu propi mapatge, un error d'ordre passaria desapercebut: la xarxa diria «classe 3» i nosaltres hi llegiríem una altra peça. Hem comprovat que les categories del JSON són exactament les que suposa el mapatge, que el mapatge és **bijectiu** (cada id va a una sola etiqueta i al revés), que les 43.142 caixes reben etiqueta i que el fitxer JSON rellegit coincideix amb la definició del codi (§2.2 i §2.3).

Un detall que ens serà útil: les etiquetes 0–5 són les peces negres i les 6–11 les blanques, en el mateix ordre de tipus. Una peça i la del mateix tipus de l'altre color sempre es diferencien en 6, cosa que facilitarà separar les confusions de **tipus** i de **color** a l'etapa 2.

## 2.3 Exploració del dataset

Abans d'entrenar res hem volgut saber com són les dades, perquè cada característica condiciona una decisió posterior: el desequilibri de classes condiciona la pèrdua i la mètrica, la mida de les caixes condiciona la mida dels retalls i la resolució del detector, i la relació d'aspecte ens diu com fer els retalls quadrats. L'exploració és **descriptiva** (no ajusta cap model) i, per relacionar cada caixa amb la seva partició, llegeix el manifest oficial (`NOTEBOOKS/01_preparacio_dades.ipynb` §3).

### Desequilibri de classes

| Classe | Caixes | % | Vegades menys que la majoritària |
|---|---|---|---|
| PN · peó negre | 11.288 | 26,2 | 1,0 |
| PB · peó blanc | 10.900 | 25,3 | 1,0 |
| TN · torre negra | 3.196 | 7,4 | 3,5 |
| TB · torre blanca | 3.129 | 7,3 | 3,6 |
| AN · alfil negre | 2.254 | 5,2 | 5,0 |
| AB · alfil blanc | 2.246 | 5,2 | 5,0 |
| RB · rei blanc | 2.077 | 4,8 | 5,4 |
| RN · rei negre | 2.077 | 4,8 | 5,4 |
| CB · cavall blanc | 1.975 | 4,6 | 5,7 |
| CN · cavall negre | 1.732 | 4,0 | 6,5 |
| DN · dama negra | 1.144 | 2,7 | 9,9 |
| DB · dama blanca | 1.124 | 2,6 | 10,0 |

![Nombre de caixes anotades per classe en tot el dataset. Les barres fosques són les peces negres.](RESULTATS/figures/exploracio_distribucio_classes.png)

El desequilibri és fort (§3.1): els **peons** són el **51,4 %** de totes les caixes i les **dames** només el 5,3 %. El **ràtio de desequilibri** (classe més freqüent / menys freqüent) és **10,0**: hi ha deu peons negres per cada dama blanca. És el que esperaríem d'una partida real, on cada bàndol té 8 peons i 1 dama. Els dos **colors**, en canvi, estan equilibrats (21.691 caixes de peces negres i 21.451 de blanques): el desequilibri és de **tipus**, no de color.

*Per entendre-ho (annex C): per què el desequilibri importa.*

### Mida de les caixes

Hem mesurat l'amplada i l'alçada de les caixes en píxels de l'original i com a fracció del costat de la imatge (§3.2). La mida relativa és la que importa quan reduïm la foto sencera (detector), i la mida en píxels és la que importa quan retallem la peça de l'original (classificador).

| | Amplada (px) | Alçada (px) | Amplada / costat | Alçada / costat |
|---|---|---|---|---|
| Mínim | 71 | 101 | 0,023 | 0,033 |
| Percentil 5 | 97 | 155 | 0,032 | 0,051 |
| Mediana | 124 | 200 | 0,041 | 0,066 |
| Percentil 95 | 172 | 352 | 0,057 | 0,116 |
| Màxim | 279 | 521 | 0,092 | 0,170 |

![Mida de les caixes per classe, en píxels (a dalt) i relativa al costat de la imatge (a baix). Els bigotis arriben fins a 1,5 vegades el rang interquartílic i no es mostren els valors atípics.](RESULTATS/figures/exploracio_mida_caixes_per_classe.png)

Observacions:

- Les caixes són **petites respecte a la foto** (mediana d'un 4,1 % del costat en amplada i un 6,6 % en alçada) però **grans en píxels** (mediana de 124 × 200 px), perquè les fotos fan uns 3.000 px de costat.
- La mida depèn del **tipus** i gairebé gens del color: el rei és la peça més alta (mediana de 349–353 px), seguit de la dama (≈ 300 px), i el peó és la més baixa (≈ 180 px).
- Les tres particions tenen mides molt semblants (mediana d'alçada de 200 px a train, 197 a val i 202 a test): cap partició no té la càmera sistemàticament més a prop o més lluny.

Per anticipar l'efecte de la resolució, hem traduït aquestes mides a les escales de les etapes següents (§3.2). Les decisions finals es prendran amb validació, però les xifres ja ens orienten:

- **Retalls del classificador.** El retall quadrat es farà a partir del costat llarg de la caixa, que va de 101 a 521 px (mediana 200). Per tant, a 96 px la peça sempre es **redueix** (factor mitjà de 2,1) i mai no s'ha d'ampliar; a 64 px, el factor mitjà és 3,1. Això justifica que els retalls es facin de la **imatge original**: si primer reduíssim la foto, la peça tindria menys píxels que el retall final.
- **Detector.** Si la foto sencera es redueix a 640 px de costat, una peça típica fa només **26 px d'amplada** (15 px la més petita); a 1.024 px, uns 42 px. Són objectes petits, i la resolució d'entrada del detector serà una decisió important a l'etapa 4.

### Relació d'aspecte de les caixes

La relació d'aspecte `h / w` (alçada dividida per amplada) té una mediana de **1,64**: pràcticament totes les caixes són verticals, i només 65 de 43.142 són més amples que altes (§3.3). També depèn del tipus: el rei és la més allargada (mediana 2,23–2,24), seguit de la dama (≈ 2,0), mentre que el peó i la torre són les més compactes (≈ 1,6).

![Relació d'aspecte h / w de les caixes per classe. La línia discontínua correspon a una caixa quadrada.](RESULTATS/figures/exploracio_aspecte_caixes_per_classe.png)

La implicació és directa: si redimensionéssim cada caixa a un quadrat de 96 × 96 sense més, **deformaríem** les peces de manera diferent segons el tipus (un rei s'aixafaria més que un peó) i perdríem una pista útil per distingir-les. Per això, a l'etapa 2, completarem cada retall amb **marges fins a fer-lo quadrat** abans de redimensionar-lo.

*Per entendre-ho (annex C): relació d'aspecte i marges (padding).*

### Nombre de peces per imatge

| Partició | Imatges | Mínim | Mediana | Mitjana | Màxim | % imatges amb 32 peces |
|---|---|---|---|---|---|---|
| train | 1.471 | 6 | 20 | 20,2 | 32 | 10,3 |
| val | 302 | 8 | 20 | 20,4 | 32 | 10,9 |
| test | 304 | 12 | 23,5 | 23,8 | 32 | 21,4 |

![Histograma del nombre de peces anotades per imatge a cada partició, en percentatge d'imatges.](RESULTATS/figures/exploracio_peces_per_imatge.png)

Cap imatge és buida, i el màxim és de 32 peces, és a dir, totes les peces del joc sobre el tauler (§3.4). Train i validació tenen distribucions semblants i molt amples, des de finals de partida amb 6–8 peces fins a taulers plens. No són distribucions suaus: cada grup és una partida fotografiada jugada a jugada i hi ha valors que es repeteixen molt. **Test** està desplaçat cap a taulers més plens: el 21,4 % de les seves imatges tenen les 32 peces, el doble que a train i validació. Això explica el valor de 23,8 peces per imatge que ja havíem vist a la secció 2.4 i confirma que test tindrà més oclusions.

### Exemples d'anotacions

Hem dibuixat les caixes anotades sobre sis imatges de sis grups diferents, dues de cada partició, triades a l'atzar amb la llavor fixa del projecte (§4). Cada caixa té el color del seu tipus de peça i l'abreviatura de la classe.

![Sis imatges de grups i particions diferents amb les caixes anotades. El color indica el tipus de peça i l'etiqueta, la classe (p. ex. TB = torre blanca).](RESULTATS/figures/exemples_anotacions.png)

![Detall a resolució completa d'una zona amb moltes peces: les caixes van de la base al capdamunt de cada peça i se solapen entre elles.](RESULTATS/figures/exemples_anotacions_detall.png)

En traiem quatre observacions:

- Les caixes **envolten cada peça sencera**, de la base al capdamunt, amb molt poc marge, i les classes coincideixen amb el que veiem. No hem trobat cap caixa desplaçada ni cap etiqueta errònia en aquests exemples.
- Hi ha **peces capturades fora del tauler sense caixa** (per exemple, a `G006_IMG052` i a `G091_IMG078`). Confirma la limitació de la secció 2.1: el detector les trobarà i comptaran com a falsos positius si no les filtrem a l'etapa 5.
- Per la **perspectiva**, la caixa d'una peça alta també cobreix la casella del darrere, i en taulers plens les caixes se solapen i unes peces tapen les altres. El centre de la caixa no cau a la casella de la peça: a l'etapa 5 farem servir un **punt de suport a la base** de la caixa.
- Totes les escenes comparteixen l'entorn (la mateixa taula de fusta, el mateix model de tauler amb marc, lletres i números, i una **moqueta de quadres** al terra que també és un patró de damer). Varien l'angle de la càmera, la rotació del tauler i la seva posició dins la foto. El fons de damer pot confondre la localització del tauler a l'etapa 3.

## 2.4 Particions per grups

### Per què separem per grups i no per imatges

Les aproximadament 100 fotos d'un mateix grup són de la **mateixa sessió de captura**: mateix tauler, mateixa llum, mateixa càmera i posicions molt semblants entre fotos consecutives. Si repartíssim les imatges a l'atzar, fotos gairebé idèntiques acabarien alhora a entrenament i a test. El model podria «reconèixer» l'escena en lloc d'aprendre a generalitzar, i el resultat de test seria massa optimista. Per això hem fet servir el **grup com a unitat mínima de separació**: totes les fotos d'un grup (i, més endavant, tots els retalls que se n'extreguin) van a la mateixa partició.

*Per entendre-ho (annex C): fuita de dades (data leakage).*

La v2 del dataset ho porta tot a `train`, així que la partició l'hem de fer nosaltres. Seguim la proporció de l'enunciat: **14 grups per a entrenament, 3 per a validació i 3 per a test**. Cada conjunt té un paper diferent:

- **Entrenament (train)**: ajustar els pesos dels models.
- **Validació (val)**: triar entre alternatives (arquitectures, resolucions, augmentacions, llindars).
- **Test**: només per a l'avaluació final. Un cop mirem el test, ja no podem tornar a ajustar res.

### Criteri escollit: ordre del codi de grup

Hem ordenat els 20 grups pel seu codi i hem assignat els 14 primers a entrenament, els 3 següents a validació i els 3 últims a test (`NOTEBOOKS/01_preparacio_dades.ipynb` §5.2):

| Partició | Grups |
|---|---|
| train | G000, G006, G019, G022, G028, G033, G038, G041, G042, G047, G056, G058, G061, G072 |
| val | G076, G078, G083 |
| test | G087, G091, G099 |

Hem triat aquest criteri perquè és **simple** (es pot reproduir mirant només els noms dels grups) i **determinista** (no depèn de cap llavor aleatòria, i per tant no pot canviar entre execucions ni entre ordinadors). Com que els grups tenen mides semblants (95–120 imatges), el repart per ordre ja dona proporcions molt properes al 70/15/15.

El risc d'aquest criteri és que la numeració dels grups estigui relacionada amb les condicions de captura (per exemple, que les últimes sessions tinguin una altra llum o més peces). No ho podíem saber a priori, i per això ho hem **comprovat** a continuació. Si les comprovacions haguessin fallat, l'alternativa era barrejar els grups a l'atzar amb una llavor fixa.

### Comprovacions

L'enunciat demana tres comprovacions abans d'entrenar res (`NOTEBOOKS/01_preparacio_dades.ipynb` §5.3). Totes tres han estat satisfactòries:

1. **Grups disjunts**: cap grup no apareix en dues particions.
2. **Les 12 classes a cada partició**: train, val i test contenen exemples de les 12 classes, de manera que les podrem avaluar totes.
3. **Absència de duplicats** entre particions. Ho hem comprovat de tres maneres, de més estricta a més tolerant:
   - **nom original** de la foto (camp `extra.name` de Roboflow): cap nom repetit;
   - **MD5** del fitxer: cap fitxer idèntic byte a byte;
   - **hash perceptual dHash**: 4 parelles de particions diferents tenen una distància ≤ 8 bits sobre 64. Les hem inspeccionat visualment i comparteixen l'entorn (mateixa taula, mateix tauler, enquadrament semblant) però tenen **posicions de peces diferents**: no són duplicats.

*Per entendre-ho (annex C): MD5 i dHash.*

Una conseqüència important d'aquesta anàlisi: com que tot el dataset s'ha capturat en el mateix entorn, els resultats de test mesuraran la generalització a **noves partides i posicions**, però no a taulers, fons o il·luminacions diferents. Ho tindrem en compte a les conclusions.

### Resum de les particions

| Partició | Grups | Imatges | Peces | % imatges | Peces / imatge |
|---|---|---|---|---|---|
| train | 14 | 1.471 | 29.732 | 70,8 | 20,2 |
| val | 3 | 302 | 6.173 | 14,5 | 20,4 |
| test | 3 | 304 | 7.237 | 14,6 | 23,8 |

| Classe | train | val | test | % train | % val | % test |
|---|---|---|---|---|---|---|
| black-bishop | 1.624 | 306 | 324 | 5,5 | 5,0 | 4,5 |
| black-king | 1.471 | 302 | 304 | 4,9 | 4,9 | 4,2 |
| black-knight | 1.096 | 260 | 376 | 3,7 | 4,2 | 5,2 |
| black-pawn | 7.804 | 1.597 | 1.887 | 26,2 | 25,9 | 26,1 |
| black-queen | 774 | 129 | 241 | 2,6 | 2,1 | 3,3 |
| black-rook | 2.192 | 451 | 553 | 7,4 | 7,3 | 7,6 |
| white-bishop | 1.492 | 302 | 452 | 5,0 | 4,9 | 6,2 |
| white-king | 1.471 | 302 | 304 | 4,9 | 4,9 | 4,2 |
| white-knight | 1.296 | 262 | 417 | 4,4 | 4,2 | 5,8 |
| white-pawn | 7.560 | 1.674 | 1.666 | 25,4 | 27,1 | 23,0 |
| white-queen | 810 | 130 | 184 | 2,7 | 2,1 | 2,5 |
| white-rook | 2.142 | 458 | 529 | 7,2 | 7,4 | 7,3 |

D'aquestes taules (`NOTEBOOKS/01_preparacio_dades.ipynb` §5.4) en traiem tres observacions:

- Les proporcions de classes són semblants a les tres particions, però el dataset està **molt desequilibrat**: els **peons** són aproximadament el 26 % de cada color i les **reines**, només un 2–3 %. Ho haurem de tractar a l'etapa 2 (per exemple, ponderant la funció de pèrdua) i és el motiu pel qual mesurarem la **macro-F1** a més de l'accuracy.
- Hi ha exactament **un rei de cada color per imatge**: el nombre de reis coincideix amb el d'imatges. És una comprovació de coherència de les anotacions.
- Els grups de **test** tenen més peces per imatge (23,8 davant de ~20). Més peces vol dir més oclusions entre peces, de manera que test pot ser **lleugerament més difícil** que validació. No invalida el criteri, però ho tindrem present en interpretar els resultats finals.

![Densitat de peces anotades per imatge a cada grup, acolorida per partició. La línia discontínua és la mitjana.](RESULTATS/figures/particions_peces_per_grup.png)

### Manifest de la partició

Hem desat la partició en un fitxer `RESULTATS/particions/manifest.csv`, amb una fila per imatge (fitxer, nom original, grup i partició). **Tots els notebooks i tots els models llegeixen aquest fitxer** en lloc de recalcular la partició, de manera que la separació és exactament la mateixa durant tot el projecte (`NOTEBOOKS/01_preparacio_dades.ipynb` §5.5). Després de tornar a descarregar el dataset hem comprovat que els 2.077 noms de fitxer del JSON coincideixen un a un amb els del manifest.

[[SALT]]

# 3. Preprocessat i resolució

## 3.1 Verificació de les imatges i de les coordenades

L'enunciat insisteix que no ens fiem de la mida que diu el JSON, que no suposem que totes les fotos són iguals i que, cada vegada que canviem la resolució, transformem les coordenades i ho comprovem. Un error aquí és silenciós i car: un model entrenat amb caixes desplaçades aprèn malament i no ens n'adonem fins al final. Hem fet quatre comprovacions (`NOTEBOOKS/01_preparacio_dades.ipynb` §6).

**1. Mida real i orientació de totes les imatges (§6.1).** Hem llegit la capçalera de les 2.077 imatges i hem comparat la mida real amb la del JSON:

- Les 2.077 coincideixen. Hi ha **dues mides**, totes quadrades: 1.447 imatges de 3.024 × 3.024 px i 630 de 3.072 × 3.072 px (els grups G000, G006, G022, G042, G072 i G078). Cada grup té una sola mida. Per tant, **no podem suposar una mida única**: el factor d'escala es calcula per a cada imatge.
- **Cap imatge té etiquetes EXIF** (Roboflow les elimina en reexportar) i totes són JPEG en color RGB. Com a comprovació addicional, hem llegit una mostra de 10 imatges amb OpenCV aplicant i ignorant l'orientació EXIF, i hem obtingut la mateixa forma i els mateixos píxels.

*Per entendre-ho (annex C): l'orientació EXIF.*

**2. Caixes dins dels límits (§6.2).** Les 43.142 caixes tenen amplada i alçada positives i són completament dins la seva imatge. La més propera a una vora en queda a 268,5 px: les peces (i el tauler) no toquen mai les vores de la foto. També hem vist que 32.226 caixes tenen coordenades amb mig píxel (totes són múltiples de 0,5), així que treballarem sempre amb coordenades reals, sense arrodonir-les.

**3. Redimensionat amb marges i transformació de caixes (§6.3).** Quan una etapa necessiti la imatge a una altra mida (512 o 640 px per localitzar el tauler, 640–1.024 px per al detector), la reduirem sense deformar-la: l'escalem pel mateix factor en els dos eixos, el màxim que la fa cabre dins la mida de destí, i omplim la resta amb un marge gris. Les caixes es transformen amb les mateixes operacions:

```
s = min(W'/W, H'/H)                     (factor d'escala comú)
[x', y', w', h'] = [sx·x + px,  sy·y + py,  sx·w,  sy·h]          (anada)
[x, y, w, h]     = [(x' − px)/sx, (y' − py)/sy, w'/sx, h'/sy]      (tornada)
```

on `px` i `py` són els marges a l'esquerra i a dalt, i `sx`, `sy` són els factors efectius després d'arrodonir la mida escalada a píxels sencers (en la pràctica, `sx ≈ sy ≈ s`). Tot el que cal per anar i tornar es guarda en un objecte `Transformacio` de `CODI/dades/coordenades.py`: és el **registre de la transformació** que demana l'enunciat, i ens permetrà portar les prediccions dels models a l'original abans d'avaluar-les. Per exemple, una foto de 3.024 px reduïda a 640 × 640 té `sx = sy = 0,2116` i cap marge, mentre que reduïda a 640 × 480 té `sx = sy = 0,1587` i un marge de 80 px a cada costat.

*Per entendre-ho (annex C): transformar coordenades en redimensionar.*

Hem aplicat l'anada i la tornada a les **43.142 caixes**, cadascuna amb la mida real de la seva imatge, i a les seves cantonades, per a quatre mides de destí. El criteri d'acceptació era un error inferior a 10⁻⁶ px:

| Destí | Error màx. caixes (px) | Error màx. cantonades (px) | Error imatge sencera → zona útil (px) |
|---|---|---|---|
| 512 × 512 | 2,3 · 10⁻¹³ | 2,3 · 10⁻¹³ | 0 |
| 640 × 640 | 4,5 · 10⁻¹³ | 4,5 · 10⁻¹³ | 0 |
| 1.024 × 1.024 | 2,3 · 10⁻¹³ | 2,3 · 10⁻¹³ | 0 |
| 640 × 480 | 2,3 · 10⁻¹³ | 4,5 · 10⁻¹³ | 0 |

L'error és de l'ordre de 10⁻¹³ px, que és simplement l'error d'arrodoniment dels nombres en coma flotant. L'última columna comprova que el rectangle de la imatge sencera va a parar exactament a la zona sense marges de la imatge de destí. Com que totes les fotos del dataset són quadrades, també hem provat mides d'origen no quadrades (4.032 × 3.024, 3.024 × 4.032 i 1.920 × 1.080), que generen marges verticals i horitzontals, amb errors igualment inferiors a 10⁻¹² px.

**4. Comprovació visual (§6.4).** Una prova d'anada i tornada no detecta un error que es produeixi igual en tots dos sentits (per exemple, oblidar el marge a l'anada i a la tornada). Per això hem dibuixat les caixes transformades sobre la imatge reduïda de debò.

![Verificació visual de la transformació de coordenades: original amb les caixes del JSON; reducció a 640 × 640; reducció a 640 × 480 amb marges, amb les caixes correctes (color) i les que obtindríem oblidant el marge (vermell); i detall de 120 × 120 px de la imatge de 640 × 480.](RESULTATS/figures/coordenades_verificacio_visual.png)

A 640 × 640 i a 640 × 480 les caixes s'ajusten a les peces igual que a l'original, també en el detall a escala de píxel. Si oblidem sumar el marge, les caixes cauen 80 px a l'esquerra, sobre la taula. El detall també mostra el preu de reduir: a 640 × 480 (escala 480 / 3.072 ≈ 0,156) un peó de mida mediana (112 × 180 px a l'original) queda en uns 18 × 28 px.

## 3.2 Resolució de cada etapa

| Etapa | Resolució | Justificació experimental |
|---|---|---|
| 2 · Classificador | retalls de **64 × 64 px** des de l'original | amb el protocol estable i 2 llavors, 96 px no millora la macro-F1 de validació (−0,0029 i −0,0044) i costa 2,4 vegades més per època (133 s davant 56 s) i 2,25 vegades més memòria (784 MB davant 348 MB de retalls de train); a 64 px la peça encara ocupa uns 53 px (secció 5.2) |
| 3 · Localització del tauler | còpia de **640 × 640 px** per trobar les línies; cantonades i homografia a l'**original**; vista rectificada de 512 × 512 | les línies del tauler fan centenars de píxels fins i tot a 640 px (a V08, la vora superior de la quadrícula en fa 317, uns 40 per casella), i localitzar una imatge triga de l'ordre d'1 s (secció 4.2). Les cantonades es porten a l'original amb la `Transformacio` i la homografia es calcula allà, de manera que la reducció no limita la precisió de la vista rectificada més enllà de l'error de la línia a 640 px (≈ 5 px a l'original per píxel). No hem comparat altres resolucions: el temps ja era acceptable i els errors de la configuració inicial no venien de línies mal detectades sinó de la tria |
| 4 · Detector | imatges de **1024 × 1024 px** (fotos quadrades reduïdes, sense marges); prediccions tornades a l'original | a 640 px la peça mediana fa 26 px d'amplada i la mínima, 15; a 1024, 42 i 24 px. Amb peces juntes i IoU ≥ 0,5, un error de 2 px pesa menys a 1024 (IoU 0,859 davant 0,786 per a la peça mediana). Cost: 2,6 vegades més píxels, ≈ 59 s per època i uns 10 GB de memòria en una T4, i 0,46 s per imatge en CPU. No hem comparat les dues resolucions amb dos entrenaments (secció 4.3) |

# 4. Mètodes

## 4.1 Classificador de peces

### Extracció de retalls

El classificador rep el **retall** d'una sola peça. Hem extret un retall per a cada una de les 43.142 caixes anotades seguint aquest procediment (`NOTEBOOKS/02_classificacio_peces.ipynb` §1.2), implementat a `CODI/classificacio/retalls.py`:

1. **Marge**: ampliem la caixa un 10 % de l'amplada a cada costat i un 10 % de l'alçada a dalt i a baix.
2. **Retall de la imatge original**, mai d'una còpia reduïda. A l'etapa 1 vam veure que el costat llarg de les caixes fa entre 101 i 521 px a l'original, mentre que amb la foto reduïda a 640 px una peça típica en faria només 26 d'amplada (secció 2.3).
3. **Quadrat sense deformar**: completem el retall amb gris (114, 114, 114) fins a fer-lo quadrat i el reduïm a 64 × 64 o 96 × 96 amb interpolació `INTER_AREA`. Reutilitzem la mateixa funció de redimensionat amb marges de la secció 3.1.

Els retalls es fan **després de partir**: cada retall hereta la partició de la seva foto segons el manifest oficial. Hem comprovat que hi ha exactament un retall per caixa, que cada retall és a la partició de la seva imatge, que cap grup no queda repartit i que les 12 classes són a totes tres particions (§1.5). La funció de retall accepta **qualsevol caixa**, de manera que a l'etapa 5 l'aplicarem tal qual a les caixes del detector.

*Per entendre-ho (annex C): INTER_AREA.*

**Per què un marge del 10 %** (§1.3). Hem comparat visualment retalls amb marges de 0, 5, 10 i 20 % i hem mesurat, en 300 imatges de train, quina fracció del retall queda coberta per caixes d'altres peces:

| Marge | Costat llarg de la peça en un retall de 96 px | Fracció mitjana coberta per altres caixes | Retalls amb > 10 % d'altres caixes |
|---|---|---|---|
| 0 % | 96,0 px | 0,144 | 43,6 % |
| 5 % | 87,3 px | 0,152 | 47,4 % |
| 10 % | 80,0 px | 0,160 | 50,7 % |
| 20 % | 68,6 px | 0,174 | 56,5 % |

![Retalls de 96 px de sis peces de train, un de cada tipus i alternant negres i blanques, amb marges de 0, 5, 10 i 20 %.](RESULTATS/figures/retalls_marges.png)

Sense marge, la peça toca les vores del retall (a l'exemple del rei blanc, la creu queda just al límit). A l'etapa 5 retallarem caixes del detector, que no seran exactes, i un marge petit evita que una caixa una mica justa talli la peça. Cada punt de marge, però, fa entrar més peces veïnes i resta resolució a la peça. Amb el 10 %, la fracció coberta per altres caixes només passa de 0,144 a 0,160 i la peça encara ocupa 80 dels 96 px. És una decisió de preprocessament presa amb train i inspecció visual; si a la fase 2B veiem errors deguts a peces veïnes, la revisarem amb una comparació controlada.

Un detall important de la taula: fins i tot sense marge, un 43,6 % dels retalls tenen més d'un 10 % de la superfície coberta per altres caixes. És la perspectiva: les caixes de peces properes se solapen, i el classificador haurà d'aprendre a decidir per la peça del centre.

**64 o 96 px** (§1.4). Amb el marge del 10 %, la peça ocupa uns 80 px en un retall de 96 i uns 53 en un de 64. Com que el costat llarg té una mediana de 200 px a l'original, en els dos casos reduïm (×2,5 o ×3,8). A 64 px es perd detall fi (la creu del rei, la corona de la dama, el tall de l'alfil), però l'entrenament és més ràpid i ocupa menys memòria. Ho hem comparat entrenant la mateixa xarxa a les dues mides (secció 5.1).

![La mateixa peça a l'original (amb el marge del 10 %), a 96 × 96 i a 64 × 64.](RESULTATS/figures/retalls_64_vs_96.png)

Per no llegir les fotos de 3.000 px a cada època, els retalls es generen una sola vegada i es desen a `RESULTATS/retalls/`: un índex CSV per partició (retall → imatge, grup, etiqueta 0–11 i caixa original) i un array `N × mida × mida × 3` per partició i mida (§1.5).

### Normalització

A l'entrada de la xarxa, a cada canal R, G i B li restem la seva mitjana i el dividim per la seva desviació estàndard, perquè els valors estiguin centrats a 0 i amb una escala semblant. Aquestes estadístiques les hem calculat **només amb els retalls de train** i les hem desades a `RESULTATS/models/normalitzacio_96px.json` (i `_64px`), perquè l'etapa 5 apliqui exactament la mateixa transformació als retalls del detector (§2.1). Calcular-les amb validació o test seria una petita fuita de dades.

### Arquitectura de la CNN

Hem dissenyat una CNN petita i l'hem entrenada **des de zero** (sense pesos preentrenats), tal com demana l'enunciat (`CODI/classificacio/model.py`, `NOTEBOOKS/02_classificacio_peces.ipynb` §2.2):

| Capa | Operació | Sortida (retall de 96 px) |
|---|---|---|
| Entrada | retall RGB normalitzat | 3 × 96 × 96 |
| Bloc 1 | Conv 3 × 3 (16 filtres) → BatchNorm → ReLU → MaxPool 2 × 2 | 16 × 48 × 48 |
| Bloc 2 | Conv 3 × 3 (32 filtres) → BatchNorm → ReLU → MaxPool 2 × 2 | 32 × 24 × 24 |
| Bloc 3 | Conv 3 × 3 (64 filtres) → BatchNorm → ReLU → MaxPool 2 × 2 | 64 × 12 × 12 |
| Bloc 4 | Conv 3 × 3 (128 filtres) → BatchNorm → ReLU → MaxPool 2 × 2 | 128 × 6 × 6 |
| Classificador | mitjana global de cada mapa → capa lineal 128 → 12 | 12 logits |

En total té **99.228 paràmetres**. Cada bloc divideix la mida espacial per 2 i duplica el nombre de filtres: les primeres capes responen a vores i colors, i les últimes a parts de peça. La **mitjana global** (*global average pooling*) resumeix cada un dels 128 mapes finals en un sol número; així la xarxa té pocs paràmetres (menys risc de sobreajust) i la mateixa arquitectura serveix per a 64 i 96 px.

*Per entendre-ho (annex C): què és una CNN.*

*Per entendre-ho (annex C): batch normalization.*

**Per què aquesta mida de xarxa.** Hem mesurat el temps d'un pas d'entrenament amb un lot de 128 retalls de 96 px per a aquesta xarxa i per a una amb el doble de filtres a cada bloc (§2.2): la petita necessita 0,537 s per lot (≈ 2,1 min per època de train estimats) i la gran, amb 391.980 paràmetres, 1,302 s per lot (≈ 5,1 min). Hem triat la petita perquè la fase 2B requereix diverses comparacions controlades i tot s'entrena a CPU. Les corbes (secció 5.1) mostren que té capacitat de sobres: arriba al 99,8 % d'accuracy a train.

### Entrenament (configuració base)

Aquesta és la **configuració de referència** amb què compararem les modificacions de la fase 2B; per això és deliberadament simple, **sense augmentació de dades ni pesos de classe** (§2.3):

| Paràmetre | Valor |
|---|---|
| Funció de pèrdua | entropia creuada, sense pesos de classe |
| Optimitzador | Adam, taxa d'aprenentatge 10⁻³ constant |
| Mida del lot | 128 retalls |
| Èpoques | màxim 30, amb parada anticipada si la macro-F1 de validació no millora en 5 èpoques |
| Selecció del checkpoint | millor macro-F1 de validació |
| Llavor | 42 (pesos inicials i ordre dels lots); algorismes deterministes de PyTorch |

*Per entendre-ho (annex C): la funció de pèrdua (entropia creuada).*

*Per entendre-ho (annex C): la macro-F1.*

Hem guardat el checkpoint de la millor època a `RESULTATS/models/cnn_base_96px.pt`, i al costat un JSON amb la configuració completa (arquitectura, preprocessament amb la mida, el marge i la normalització, paràmetres d'entrenament, millor època i mètriques de validació), de manera que l'etapa 5 pugui reproduir exactament el preprocessament. L'historial per època és a `RESULTATS/historials/cnn_base_96px.csv`.

Per fer viable l'entrenament a CPU hem fet servir dos detalls tècnics: els retalls es llegeixen de la memòria cau i es mantenen a la memòria RAM, i la xarxa treballa en format de memòria *channels last*, que en el nostre equip accelera les convolucions; només canvia l'ordre de les operacions i, per tant, els arrodoniments.

### Un protocol estable per poder comparar (fase 2B)

A la fase 2A vam veure que la macro-F1 de validació oscil·lava molt d'una època a l'altra (secció 5.1). Amb aquest soroll, comparar dues configuracions pel seu millor checkpoint seria comparar dos pics, i no sabríem si una diferència petita la causa el canvi o l'atzar. Per això, **abans de provar cap modificació**, hem fixat un protocol comú per a totes les execucions de la fase 2B (`NOTEBOOKS/02_classificacio_peces.ipynb` §4.1; codi a `CODI/classificacio/experiments.py`):

| Element | Fase 2A | Fase 2B (protocol comú) | Per què |
|---|---|---|---|
| Taxa d'aprenentatge | 10⁻³ constant | 10⁻³ que baixa fins a 0 seguint un cosinus | al final els passos són petits i el model deixa de saltar |
| Èpoques | màxim 30, parada anticipada | 15 fixes, les mateixes per a totes | a la 2A les millors èpoques van ser l'11 (64 px) i la 15 (96 px) |
| Model que s'avalua | millor època de validació | model final (última època) | no triem pics de validació |
| Llavors | 42 | 42 i 43 | mesurar quant canvia el resultat només per l'atzar |

*Per entendre-ho (annex C): taxa d'aprenentatge decreixent (cosinus).*

*Per entendre-ho (annex C): llavors, soroll d'entrenament i comparació aparellada.*

Amb aquest protocol hem entrenat sis configuracions. Cadascuna canvia **una sola cosa** respecte a la seva referència (§4.2):

| Configuració | Canvi | Per què la provem |
|---|---|---|
| `base_64` | — (referència: 64 px, sense augmentació ni pesos) | a la 2A, 64 px no va ser pitjor que 96 px i és 2,4 vegades més ràpida |
| `lrconst_64` | taxa d'aprenentatge constant, com a la 2A | comprovar que el cosinus és el que estabilitza la validació |
| `aug_64` | augmentació de dades (volteig horitzontal, escala ±10 %, translació ±6 %, brillantor i contrast ±20 %) | sobreajust a la 2A; les caixes del detector no seran exactes; canvis de llum |
| `aug_esborrat_64` | `aug_64` + esborrat aleatori (p = 0,5, del 2 al 12 % del retall) | la primera causa d'error són les peces veïnes que tapen part de la peça |
| `pesos_64` | pèrdua ponderada amb pesos N / (12 · n_c) calculats amb train | desequilibri 10:1 entre peons i dames |
| `base_96` | retalls de 96 px | triar la resolució amb el protocol estable |

*Per entendre-ho (annex C): augmentació de dades.*

*Per entendre-ho (annex C): pèrdua ponderada.*

![Retalls de train de 64 px, un per classe: originals (primera fila), dues mostres de l'augmentació (files 2 i 3) i augmentació amb esborrat aleatori (fila 4).](RESULTATS/figures/cnn_2B_augmentacio_exemples.png)

Els paràmetres de l'augmentació els hem fixat abans d'entrenar, per raons físiques, i no els hem ajustat amb validació. Com que el gris del marge també s'aclareix o s'enfosqueix amb la brillantor, la xarxa no pot fer servir el gris com a referència de color; ho hem considerat inofensiu.

**Regla de decisió.** Per no triar sense voler la configuració que «surti millor» per atzar, hem escrit la regla abans de veure cap resultat (§4.3). Una modificació s'adopta si, comparada amb la seva referència amb la mateixa llavor, (1) millora la macro-F1 de validació del model final **a totes dues llavors** i (2) la millora mitjana és més gran que la dispersió de la referència entre llavors (el soroll). 96 px només s'adopta si guanya 64 px amb la mateixa regla, perquè costa més del doble. El model final és l'execució amb la **llavor 42** de la configuració guanyadora (llavor fixada a priori, per no triar la llavor que surti millor). Test només s'avalua una vegada, amb el model final.

**Execució.** Les 12 execucions (6 configuracions × 2 llavors) s'han llançat des de la terminal com un procés independent (`python -m CODI.classificacio.experiments …`), amb el log a `RESULTATS/historials/experiments_2B/log.txt`, i han trigat 214 min en total. Cada execució desa l'historial, el model final, les probabilitats de validació i una fila a `RESULTATS/historials/resum_experiments_2B.csv`; si el procés s'interromp, en tornar-lo a llançar salta les execucions acabades. El pla inicial eren 3 llavors (≈ 5,5 h); l'hem reduït a 2 (≈ 3,7 h). Abans de llançar-ho, hem comprovat que el bucle de la 2A, amb el codi nou, reprodueix exactament la primera època de l'entrenament de la 2A (diferència 0 en totes les mètriques).

### Classificador final per a l'etapa 5

El model triat (secció 5.2) es desa a `RESULTATS/models/classificador_final/` amb dos fitxers: `model.pt` (pesos) i `classificador.json`, que conté l'arquitectura, **tot el preprocessament** (retall de la foto original, marge del 10 %, gris 114 fins a quadrat, 64 px, normalització calculada amb train), el mapatge d'etiquetes 0–11, l'origen (configuració i llavor) i les mètriques de validació i test. La classe `ClassificadorPeces` (`CODI/classificacio/classificador.py`) ho carrega i, amb `classificar_caixes(imatge, caixes)`, retalla i classifica qualsevol caixa `[x, y, w, h]` en píxels de la foto original, retornant la classe i la seva probabilitat (la confiança del classificador, que mantindrem separada de la del detector). Hem comprovat que, aplicada a les 32 caixes d'una foto de validació, dona exactament les mateixes probabilitats que els retalls de la memòria cau (diferència 0; §7).

## 4.2 Localització i rectificació del tauler

L'objectiu de l'etapa és trobar automàticament el quadrilàter de la **quadrícula de joc**, sense el marc amb lletres i números, i rectificar-lo a una vista de 512 × 512 on cada casella sigui un quadrat de 64 × 64 px. El dataset no té les cantonades del tauler anotades, de manera que el resultat només es pot valorar visualment. Tot el treball és a `NOTEBOOKS/03_localitzacio_tauler.ipynb` i el codi, a `CODI/tauler/`.

Hem comparat dues configuracions que només difereixen en **com es tria el quadrilàter final**: la **configuració inicial**, que és la cadena que vam construir per a la revisió intermèdia, sense cap canvi, i una **variant** que verifica cada candidat a la vista rectificada. Primer expliquem les peces comunes (mostra, reducció, histogrames, vores, Hough, criteri de regularitat i homografia), després els perfils de projecció i Fourier, la variant i, finalment, el localitzador que farà servir l'etapa 5. Els resultats són a les seccions 5.4 (validació) i 5.5 (test), i l'anàlisi de fallades, a la 6.2.

### Mostra fixa de 20 imatges de validació

Abans de provar cap mètode hem fixat la mostra de 20 imatges de validació que demana l'enunciat per a la valoració visual (`NOTEBOOKS/03_localitzacio_tauler.ipynb` §1, codi a `CODI/tauler/mostra.py`). Si la triéssim després de veure com funciona el mètode, podríem acabar triant sense voler les imatges que surten bé. El criteri és:

1. repartir les 20 imatges entre els tres grups de validació proporcionalment a la seva mida, cosa que dona **7 de G076, 7 de G078 i 6 de G083**;
2. dins de cada grup, ordenar les imatges pel nombre de peces anotades i dividir-les en tants estrats contigus com imatges toquen al grup;
3. triar una imatge a l'atzar de cada estrat, amb la llavor 42.

Així cada grup aporta imatges de tot el seu rang de densitats. Etiquetant cada imatge segons els terços del nombre de peces de validació (densitat baixa ≤ 15 peces, mitjana ≤ 27, alta > 27), la mostra té **7 imatges de densitat baixa, 7 de mitjana i 6 d'alta**, de 8 a 32 peces. Està desada a `RESULTATS/particions/mostra_tauler_val.csv` i **no s'ha canviat** des de la revisió intermèdia: el notebook la llegeix del fitxer i només comprova que el criteri la reprodueix. Les 20 imatges de test de la valoració final s'han triat amb el mateix criteri, i només un cop decidit tot (secció 5.5).

![Distribució del nombre de peces a validació amb les imatges de la mostra marcades per grup, i les 20 imatges de la mostra.](RESULTATS/figures/tauler_mostra_val.png)

*Per entendre-ho (annex C): mostreig estratificat.*

### Reducció a 640 px i registre de l'escala

La localització treballa sobre una còpia de 640 × 640 px de cada foto, feta amb la funció de redimensionat amb marges de la secció 3.1. Com que les fotos són quadrades no hi ha marges, i l'escala és de 0,20833 per a les fotos de 3.072 px i de 0,21164 per a les de 3.024 px. Guardem la `Transformacio` de cada imatge: les cantonades que trobem a 640 px es porten a l'original abans de calcular la homografia final (§2 i §3.4).

### Histogrames: seleccionen regions però no localitzen

Hem comparat l'histograma de la imatge sencera amb el d'una regió que sabem que és dins del tauler. Com que no tenim les cantonades anotades, hem fet servir l'envolupant convexa dels punts de suport de les peces anotades (§3.1).

![Histogrames d'intensitat i de saturació de la imatge sencera, de la regió del tauler (vermell) i de la resta, per a una imatge fàcil (V08) i una amb la moqueta visible (V07).](RESULTATS/figures/tauler_histogrames.png)

Dins del tauler, la intensitat és **bimodal** (caselles fosques i peces negres cap a 45–65, caselles blanques cap a 205–230). L'histograma de la imatge sencera, en canvi, està dominat per la taula de fusta (intensitat 110–150, saturació 150–170), perquè el tauler n'ocupa una part petita. A més, fora del tauler també hi ha píxels molt clars i molt foscos (el marge del paper, les peces capturades, la moqueta de quadres). Com que l'histograma no conserva on és cada píxel, **no pot dir on és el tauler**.

El color sí que serveix per **seleccionar regions candidates**. Amb una retroprojecció de l'histograma de to i saturació del tauler (§3.1), la fusta desapareix i, contra el que esperàvem, també gairebé tota la moqueta: el blanc càlid i el marró del tauler són diferents dels grisos freds de la moqueta. La regió seleccionada, però, té la vora irregular, inclou el marc i té forats a les peces i a moltes caselles fosques; no dona les quatre cantonades. A més, aquest histograma de referència l'hem calculat amb la mateixa imatge, cosa que no es pot fer en un mètode real. Més avall l'aprenem amb imatges de train i comprovem si serveix per a la variant.

![Retroprojecció de l'histograma de to i saturació del tauler sobre la imatge (V18 i V07) i píxels seleccionats com a «color de tauler».](RESULTATS/figures/tauler_retroprojeccio_color.png)

*Per entendre-ho (annex C): histograma i retroprojecció.*

### Vores i línies: Canny i Hough

Sobre la imatge en gris apliquem un **suavitzat gaussià** i el detector de vores de **Canny** (llindars 50 i 150). Hem comparat tres nivells de suavitzat en una imatge amb molt de detall (V07, §3.2):

| Suavitzat | Píxels de vora | Línies de Hough (≥ 80 vots) |
|---|---|---|
| sense (σ = 0) | 5,7 % | 569 |
| σ = 1,5 | 4,0 % | 86 |
| σ = 3 | 2,4 % | 31 |

![Vores de Canny de V07 sense suavitzat i amb suavitzat gaussià de σ = 1,5 i σ = 3.](RESULTATS/figures/tauler_canny_suavitzat.png)

Sense suavitzat, Canny marca la textura de les peces, els punts i les lletres del marc i vores irregulars, i Hough troba 6,6 vegades més línies candidates que amb σ = 1,5. Amb σ = 3 en queden poques, però les vores de les caselles es trenquen a prop de les peces i la doble línia del marc s'ajunta. Hem fet servir σ = 1,5, un compromís entre els dos extrems, i l'hem mantingut a la configuració inicial (més avall expliquem per què no hem ajustat aquests paràmetres).

*Per entendre-ho (annex C): el detector de Canny i el suavitzat.*

Després apliquem la **transformada de Hough** (1 px i 0,5° de resolució, mínim de 80 vots) amb una **supressió de no-màxims**, perquè la doble línia del marc genera moltes rectes gairebé iguals, i ens quedem amb les 60 millors. Finalment les **agrupem en dues famílies** per orientació amb k-means (k = 2) sobre l'angle doblat (§3.3).

![Línies de Hough acolorides per família (a dalt) i histograma de la seva orientació (a baix) per a les quatre imatges de l'exploració.](RESULTATS/figures/tauler_hough_families.png)

Hough troba les línies de la quadrícula i les del marc, però també les vores de la taula, els quadres de la moqueta i, en taulers plens, alineacions de peces. Les dues famílies **no són perpendiculars** a la imatge: l'angle entre les seves orientacions mitjanes va de 54° (V18, perspectiva molt forta) a 81° (V14). Dins de cada família, l'angle varia uns 10–20° en les imatges netes i fins a 50–60° quan s'hi barregen línies del fons. Per tant, no podem agrupar exigint línies paral·leles ni famílies perpendiculars.

*Per entendre-ho (annex C): la transformada de Hough.*

*Per entendre-ho (annex C): perspectiva i punt de fuga.*

### Primer quadrilàter: criteri de regularitat i homografia

Per triar quines línies són les vores de la quadrícula hem fet servir un **criteri de regularitat** (§3.4). La quadrícula té 9 línies per família, igualment espaiades sobre el tauler; les línies del marc no segueixen aquest espaiat. Per a cada família:

1. mesurem on talla cada línia una **transversal** (la línia de l'altra família més propera al centre de les vores, que cau sobre el tauler) i obtenim una posició 1D per línia;
2. per a cada parell de línies candidates a primera i última vora i cada raó de perspectiva `r`, predim les 9 posicions amb una homografia 1D, `f(u) = u / (u + r·(1 − u))` amb `u = k/8`;
3. puntuem cada candidat amb les línies que coincideixen amb una posició prevista (a menys del 15 % de l'espaiat) menys 0,5 vegades les línies sobrants entre els extrems.

![Posició de les línies de cada família sobre la transversal a V08, les 9 posicions previstes i les dues vores triades.](RESULTATS/figures/tauler_criteri_regularitat.png)

Les quatre cantonades són les interseccions de la primera i l'última línia de cada família. Amb les quatre cantonades i les quatre del quadrat de destí calculem la **homografia** i rectifiquem a 512 × 512, amb una quadrícula 8 × 8 regular superposada per validar-ho.

![Quadrilàter trobat (vermell, el punt groc és la cantonada p0) i vista rectificada amb la quadrícula 8 × 8 per a les quatre imatges de l'exploració.](RESULTATS/figures/tauler_homografia_exemples.png)

| Imatge | Situació | Coincidències (fam. 0 / 1) | Sobrants (fam. 0 / 1) | Valoració preliminar nostra |
|---|---|---|---|---|
| V08 · G078_IMG097 | fàcil, 8 peces | 9 / 9 | 0 / 1 | la quadrícula coincideix amb les caselles i el marc queda fora |
| V18 · G083_IMG042 | perspectiva forta, moqueta | 9 / 9 | 0 / 2 | aproximadament alineada, amb un petit desajust a la vora dreta |
| V14 · G078_IMG000 | 32 peces | 9 / 8 | 4 / 1 | desplaçada: una fila de peces queda fora i entra el marc |
| V07 · G076_IMG025 | 30 peces, moqueta | 8 / 9 | 2 / 1 | una família tria línies de la taula i el quadrilàter surt del tauler |

Hem comprovat també el pas a l'original (§3.4): portem les quatre cantonades a la foto de 3.072 px amb la `Transformacio`, calculem la homografia sobre l'original i verifiquem que és equivalent a compondre la de 640 px amb la matriu d'escala (diferència màxima de 0,0001 px sobre 400 punts del tauler). La vista rectificada des de l'original és més nítida, i és el procediment que farem servir a l'etapa 5.

![Cantonades portades a l'original de V08 i vista rectificada des de la còpia de 640 px i des de l'original.](RESULTATS/figures/tauler_cantonades_original.png)

*Per entendre-ho (annex C): la homografia.*

Abans de seguir, cal recordar les dificultats que va mostrar l'exploració preliminar amb aquesta cadena (§3.5), perquè són les que han guiat la variant:

- **El marc**: la doble línia i la vora del paper són rectes llargues i molt contrastades, paral·leles a la quadrícula i a menys d'una casella. La vora exterior de la quadrícula, en canvi, només té contrast a les caselles fosques (la meitat), perquè les blanques toquen el marge blanc del paper.
- **Les peces**: tapen les vores (sobretot en taulers plens), generen línies falses quan estan alineades i a la vista rectificada apareixen estirades.
- **El fons**: la moqueta de quadres i la taula aporten línies rectes en direccions semblants a les del tauler.
- **La perspectiva**: les línies d'una família no són paral·leles, l'espaiat canvia al llarg del tauler i les dues famílies poden formar angles lluny de 90°.
- El criteri de regularitat decideix cada família **per separat i en 1D**: no comprova que dins del quadrilàter hi hagi un damer de 8 × 8. Per això, quan la vora de la quadrícula queda tapada o té poc contrast, una sèrie que comença a la línia del marc encaixa igual de bé i el quadrilàter queda **desplaçat una fila o una columna**.

### Configuració inicial

La **configuració inicial** és exactament aquesta cadena, sense canviar cap paràmetre respecte a l'exploració (`CODI/tauler/localitzacio.py`, §3.5):

| Pas | Paràmetres |
|---|---|
| Còpia reduïda | 640 × 640 px, amb la `Transformacio` desada |
| Suavitzat i vores | gaussià σ = 1,5; Canny (50, 150) |
| Hough | 1 px, 0,5°, ≥ 80 vots; supressió de no-màxims (8 px, 2°); 60 línies |
| Famílies | k-means (k = 2) sobre (cos 2θ, sin 2θ); fusió de línies a menys de 6 px |
| Criteri de regularitat | 9 línies, raó de perspectiva r de 0,6 a 1,67, tolerància del 15 % de l'espaiat, puntuació = coincidències − 0,5 · sobrants, ≥ 7 coincidències i costat ≥ 120 px |
| Rectificació | homografia de les 4 cantonades a un quadrat de 512 × 512 px |

No hem ajustat cap d'aquests paràmetres. L'exploració va mostrar que el problema no eren les línies que es trobaven (les vores bones hi solen ser) sinó **quina sèrie de 9 es triava**, i canviar σ o els vots no ataca això. A més, mantenir la inicial intacta fa que la comparació amb la variant sigui controlada. A la mostra triga **1,05 s per imatge**, incloent-hi la lectura de la foto original i la reducció.

### Perfils de projecció i transformada de Fourier

Per entendre què fa la rectificació hem calculat els **perfils de projecció** del gradient horitzontal (la suma, per a cada columna, del valor absolut de la derivada en x) i el seu **espectre** amb la FFT, abans i després de rectificar, en tres imatges amb densitats diferents (`NOTEBOOKS/03_localitzacio_tauler.ipynb` §4).

![Perfil de projecció de |∂I/∂x| i mòdul de la seva FFT, abans de rectificar (còpia de 640 px) i després (vista rectificada de 512 px), per a V08 (8 peces), V18 (24) i V20 (32). Les línies vermelles marquen les vores de casella i les freqüències de 8, 16, 24 i 32 cicles.](RESULTATS/figures/tauler_perfils_fourier.png)

**Abans de rectificar, el perfil no és periòdic**: per la perspectiva, l'espaiat de les columnes canvia d'un costat a l'altre, i el perfil barreja la quadrícula amb el marc, la taula i la moqueta. El pic dominant de l'espectre és a 2–6 cicles per amplada, que correspon a l'estructura gran de l'escena (on comença i on acaba el tauler), no a les caselles. **Després de rectificar**, el perfil té un pic a cada línia de la quadrícula (cada 64 px) i l'espectre té pics a 8 cicles per amplada i als seus harmònics. Mesurem la **periodicitat** com la fracció de l'energia de l'espectre que cau a 8, 16 i 24 cicles (±1): és del 37 % a V08, del 68 % a V18 i del 39 % a V20.

Les **peces** afegeixen vores fora de les línies (a V18 hi ha pics secundaris entre les línies, i a V20, amb 32 peces, el pic dominant passa als 24 cicles), però no destrueixen la periodicitat perquè no estan alineades a una freqüència fixa. La **moqueta** és un damer de quadres molt més grans que les caselles: a la foto original aporta energia a freqüències baixes i línies en direccions semblants a les del tauler, que a l'espectre 2D es veuen com a franges. A la vista rectificada només hi és si el quadrilàter n'agafa una part.

![Espectre 2D (logaritme del mòdul de la FFT) de V18 abans i després de rectificar. Els cercles marquen ±8 cicles als eixos i (±4, ±4) a les diagonals.](RESULTATS/figures/tauler_fourier_2d.png)

A l'espectre 2D es veu el mateix: a la foto original, l'energia s'escampa en dues direccions inclinades (les dues famílies de línies, convergents); a la vista rectificada es concentra als eixos, a ±8 cicles, i a les diagonals (±4, ±4), que és la signatura d'un damer de 8 × 8.

*Per entendre-ho (annex C): perfil de projecció.*

*Per entendre-ho (annex C): transformada de Fourier i periodicitat.*

Aquest últim punt és clau per a la pregunta de l'enunciat sobre si la periodicitat ajuda a comparar candidats. Un quadrilàter desplaçat una casella continua tenint línies cada 64 px: la periodicitat és gairebé igual, només canvia la fase. Ho hem comprovat a la mostra (§5.4): comparant el quadrilàter triat per la variant amb els seus 8 veïns desplaçats una casella, **el triat només és el més periòdic a 5 de 20 imatges**. La periodicitat sí que baixa amb errors grossos (el quadrilàter inicial de V17, que salta a la moqueta, té una periodicitat de 0,173, la més baixa), però la moqueta també és un damer i un tauler correcte amb moltes peces pot ser poc periòdic (V06, 0,275). Per tant, no la fem servir ni com a prova d'haver trobat el tauler ni com a criteri de tria.

![Periodicitat (esquerra) i semblança amb el damer (centre) del quadrilàter triat per la variant i del millor dels seus 8 veïns desplaçats una casella, per a les 20 imatges de la mostra; a la dreta, les dues puntuacions en funció del nombre de peces.](RESULTATS/figures/tauler_periodicitat_vs_damer.png)

### Variant: triar el quadrilàter per semblança amb un damer

La variant canvia **una sola idea** respecte a la configuració inicial: **com es tria el quadrilàter final** (`CODI/tauler/verificacio.py`, §5). La detecció de línies, les famílies i el criteri de regularitat són els mateixos. En lloc de quedar-nos amb la millor sèrie 1D de cada família:

1. guardem les **5 millors sèries 1D** de cada família amb el mateix criteri de regularitat (la primera és la que triaria la inicial), cosa que dona 5 × 5 = 25 quadrilàters;
2. a cada quadrilàter li afegim els seus **8 veïns desplaçats una casella** en cada direcció (dx, dy ∈ {−1, 0, +1}), calculats a l'espai rectificat i portats a la foto amb la homografia inversa, de manera que el desplaçament segueix la perspectiva; en total, fins a 225 candidats per imatge;
3. rectifiquem cada candidat a una vista petita de 128 × 128 px en gris (16 px per casella) i calculem la **semblança amb un damer ideal**: el valor absolut de la correlació de Pearson, píxel a píxel, entre la vista i un patró de +1 i −1 que alterna a cada casella;
4. triem el candidat amb la semblança més alta.

![V03: el quadrilàter base guanyador i els seus 8 veïns desplaçats una casella, amb la semblança amb el damer i la periodicitat de cadascun. En vermell, el triat.](RESULTATS/figures/tauler_variant_candidats.png)

A l'exemple de V03, el quadrilàter de la configuració inicial té l'última fila fora i la franja del marc amb les lletres dins (semblança 0,554). Desplaçat una casella cap avall coincideix amb la quadrícula i la semblança puja a 0,669, la més alta dels nou; els que fan entrar més marc o taula baixen a 0,43–0,50. La periodicitat dels nou, en canvi, va de 0,31 a 0,38 i el més periòdic no és el correcte.

Fem servir el **valor absolut** perquè no sabem si la casella de la cantonada que hem triat com a primera és fosca o clara (depèn de l'orientació de la foto): un damer en fase o en contrafase és igual de bo. El desplaçament d'una casella ataca directament l'error típic de la inicial, i les 5 hipòtesis per família donen marge per als casos en què la millor sèrie 1D és d'una altra part de l'escena.

*Per entendre-ho (annex C): correlació amb un patró (ajust de plantilla).*

Hem considerat dues alternatives i les hem descartat amb la mostra de validació (§5.3 i §5.5):

- **La mediana de cada casella** en lloc de la correlació píxel a píxel (la proposta inicial: comparar el signe esperat de les 64 caselles). Resumir cada casella en un valor fa la puntuació insensible a desajustos de fins a mitja casella i a franges del marc: triaria un candidat diferent a 19 de 20 imatges, i a V01 i V02 tria quadrilàters que inclouen el marc.
- **Descartar línies fora de la regió de color de tauler**, amb l'histograma de to i saturació après amb 70 imatges de train (5 per grup, llavor 42, `CODI/tauler/color.py`). Per aprendre'l hem hagut de treure les caixes de les peces, perquè la fusta clara de les peces blanques té el mateix color que la taula. Fins i tot així, el color selecciona tot el paper: amb els quadrilàters de la variant, el 82 % (mediana) dels píxels de l'anell del marc tenen color de tauler, davant del 94 % de dins. **El color no pot distingir el marc de la quadrícula**, que és l'error més freqüent, i a més accepta les rajoles clares de la moqueta. Per això no l'hem fet servir, i la variant canvia només la tria.

![Retroprojecció de l'histograma H-S après amb train, amb peces i sense peces a la regió de referència, sobre quatre imatges de validació.](RESULTATS/figures/tauler_color_train.png)

![V01 i V02: quadrilàter triat puntuant amb la mediana de cada casella i amb la correlació píxel a píxel.](RESULTATS/figures/tauler_variant_mediana_vs_pixel.png)

La variant triga **0,93 s per imatge** sobre la còpia de 640 px (§5.3), i això ja inclou la configuració inicial, de la qual és una ampliació. Sobre test, comptant també la lectura de l'original, ha trigat 0,49 s per imatge (§7). Els temps varien entre execucions segons la càrrega de l'ordinador, però sempre són de l'ordre d'1 s per imatge.

### Localitzador per a l'etapa 5

La configuració final (la variant, triada a la secció 5.4) està empaquetada a `CODI/tauler/localitzador.py` amb la funció `localitzar_tauler(ruta_imatge)` (§8). Llegeix la foto original, la redueix a 640 px, aplica la variant i retorna:

- les **4 cantonades en coordenades de la foto original**, desfent la reducció amb la `Transformacio`;
- la **homografia** de l'original a la vista de 512 × 512 (cada casella, 64 × 64 px), calculada directament amb les cantonades a l'original;
- una **puntuació de confiança**, que és la semblança amb el damer del quadrilàter triat, i una **marca de fallada** quan és inferior a 0,30 (llindar triat amb validació, secció 5.4).

L'objecte retornat sap rectificar la foto i portar punts de la foto a casella (fila, columna), que és el que necessitarà l'etapa 5 amb els punts de suport de les deteccions. L'hem executat sobre totes les imatges de validació i de test, i el resultat és a `RESULTATS/tauler/cantonades_val_test.csv`: una fila per imatge amb les cantonades, els 9 coeficients de la homografia, la puntuació, la marca de fallada i el motiu.

## 4.3 Detector de peces

L'etapa 4 busca **totes les peces de la foto sense dir-ne el tipus ni el color**: un detector d'una sola classe «peça» que torna caixes amb una confiança. Hem fet servir un detector YOLO preentrenat, l'hem ajustat al nostre dataset a Google Colab (amb GPU) i l'hem avaluat en local amb codi propi. L'entrenament és a `NOTEBOOKS/04_deteccio_colab.ipynb` i l'avaluació, a `NOTEBOOKS/04_deteccio_peces.ipynb`.

### Exportació de les dades

`CODI/deteccio/exportar_yolo.py` parteix del **mateix manifest** que la resta del projecte:

- Totes les caixes COCO es reassignen a la classe 0 «peca». Cada imatge té un fitxer `.txt` amb una línia per peça, `0 cx cy w h`, amb el centre i la mida normalitzats per la mida de la imatge (valors entre 0 i 1).
- Les fotos, totes quadrades (3024 o 3072 px), es redueixen a **1024 × 1024** amb la mateixa funció de l'etapa 1. Com que ja són quadrades, **no cal padding** (el marge val 0 a les 2.077 imatges).
- La transformació de cada imatge (escala i marges) es desa a `RESULTATS/deteccio/transformacions_yolo.json`, per tornar les prediccions a la foto original abans d'avaluar.
- Hem comprovat l'anada i la tornada: etiqueta YOLO → caixa a l'original → comparació amb la caixa COCO. L'error màxim és de 0,0023 px i cap caixa s'ha hagut de retallar als límits de la imatge (`RESULTATS/deteccio/resum_exportacio_yolo.json`). El carregador d'Ultralytics llegeix les 1.471 imatges de train (29.732 caixes) i les 302 de val (6.173) sense cap fitxer corrupte.
- Al zip que hem pujat a Colab només hi ha train i val. **Test no hi és**: s'ha exportat en local i no s'ha pogut fer servir mai durant l'entrenament.

![Verificació de l'exportació: a dalt, imatge exportada de 1024 × 1024 amb les etiquetes YOLO llegides del fitxer; a baix, foto original amb les mateixes etiquetes tornades a l'original (verd) sobre les caixes COCO (vermell discontinu).](RESULTATS/figures/deteccio_verificacio_exportacio_yolo.png)

### Resolució d'entrada: 1024 × 1024

L'enunciat proposa una amplada entre 512 i 1024 px. A partir de les caixes anotades hem calculat la mida que tindria una peça a cada resolució (`RESULTATS/deteccio/resum_exportacio_yolo.json`):

| Mida d'entrada | Amplada mediana | Percentil 5 | Mínima | IoU d'una caixa desplaçada 2 px en x i en y |
|---|---|---|---|---|
| 640 | 26,2 px | 20,3 px | 14,8 px | 0,786 |
| 1024 | 42,0 px | 32,5 px | 23,7 px | 0,859 |

A 640 px una peça encara es veu, però les peces estan molt juntes (fins a 32 per foto, sovint tocant-se) i la mètrica exigeix IoU ≥ 0,5: un error de 2 px és el 8 % de l'amplada d'una peça a 640 i el 5 % a 1024. A més, l'etapa 5 necessitarà el punt de suport de cada peça, que és més precís com més píxels té la caixa. El preu és el temps: 1024 té 2,6 vegades més píxels que 640. Per compensar-ho hem triat un model petit. No hem comparat les dues resolucions amb un entrenament: cada entrenament és una sessió de Colab, i la resolució més alta ja ha cabut amb escreix en el temps previst.

### Model i pesos inicials

- **YOLO11s** d'Ultralytics (9,46 milions de paràmetres, 21,8 GFLOPs a 640 px), amb pesos **preentrenats a COCO** (80 classes d'objectes quotidians). El fitxer és `yolo11s.pt` del repositori oficial d'Ultralytics (https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt), amb empremta SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`. Abans d'entrenar hem comprovat que el model té les 80 classes de COCO: **no ha vist mai el nostre dataset** (`NOTEBOOKS/04_deteccio_colab.ipynb` §5).
- En adaptar-lo a una classe, Ultralytics substitueix el cap de classificació de 80 classes per un d'1 classe: es transfereixen 493 dels 499 tensors de pesos, i els 6 restants (els que depenen del nombre de classes) comencen a l'atzar.
- Hem triat **YOLO11 i no YOLO26** (la família més nova de la mateixa versió) perquè YOLO26 està pensat per funcionar sense NMS, i l'enunciat ens demana triar amb validació els paràmetres de la NMS. Hem triat la variant ***s*** i no la *n*, més petita, per tenir més capacitat amb peces petites i juntes; a 1024 px la *s* cabia en una T4 dins de l'hora que ens havíem fixat.

*Per entendre-ho (annex C): *fine-tuning* (ajust fi) d'un detector preentrenat.*

### Configuració d'entrenament

Tots els valors surten d'`RESULTATS/deteccio/entrenament/args.yaml`, que Ultralytics desa amb tots els arguments, inclosos els per defecte:

| Paràmetre | Valor | Comentari |
|---|---|---|
| Èpoques | 50 (màxim) | objectiu: ≈ 1 h en una T4 |
| *Early stopping* | `patience = 10` | s'atura si l'aptitud de val no millora en 10 èpoques |
| Aptitud (*fitness*) | mAP50-95 de val | criteri per desar `best.pt` i per a l'*early stopping* |
| Mida d'entrada | 1024 | vegeu més amunt |
| Lot | 16 | valor per defecte |
| Llavor | 42, `deterministic = True` | `config.LLAVOR` |
| Optimitzador | `auto` → **AdamW**, lr = 0,002, *momentum* 0,9 | amb menys de 10.000 iteracions, Ultralytics tria AdamW amb lr = 0,002·5/(4 + nombre de classes); el `lr0 = 0,01` d'`args.yaml` és el valor per defecte, que `auto` ignora (ho diu el registre de l'entrenament) |
| Taxa d'aprenentatge | 3 èpoques d'escalfament i baixada lineal fins a l'1 % a l'època 50 | per defecte |
| Precisió | mixta (AMP, FP16) | per defecte a la GPU |
| `close_mosaic` | 10 | les 10 darreres èpoques sense mosaic (per defecte) |

Les **augmentacions** són les per defecte d'Ultralytics 8.4.239, sense tocar-ne cap: mosaic de 4 imatges (probabilitat 1), translació del 10 %, escala entre 0,5× i 1,5×, volteig horitzontal (probabilitat 0,5) i variacions de to, saturació i lluminositat (0,015 / 0,7 / 0,4). No hi ha rotacions, cisallament, perspectiva, volteig vertical, *mixup*, *cutmix* ni *copy-paste*. Com que Colab té la biblioteca Albumentations instal·lada, Ultralytics també hi afegeix desenfocament, desenfocament de mediana, conversió a grisos i CLAHE, cadascun amb probabilitat 0,01.

*Per entendre-ho (annex C): mosaic.*

### Com ha anat l'entrenament

`NOTEBOOKS/04_deteccio_colab.ipynb` §6–9 i `NOTEBOOKS/04_deteccio_peces.ipynb` §1:

- L'entrenament ha durat **28,4 minuts** en una Tesla T4 (≈ 51 s d'entrenament i ≈ 5 s de validació per època, uns 10 GB de memòria de GPU).
- L'*early stopping* l'ha aturat a l'**època 29 de 50**: la millor aptitud (mAP50-95 de val = 0,941) s'ha assolit a l'**època 19** i no ha millorat en les 10 següents. El model que fem servir és el de l'època 19 (`best.pt`).
- Per tant, la **fase final sense mosaic** (èpoques 41–50) **no s'ha executat**: el model s'ha entrenat sempre amb mosaic. A més, a l'època 29 la taxa d'aprenentatge encara era el 45 % de la inicial, és a dir, el calendari de la taxa s'ha tallat a mig camí. No sabem si les èpoques que falten haurien millorat les caixes; per saber-ho caldria un altre entrenament, i amb els resultats de la secció 5.6 no ho hem considerat necessari.
- **Canvi de Google Drive al disc local de Colab.** Havíem preparat el notebook per desar l'entrenament a Google Drive i poder-lo reprendre si Colab es desconnectava, però el muntatge de Drive fallava amb el nostre compte. L'hem adaptat per treballar al disc local de la màquina de Colab: el zip es puja des del navegador i els resultats es descarreguen en un zip al final. El preu era que una desconnexió ens hauria obligat a començar de nou; no ha passat (l'entrenament s'ha fet d'una tirada).

![Corbes d'entrenament (Colab): pèrdues de caixa, de classificació i DFL a train i a val, i mètriques d'Ultralytics a val per època. Línia verda: millor època (19); línia de punts: aturada (29); franja grisa: èpoques sense mosaic que no s'han arribat a fer.](RESULTATS/figures/deteccio_corbes_entrenament.png)

Les mètriques d'Ultralytics a val ja són gairebé perfectes a l'**època 1** (P = 0,994, R = 0,997, mAP50 = 0,999): detectar les peces amb IoU ≥ 0,5 és fàcil per a un model preentrenat. El que millora al llarg de l'entrenament és el **mAP50-95** (de 0,888 a 0,941), que exigeix caixes cada vegada més ajustades (IoU de 0,5 a 0,95). Les pèrdues de train baixen de manera gairebé contínua; les de val oscil·len, amb pics a les èpoques 3, 9, 13 i 17 que coincideixen amb caigudes del mAP50-95. Una explicació probable és que, amb la taxa d'aprenentatge encara alta, el model canvia prou d'una època a l'altra per moure l'ajust de les caixes; aquesta oscil·lació és la que ha fet que 10 èpoques seguides no superessin la 19. La pèrdua de val és més baixa que la de train (fora dels pics) perquè les imatges de train passen per mosaic i les altres augmentacions, i són més difícils que les de val.

*Per entendre-ho (annex C): *early stopping* (parada anticipada) i aptitud.*

### Inferència i retorn a la foto original

En local (CPU), prediem amb `best.pt` sobre les **mateixes imatges exportades** de 1024 px i desfem la reducció de cada imatge amb `transformacions_yolo.json` (`CODI/deteccio/inferencia.py`). Desem totes les caixes amb confiança ≥ 0,001 a `RESULTATS/deteccio/deteccions/`, de manera que el llindar definitiu es pot triar sense tornar a executar la xarxa. La IoU de la NMS, en canvi, s'aplica dins de la predicció, i per això hem desat les prediccions de val amb sis valors diferents (0,3–0,8).

*Per entendre-ho (annex C): NMS (supressió de no-màxims).*

### Mètriques pròpies

`CODI/deteccio/metriques.py` implementa el protocol de l'enunciat:

1. Deteccions i anotacions al **mateix sistema de coordenades**: la foto original.
2. **Emparellament u a u, voraç per confiança**, imatge per imatge: recorrem les deteccions de més a menys confiança, i cadascuna s'emporta l'anotació encara lliure amb què té més IoU, si aquesta és ≥ 0,5.
3. TP = deteccions emparellades, FP = deteccions sense parella, FN = anotacions sense parella.
4. **Recomptes agregats globalment**: sumem TP, FP i FN de totes les imatges i només després calculem P, R i F1. No fem cap mitjana per imatge ni per classe (només n'hi ha una).
5. Cada FP es classifica com a **duplicat** (IoU ≥ 0,5 amb una peça que ja tenia una detecció de més confiança), **mal localitzada** (IoU entre 0,1 i 0,5 amb alguna peça) o **fons** (IoU < 0,1 amb totes les peces anotades; per exemple, una peça capturada).
6. Opcionalment calculem l'**AP@0,5** amb les mateixes deteccions i el mateix emparellament, interpolant la precisió a 101 valors de recall com fan COCO i Ultralytics.

*Per entendre-ho (annex C): IoU (intersecció sobre unió).*

*Per entendre-ho (annex C): precisió, recall i F1 en detecció.*

*Per entendre-ho (annex C): emparellament u a u per ordre de confiança.*

## 4.4 Integració: punt de suport, filtratge espacial, classificació i caselles

L'etapa 5 encadena les tres anteriors (`NOTEBOOKS/05_integracio.ipynb`, codi a `CODI/integracio/`). Per a cada foto partim de les **cantonades i la homografia H** de l'etapa 3 (`RESULTATS/tauler/cantonades_val_test.csv`), de les **deteccions** de l'etapa 4 (NMS 0,6 i llindar 0,37, `RESULTATS/deteccio/deteccions_val_test.csv`) i de la **CNN** de l'etapa 2 (`RESULTATS/models/classificador_final/`). Tots els paràmetres nous els hem triat amb validació i els hem desat a `RESULTATS/integracio/sistema_final.json` abans de mirar test.

### Punt de suport

Per saber si una peça és sobre el tauler i a quina casella és, necessitem un punt per peça. **El centre de la caixa no serveix**: la càmera mira el tauler de biaix, la peça s'aixeca cap a la part de dalt de la foto, i el centre de la caixa cau damunt de la casella del darrere. El que és a la casella és la **base**.

La base d'una peça és un disc que, vist de biaix, es veu com una el·lipse. El costat de baix de la caixa toca el punt més proper a la càmera d'aquesta el·lipse; el centre del disc queda una mica més amunt. Per això definim

    punt de suport = (x + w/2,  y + h − f·w),

on f és una fracció de l'amplada de la caixa. Amb f = 0 tenim el punt mig del costat de baix, que és el que vam fer servir a l'etapa 4 per comptar què queia fora del tauler. El valor f = **0,30** l'hem triat amb validació (secció 5.8).

*Per entendre-ho (annex C): el punt de suport.*

### Filtratge espacial

El detector treballa sobre la **foto sencera**. Si li passéssim només el tauler retallat, tallaríem les peces altes, que sobresurten del quadrilàter. Però a la foto sencera també hi ha peces capturades i objectes de la taula. El filtre porta el punt de suport de cada detecció a la vista rectificada (512 × 512 px, 64 px per casella) i **conserva la detecció si cau dins del tauler ampliat un marge de m caselles** per cada costat. Hem triat amb validació (secció 5.8):

- un marge de **m = 0,75 caselles**;
- **no filtrar** les imatges amb el tauler marcat com a fallada a l'etapa 3, perquè el seu quadrilàter no és fiable.

*Per entendre-ho (annex C): filtratge espacial.*

### Classificació de les deteccions

Per a cada detecció conservada retallem la caixa de la **foto original** a resolució completa amb exactament el procediment de l'etapa 2 (`ClassificadorPeces.classificar_caixes`: marge del 10 %, marges grisos fins a quadrat, 64 px, `INTER_AREA` i la normalització de train) i la classifiquem amb la CNN. No fem servir la vista rectificada: la homografia aplana el pla del tauler però **deforma les peces**, que no són en aquest pla, i la CNN s'ha entrenat amb retalls de la foto.

De cada detecció desem dues puntuacions que **no combinem**: la **confiança del detector** («aquí hi ha una peça», etapa 4) i la **probabilitat del classificador** de la classe predita («és aquesta peça», etapa 2). Responen preguntes diferents, i mantenir-les separades ens permet saber quina de les dues etapes dubta.

### Assignació a caselles

Seguim la convenció de l'enunciat: **files 0–7 de dalt a baix i columnes 0–7 d'esquerra a dreta, segons la vista rectificada**. La cantonada de la foto amb x + y més petita va a dalt a l'esquerra. No identifiquem el costat de les blanques ni fem servir la notació a1–h8, perquè el dataset no inclou l'orientació del tauler.

1. **Casella natural.** El punt de suport rectificat (u, v) cau a la casella (fila, columna) = (⌊v / 64⌋, ⌊u / 64⌋). Si cau al marge del filtre (fora de la quadrícula), li toca la casella de la vora més propera.
2. **Conflictes.** Si dues peces cauen a la mateixa casella (impossible en una partida), resolem totes les peces de la foto alhora amb una **assignació òptima** (algorisme hongarès). Cada peça va a una casella diferent i la suma de les distàncies² entre cada punt i el centre de la seva casella és mínima. Sense conflictes, el resultat és la casella natural. Amb un conflicte, es mou a una casella **veïna** lliure la peça que costa menys de moure, que és la que té el punt més a prop de la frontera. Si no hi ha cap casella veïna lliure, la peça queda sense casella.
3. **Caselles dubtoses.** Marquem una casella com a dubtosa si:
   - la probabilitat del classificador és inferior a **0,8**, llindar triat amb validació (secció 5.8);
   - el punt és a menys de **0,1 caselles** d'una línia interior de la quadrícula; és la dispersió típica del punt de suport mesurada a validació;
   - o la peça s'ha mogut per un conflicte.
4. **Tauler marcat com a fallada.** Construïm la matriu igualment, però amb un **avís** que la invalida sencera. També avisem quan hi ha peces amb el punt al marge (fora de la quadrícula) o peces mogudes per conflictes, perquè solen indicar un quadrilàter desplaçat. Els avisos no canvien cap resultat.

*Per entendre-ho (annex C): l'assignació òptima (algorisme hongarès).*

### Representació i funció d'extrem a extrem

La sortida és una **matriu 8 × 8 d'abreviatures**: tipus (R rei, D dama, T torre, A alfil, C cavall, P peó) i color (B blanc, N negre), amb «·» per a les caselles buides. Les dubtoses porten un «?». Per exemple, aquesta és la sortida per a la imatge T04 de test (`NOTEBOOKS/05_integracio.ipynb` §7.6), on totes les peces són correctes:

```
       0    1    2    3    4    5    6    7
  0    ·   PN    ·    ·    ·    ·   PB    ·
  1   RN   PN    ·    ·    ·    ·   PB   RB
  2   AN   PN    ·    ·    ·   CB   PB    ·
  3    ·    ·    ·    ·    ·   PB   CB   AB
  4   DN    ·    ·   PN    ·    ·    ·   TB
  5   TN   TN    ·    ·    ·    ·    ·    ·
  6    ·   AN   PN   AB    ·    ·    ·   TB
  7    ·    ·    ·   PN   PB    ·    ·    ·
```

També dibuixem un **diagrama** amb tres panells: la foto amb el quadrilàter, les deteccions i els punts de suport; la vista rectificada amb la quadrícula; i el tauler 8 × 8 amb les caselles dubtoses vorejades de taronja (figures de la secció 6.4).

La funció `analitzar_tauler(ruta_imatge)` (`CODI/integracio/integrar.py`) fa tot el procés sobre una foto qualsevol, **sense memòria cau**: localitza el tauler, detecta les peces a la foto reduïda a 1024 px, calcula els punts de suport, filtra, classifica i construeix la matriu. Retorna la matriu i la figura. La primera crida triga uns 8 s perquè carrega els models; després, **≈ 1,2 s per imatge en CPU** (mitjana de les 20 imatges de validació): ≈ 0,4–0,8 s el tauler, ≈ 0,5 s el detector i menys de 0,1 s la CNN. Sobre les 20 imatges de la mostra fixa de validació dona la mateixa matriu que la cadena avaluada en 19. La diferència és una casella on la CNN ja dubtava (p = 0,51): el detector llegeix la reducció feta en memòria en lloc de la imatge exportada en JPEG, les caixes es mouen molt poc (IoU ≥ 0,963) i la classe d'aquella peça canvia (§8).

# 5. Experiments i resultats

## 5.1 Classificador: configuració base (validació)

Tots els resultats d'aquesta secció són de **validació**. El conjunt de test no s'ha fet servir; es reserva per a l'avaluació final del model triat a la fase 2B.

### Corbes d'aprenentatge a 96 px

![Pèrdua, accuracy i macro-F1 de train i de validació a cada època, configuració base a 96 px. La línia discontínua marca la millor època (15).](RESULTATS/figures/cnn_base_96px_corbes.png)

L'entrenament a 96 px s'ha aturat a l'època 20 per la parada anticipada; la **millor època és la 15** (`NOTEBOOKS/02_classificacio_peces.ipynb` §2.4 i §3.1). Cada època ha trigat 156 s de mitjana (train i avaluació de validació) i l'entrenament sencer, 52,1 min. De les corbes en traiem tres observacions:

- **La xarxa aprèn bé train.** La pèrdua de train baixa de manera suau fins a 0,010 i l'accuracy de train arriba al 99,8 %: la xarxa petita no es queda curta.
- **La validació oscil·la molt d'una època a l'altra.** La macro-F1 de validació passa de 0,962 (època 10) a 0,855 (època 11) i torna a 0,961 (època 12). Hi veiem dues causes probables: la taxa d'aprenentatge és constant, de manera que els passos de l'optimitzador continuen sent grans al final de l'entrenament, i la validació són només 3 sessions de captura, de manera que un petit canvi del model pot fer fallar alhora molts retalls d'una mateixa sessió.
- **Hi ha una mica de sobreajust.** A la millor època, la macro-F1 és de 0,994 a train i de 0,976 a validació. És esperable sense augmentació ni regularització.

*Per entendre-ho (annex C): llegir unes corbes d'aprenentatge.*

Aquesta oscil·lació té una conseqüència metodològica. Com que triem l'època amb la millor macro-F1 de validació entre valors que pugen i baixen, el valor de validació del model triat és una mica **optimista**: hem triat un pic. Per això l'estimació honesta del rendiment serà la de test, i en comparar configuracions no donarem per bona una diferència més petita que aquesta oscil·lació.

### Mètriques i matriu de confusió del millor model

| Mètrica (validació, 6.173 retalls) | 96 px |
|---|---|
| Accuracy | 0,9844 |
| Macro-F1 | 0,9762 |
| Errors | 96 (1,56 %) |

![F1 per classe (esquerra; barres fosques = peces negres) i matriu de confusió normalitzada per files (dreta), a validació, configuració base a 96 px.](RESULTATS/figures/cnn_base_96px_val_f1_confusio.png)

La F1 per classe va de 0,942 (cavall blanc) a 0,995 (rei blanc) (§3.2). Les classes més difícils són els **cavalls** (CB 0,942, CN 0,952), l'**alfil negre** (0,952) i les **dames** (0,970 i 0,973). Les dames són les classes minoritàries (≈ 2 % de les caixes), però no són les pitjors: en aquesta configuració, el desequilibri no sembla la causa principal dels errors.

*Per entendre-ho (annex C): la matriu de confusió.*

### Primers errors: tipus, color o tots dos

Com que les etiquetes 0–5 són les negres i les 6–11 les blanques amb el mateix ordre de tipus, una confusió entre etiquetes a ±6 és una **confusió de color**, i una entre etiquetes del mateix color és una **confusió de tipus** (§3.3):

| Tipus d'error | Errors | % dels errors |
|---|---|---|
| Tipus (mateix color, una altra peça) | 93 | 96,9 |
| Tipus i color | 3 | 3,1 |
| Només color | 0 | 0 |

La xarxa **no confon mai només el color**: distingir les peces negres de les blanques (de color crema) és fàcil. La dificultat és la **forma**. Les confusions més freqüents són peó blanc → cavall blanc (18), peó negre → alfil negre (12), cavall negre → alfil negre (7) i peó negre → cavall negre (6).

![Vint-i-quatre retalls de validació mal classificats, triats a l'atzar amb la llavor fixa: classe real → predita (probabilitat de la predita). El color del títol indica el tipus d'error.](RESULTATS/figures/cnn_base_96px_val_errors.png)

Mirant els retalls mal classificats (§3.4), hi veiem tres causes que es repeteixen:

1. **Una altra peça dins el retall.** Sovint, la caixa d'un peó conté davant o darrere una peça més gran que ocupa bona part del retall, i la xarxa classifica la peça més visible (diversos PB → CB amb probabilitats de 0,92 a 1,00). És la conseqüència del solapament que vam mesurar en triar el marge: fins i tot sense marge, el 43,6 % dels retalls tenen més d'un 10 % de superfície ocupada per altres peces.
2. **Vistes gairebé zenitals** (grup G078): vist des de dalt, un peó és un cercle i es confon amb una torre o un rei.
3. **Peces negres sobre caselles fosques** (grup G083), amb poc contrast entre la peça i el fons.

Molts errors tenen probabilitats baixes (0,5–0,6), és a dir, la xarxa dubta. Els errors molt segurs corresponen sobretot a retalls dominats per una altra peça.

### Primera comparació de resolució: 64 px davant 96 px

Hem entrenat **exactament la mateixa configuració** amb els retalls de 64 px; només canvia la mida d'entrada (§3.5):

| Validació | 96 px | 64 px |
|---|---|---|
| Accuracy | 0,9844 | 0,9887 |
| Macro-F1 | 0,9762 | 0,9835 |
| Millor època / èpoques entrenades | 15 / 20 | 11 / 16 |
| Temps mitjà per època | 156 s | 66 s |
| Retalls de train a disc | 784 MB | 348 MB |

![Corbes d'aprenentatge de la mateixa configuració amb retalls de 64 px.](RESULTATS/figures/cnn_base_64px_corbes.png)

A 64 px, la xarxa obté una macro-F1 de validació una mica més alta, és **2,4 vegades més ràpida** i ocupa menys de la meitat de memòria. La F1 millora sobretot en el cavall blanc (+0,037), l'alfil negre i la dama blanca (+0,019 cadascun). Però la diferència de macro-F1 (0,007) és **més petita que l'oscil·lació entre èpoques**: a 96 px, entre les èpoques 15 i 20, la macro-F1 de validació va de 0,925 a 0,976, i a 64 px, entre les èpoques 11 i 16, de 0,927 a 0,984. Amb un sol entrenament per mida no podem dir que 64 px sigui millor; sí que podem dir que **no és pitjor** i que és molt més barata.

Esperàvem que el detall de 96 px ajudés a distingir peces semblants. Una hipòtesi per explicar que no sigui així és que, a 64 px, la peça encara ocupa uns 53 px, suficients per veure'n la silueta, i que els filtres de les últimes capes cobreixen una fracció més gran de la peça. La decisió final de resolució es prendrà a la fase 2B, amb validació i amb la configuració final.

## 5.2 Classificador: modificacions i elecció del model (validació)

Tots els resultats d'aquesta secció són de **validació** i surten de `NOTEBOOKS/02_classificacio_peces.ipynb` §4.4–4.5. Cada configuració s'ha entrenat amb el protocol estable (secció 4.1) i amb les llavors 42 i 43; avaluem sempre el model de l'última època.

| Configuració | Macro-F1 llavor 42 | Macro-F1 llavor 43 | Macro-F1 mitjana | Accuracy mitjana | Rang de la macro-F1 a les 5 últimes èpoques | Temps per època |
|---|---|---|---|---|---|---|
| `base_64` | 0,9863 | 0,9895 | 0,9879 | 0,9923 | 0,0035 | 56 s |
| `lrconst_64` | 0,9576 | 0,9692 | 0,9634 | 0,9751 | 0,0337 | 55 s |
| `aug_64` | 0,9850 | 0,9747 | 0,9798 | 0,9884 | 0,0070 | 63 s |
| `aug_esborrat_64` | 0,9787 | 0,9814 | 0,9800 | 0,9881 | 0,0057 | 64 s |
| `pesos_64` | 0,9865 | 0,9864 | 0,9864 | 0,9904 | 0,0027 | 56 s |
| `base_96` | 0,9833 | 0,9851 | 0,9842 | 0,9905 | 0,0059 | 133 s |

![Macro-F1 de validació a cada època per a les sis configuracions (línia contínua: llavor 42; discontínua: llavor 43). A la dreta, ampliació de les últimes èpoques.](RESULTATS/figures/cnn_2B_corbes_validacio.png)

Aplicant la regla de decisió (comparació aparellada, `exp.comparar`):

| Comparació (mateixa llavor) | Δ llavor 42 | Δ llavor 43 | Soroll de la referència | Decisió |
|---|---|---|---|---|
| cosinus (`base_64`) davant taxa constant (`lrconst_64`) | +0,0287 | +0,0203 | 0,0115 | **s'adopta** |
| `aug_64` davant `base_64` | −0,0013 | −0,0148 | 0,0032 | no |
| `aug_esborrat_64` davant `aug_64` | −0,0063 | +0,0067 | 0,0103 | no |
| `pesos_64` davant `base_64` | +0,0002 | −0,0031 | 0,0032 | no |
| `base_96` davant `base_64` | −0,0029 | −0,0044 | 0,0032 | no |

Què n'hem après:

- **La taxa decreixent és el canvi que més pesa.** El cosinus supera la taxa constant a totes dues llavors (+0,0245 de mitjana, el doble del soroll) i, sobretot, és estable: a les 5 últimes èpoques la macro-F1 es mou en un rang de 0,0035, davant de 0,0337 amb taxa constant. Amb taxa constant, el model final depèn de l'època en què parem: amb la llavor 42, el cavall negre queda amb una F1 de 0,793. Això confirma la hipòtesi de la fase 2A: l'oscil·lació venia de la taxa constant, no de la validació.
- **El soroll d'entrenament és d'unes 3 mil·lèsimes.** La mateixa configuració `base_64` dona 0,9863 i 0,9895 segons la llavor. Totes les altres diferències amb la base són d'aquest ordre o tenen signes diferents segons la llavor.
- **L'augmentació elimina el sobreajust però no millora la validació.** La distància entre la macro-F1 de train i la de validació passa de 0,0121 a 0,0008 (§4.4), però la macro-F1 de validació baixa (−0,0013 i −0,0148). Ho interpretem així: la base ja generalitza bé a sessions noves del mateix entorn, i amb 15 èpoques la xarxa amb augmentació encara no ha après del tot train (0,981 de macro-F1 de train sobre retalls augmentats). Potser necessitaria més èpoques, però provar-ho seria canviar dues coses alhora.
- **L'esborrat aleatori perjudica les peces que es distingeixen per un detall.** Té la F1 més baixa del cavall negre (0,950): tapar el cap del cavall esborra justament el que el distingeix.
- **La pèrdua ponderada no aporta res de manera consistent.** Millora la dama blanca (F1 de 0,985 a 0,992), però empitjora una mica l'alfil i el cavall negres. És coherent amb el que vam veure a la 2A: les classes minoritàries no són les pitjors; la dificultat és la forma.
- **96 px no és millor que 64 px**, ni tan sols amb el protocol estable, i costa 2,4 vegades més per època (133 s davant 56 s) i 2,25 vegades més memòria (784 MB de retalls de train davant 348 MB).

![F1 per classe a validació (mitjana de les dues llavors) per a cada configuració (esquerra) i diferència amb base_64 (dreta).](RESULTATS/figures/cnn_2B_f1_per_classe.png)

**Model final: `base_64` amb la llavor 42.** Són retalls de 64 px i Adam 10⁻³ amb decreixement en cosinus durant 15 èpoques, avaluant el model de l'última època, sense augmentació ni pesos de classe. A validació obté una macro-F1 de 0,9863 i una accuracy de 0,9913. Respecte a la configuració inicial de la 2A, doncs, la **modificació justificada que adoptem és la taxa d'aprenentatge decreixent amb èpoques fixes**. Les altres quatre modificacions (augmentació, esborrat aleatori, pèrdua ponderada i resolució) les hem comparat de manera controlada i no les adoptem. No hem afegit una tercera llavor: la segona millor configuració (`pesos_64`) ja empitjora la base amb la llavor 43, i cap resultat de la llavor 44 podria fer-la complir la regla.

*Per entendre-ho (annex C): per què un resultat negatiu també és un resultat.*

## 5.3 Classificador: avaluació final a test

Hem avaluat **una sola vegada** el model final a test, sense canviar res després (`NOTEBOOKS/02_classificacio_peces.ipynb` §5):

| Mètrica | Validació (6.173 retalls) | Test (7.237 retalls) |
|---|---|---|
| Accuracy | 0,9913 | **0,9842** |
| Macro-F1 | 0,9863 | **0,9751** |
| Errors | 54 | 114 (1,58 %) |
| Pèrdua (entropia creuada) | 0,0317 | 0,0455 |

La macro-F1 baixa 0,011 de validació a test. És el que esperàvem per dos motius: test és més dens (21,4 % d'imatges amb les 32 peces, el doble que validació; secció 2.4) i, per tant, té més oclusions; i, encara que ja no triem cap pic d'època, la configuració l'hem triat amb validació, de manera que el valor de validació és lleugerament optimista. **El resultat que reportem és el de test.**

![F1 per classe a test (esquerra; barres fosques = peces negres) i matriu de confusió normalitzada per files (dreta), model final.](RESULTATS/figures/cnn_final_test_f1_confusio.png)

| Classe | DN | CN | RN | AN | AB | TN | DB | RB | CB | PN | TB | PB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 a test | 0,935 | 0,952 | 0,956 | 0,962 | 0,978 | 0,980 | 0,981 | 0,982 | 0,987 | 0,992 | 0,998 | 0,998 |

Les **quatre classes amb la F1 més baixa són negres** (dama, cavall, rei i alfil); totes les blanques estan per sobre de 0,978. Per sessions de test, G087 és la més difícil (55 errors, macro-F1 0,969), davant de G091 (28 errors, 0,981) i G099 (31 errors, 0,972) (§5).

## 5.4 Localització del tauler: valoració a validació i elecció

Hem aplicat les dues configuracions a les 20 imatges de la mostra fixa de validació i hem valorat cada resultat visualment (`NOTEBOOKS/03_localitzacio_tauler.ipynb` §6). Per a cada imatge mirem dues vistes: el quadrilàter sobre la foto original i la vista rectificada **estesa**, que inclou una casella de marge al voltant del quadrilàter perquè es vegi si el marc queda fora i si s'ha perdut alguna fila. Els criteris, que segueixen els de l'enunciat, són:

| Valoració | Criteri |
|---|---|
| correcte | el quadrilàter inclou les 64 caselles, exclou el marc i la quadrícula 8 × 8 coincideix amb les caselles (desajust inferior a un quart de casella) |
| parcial | error d'una fila o columna com a màxim (entra una franja del marc i en queda fora una fila o columna), o quadrícula amb un desajust de més d'un quart de casella |
| incorrecte | quadrilàter sobre línies de la taula o de la moqueta, error de més d'una fila, quadrícula no alineada amb les caselles o cap quadrilàter |

La valoració la va proposar Claude, l'eina d'IA que hem fet servir de suport, mirant les figures. Després l'hem revisada i **confirmada tots dos**: les 70 valoracions del fitxer coincideixen amb la proposta. Està desada a `RESULTATS/tauler/valoracio_visual_mostres.csv`, amb el motiu de cada cas i les columnes `valoracio_proposta` i `valoracio_confirmada`.

| Configuració (20 imatges de validació) | Correcte | Parcial | Incorrecte |
|---|---|---|---|
| Inicial | 4 | 7 | 9 |
| Variant | **19** | 0 | 1 |

![Configuració inicial a les 20 imatges de validació: quadrilàter sobre l'original, amb la valoració proposada de cada imatge.](RESULTATS/figures/tauler_valoracio_val_inicial_quadrilaters.png)

![Configuració inicial: vistes rectificades esteses (una casella de marge) amb la quadrícula 8 × 8.](RESULTATS/figures/tauler_valoracio_val_inicial_rectificades.png)

![Variant a les 20 imatges de validació: quadrilàter sobre l'original.](RESULTATS/figures/tauler_valoracio_val_variant_quadrilaters.png)

![Variant: vistes rectificades esteses amb la quadrícula 8 × 8.](RESULTATS/figures/tauler_valoracio_val_variant_rectificades.png)

Amb la **configuració inicial**, els 7 parcials són tots el mateix error: la sèrie de línies està desplaçada una posició, de manera que entra la franja del marc d'un costat i en queda fora una fila o columna de l'altre. Els 9 incorrectes són quadrilàters que salten a la taula (V07) o a la moqueta (V17), desplaçaments de dues files (V02, V05, V10) i quadrícules que no s'alineen amb les caselles (V01, V06, V11, V14). La **variant** corregeix tots els desplaçaments d'una fila o columna i també els salts a la taula i a la moqueta: 7 de 7 correctes a densitat baixa i mitjana i 5 de 6 a densitat alta. L'únic incorrecte és V14 (secció 6.2).

**Triem la variant com a configuració final.** La diferència (19 correctes davant de 4) és molt més gran que qualsevol dubte de la valoració visual. El seu cost en temps és acceptable: de l'ordre d'1 s per imatge, com la configuració inicial (secció 4.2).

Hem de dir, però, que **aquest resultat de validació és optimista**: hem dissenyat la variant mirant aquestes mateixes 20 imatges (hi hem descartat la mediana per casella i el color perquè hi fallaven). L'estimació honesta és la de test (secció 5.5).

### Llindar de confiança

L'etapa 5 necessita saber quan no es pot fiar del tauler. Fem servir com a confiança la **semblança amb el damer** del quadrilàter triat i hem fixat un llindar amb validació (§6.3). La mostra només té un incorrecte, massa poc per fixar-lo, de manera que hem localitzat les 302 imatges de validació i hem valorat també, amb els mateixos criteris, les **10 de fora de la mostra amb la puntuació més baixa** (B01–B10 al CSV), que són les candidates més probables a fallada.

![Esquerra: puntuació de les imatges de validació valorades (mostra i 10 més baixes de fora) segons la valoració. Dreta: histograma de la puntuació de les 302 imatges de validació, amb el llindar de 0,30.](RESULTATS/figures/tauler_confianca_val.png)

![Les 10 imatges de validació de fora de la mostra amb la puntuació més baixa (variant), amb la valoració proposada.](RESULTATS/figures/tauler_val_puntuacio_baixa.png)

De les 10, **8 són correctes**: taulers plens on les peces tapen moltes caselles i fan baixar la correlació (0,400–0,455). Una és parcial (B10, 0,468, un tauler amb el paper doblegat) i una és incorrecta (B01, G076_IMG077, 0,128: el quadrilàter surt a la taula). Per tant, la puntuació baixa sobretot per la densitat de peces, i un llindar alt marcaria com a fallades molts taulers correctes. Hem fixat el llindar a **0,30**, entre la fallada grossa (0,128) i els taulers plens correctes (≥ 0,400). Amb aquest llindar marquem 1 de les 302 imatges de validació. Com que les fallades per desplaçament tenen puntuacions de 0,47 o més, el llindar **només avisa de les fallades grosses** (secció 6.2).

## 5.5 Localització del tauler: avaluació final a test

Només després de triar la variant i el llindar hem triat 20 imatges de test amb el **mateix criteri estratificat** que a validació (repartiment proporcional entre els tres grups, estrats per nombre de peces i llavor 42; `RESULTATS/particions/mostra_tauler_test.csv`): 7 de G087, 7 de G091 i 6 de G099, amb 6 imatges de densitat baixa, 7 de mitjana i 7 d'alta segons els terços de test. Hi hem aplicat **només la variant** i hem fet la mateixa valoració visual (§7). Després de veure-la no hem canviat res.

| Configuració triada (20 imatges de test) | Correcte | Parcial | Incorrecte |
|---|---|---|---|
| Variant | **18** | 1 | 1 |

![Variant a les 20 imatges de test: quadrilàter sobre l'original, amb la valoració proposada i la puntuació de confiança.](RESULTATS/figures/tauler_valoracio_test_quadrilaters.png)

![Variant a test: vistes rectificades esteses amb la quadrícula 8 × 8.](RESULTATS/figures/tauler_valoracio_test_rectificades.png)

A test, la variant localitza correctament 18 de 20 taulers, gairebé com a validació (19 de 20). Les dues fallades són dues de les sis imatges de la mostra amb 32 peces, totes dues de G099: **T19** està desplaçat una fila (entra el marc de dalt i la fila de peces blanques del fons queda fora) i **T20**, dues files cap a la taula (les dues files de peces negres queden fora). Les altres quatre imatges amb 32 peces (T06, T07, T13 i T14) són correctes. Cap de les dues queda marcada pel llindar (0,496 i 0,592). La valoració de test també l'hem confirmat tots dos.

El localitzador s'ha aplicat a les 302 imatges de validació i les 304 de test, i el resultat és a `RESULTATS/tauler/cantonades_val_test.csv` (§8). Troba un quadrilàter a les 606 imatges; la confiança mediana és de 0,638 a validació i de 0,609 a test, i el llindar en marca 1 de validació (B01) i 4 de test. Mirant-les per sobre, sense canviar res, les 4 de test també són fallades reals: un quadrilàter petit sobre una part del tauler (G087_IMG076, 0,102) i tres quadrícules no alineades (0,27–0,29). Les cantonades del CSV coincideixen exactament amb les de les mostres, i la homografia desada porta les cantonades al quadrat de 512 px amb un error màxim de 7·10⁻⁵ px.

## 5.6 Detector: tria del llindar de confiança i de la NMS (validació)

### Comprovació de les coordenades

Abans de calcular cap mètrica hem comprovat que les deteccions són a la foto original (`NOTEBOOKS/04_deteccio_peces.ipynb` §2). Les deteccions emparellades tenen una IoU mediana de **0,963** amb la seva anotació, i el 95 % la tenen per sobre de 0,904. Si oblidem desfer la reducció a 1024 px, no s'emparella **cap** de les 6.174 deteccions. A les tres fotos de validació triades a l'atzar, cada peça anotada té una caixa a sobre.

![Comprovació sobre la foto original (validació): anotacions en vermell discontinu, deteccions amb confiança ≥ 0,5 en verd.](RESULTATS/figures/deteccio_verificacio_coordenades_originals.png)

### Les nostres mètriques davant les d'Ultralytics

A Colab, l'avaluador d'Ultralytics va donar per a `best.pt` a val P = 0,9997, R = 0,9992 i mAP50 = 0,9999 (conf ≥ 0,001, NMS 0,7). Ho hem recalculat amb el nostre codi sobre les mateixes condicions (§3.2):

| Validació, NMS 0,7 | Llindar | P | R | F1 | AP@0,5 |
|---|---|---|---|---|---|
| Ultralytics (Colab, GPU) | F1 màxima suavitzada | 0,9997 | 0,9992 | 0,9995 | 0,9999 |
| Nostre | 0,001 | 0,9369 | 1,0000 | 0,9674 | 0,9999 |
| Nostre | 0,603 (F1 màxima) | 0,9997 | 0,9994 | 0,9995 | 0,9999 |

L'AP@0,5 coincideix, perquè tots dos fem el mateix emparellament voraç per confiança i la mateixa interpolació de 101 punts. P i R semblen diferents si els calculem a conf = 0,001: hi tenim 416 FP i P = 0,937. La diferència no ve de com s'emparella, sinó de **on es mesuren P i R**. Ultralytics prediu amb conf = 0,001 per tenir la corba sencera, però dona P i R al llindar on la seva F1, **suavitzada**, és màxima, i els llegeix de corbes **interpolades**. Si nosaltres també ens posem al llindar de F1 màxima, les xifres són pràcticament iguals; la diferència de R (0,9994 contra 0,9992) és d'una peça sobre 6.173. A partir d'aquí donem sempre les nostres mètriques, a un llindar explícit triat a validació.

### Quant se solapen les peces reals?

Per saber on la NMS pot fer mal, hem calculat la IoU entre totes les parelles de peces anotades de la mateixa foto (§4.1). La màxima és **0,568 a train** i **0,489 a val**. A train, només 9 parelles de 330.596 passen de 0,5 i cap passa de 0,6; a val, 10 parelles passen de 0,4 i 75 passen de 0,3. Una NMS de 0,3 o 0,4 pot esborrar la detecció correcta d'una peça parcialment tapada.

### Corbes de P, R i F1 en funció del llindar

**Regla de decisió**, fixada abans de mirar els resultats: la combinació de NMS i llindar de confiança amb la **F1 màxima a validació**, amb llindars de 0,01 a 0,99 en passos de 0,01. Dins de la NMS triada, el llindar és el **central** del tram més llarg de llindars consecutius amb F1 màxima (§4.2–4.3).

| IoU de NMS | F1 màxima | Llindars empatats | TP | FP | FN | AP@0,5 |
|---|---|---|---|---|---|---|
| 0,3 | 0,9955 | 0,26 | 6.120 | 2 | 53 | 0,9901 |
| 0,4 | 0,9990 | 0,26 | 6.164 | 3 | 9 | 0,9901 |
| 0,5 | 0,9996 | 0,59–0,60 | 6.169 | 1 | 4 | 0,9901 |
| **0,6** | **0,9996** | **0,33–0,40 i 0,59–0,60** | 6.171 | 3 | 2 | 0,9999 |
| 0,7 | 0,9995 | 0,61–0,64 | 6.168 | 1 | 5 | 0,9999 |
| 0,8 | 0,9993 | 0,62–0,66 | 6.168 | 4 | 5 | 0,9998 |

![P, R i F1 de validació en funció del llindar de confiança per a cada IoU de NMS (fixeu-vos que l'eix vertical comença a 0,97).](RESULTATS/figures/deteccio_val_prf_llindar.png)

- **NMS 0,3 i 0,4 perden peces**, com esperàvem: 53 i 9 FN, i el recall no arriba a 1 ni amb el llindar més baix.
- **De 0,5 a 0,8 les diferències són de poques caixes** (de 5 a 9 errors sobre 6.173 peces). Com més permissiva és la NMS, més duplicats a llindars baixos.
- L'**AP@0,5 = 0,9901** de les NMS 0,3–0,5 és el valor màxim (100/101) d'una corba que **no arriba mai a R = 1**: alguna peça ha estat eliminada del tot per la NMS.
- Les corbes de F1 són **molt planes** entre 0,1 i 0,75 aproximadament: el resultat depèn poc del llindar exacte.

**Configuració triada: NMS 0,6 i llindar 0,37.** NMS 0,5 i 0,6 empaten en F1 (0,99960). Desfem l'empat a favor de 0,6 perquè hi assoleix la F1 màxima en 10 llindars, davant dels 2 de 0,5, i per tant és menys sensible al llindar. També és coherent amb el solapament real: cap parella de peces de train no passa de IoU 0,6. Cal dir-ho clar: és un **empat**, i la regla de desempat és nostra. El llindar 0,37 és el centre del tram 0,33–0,40. A validació dona **TP 6.171, FP 3, FN 2: P = 0,9995, R = 0,9997, F1 = 0,9996**. La configuració queda desada a `RESULTATS/deteccio/detector_final.json` abans de mirar test.

Validació s'ha fet servir dues vegades (per a l'*early stopping* i per triar NMS i llindar), i per tant aquestes xifres poden ser una mica optimistes. L'estimació neta és la de test.

## 5.7 Detector: avaluació final a test

Amb la configuració fixada, hem predit **per primer cop** les 304 imatges de test (7.237 peces) i hi hem aplicat el mateix protocol (`NOTEBOOKS/04_deteccio_peces.ipynb` §5). Després no hem canviat res.

| NMS 0,6, llindar 0,37 | Imatges | TP | FP | FN | P | R | F1 | AP@0,5 |
|---|---|---|---|---|---|---|---|---|
| Validació | 302 | 6.171 | 3 | 2 | 0,9995 | 0,9997 | 0,9996 | 0,9999 |
| **Test** | 304 | 7.236 | 5 | 1 | **0,9993** | **0,9999** | **0,9996** | 0,9999 |

- **Test dona el mateix que validació**: no es veu sobreajust del llindar ni de la NMS, i el detector generalitza a les tres sessions de test, que no ha vist mai.
- Per sessions, els errors són pocs i repartits: com a molt 3 FP i 1 FN (G099). G083 (validació) no en té cap.
- **Les mètriques són a prop del sostre.** Amb 6 errors a test, no es poden distingir configuracions properes: qualsevol NMS entre 0,5 i 0,8 i qualsevol llindar entre 0,1 i 0,7 donarien gairebé la mateixa F1. La pregunta rellevant per a la resta del sistema ja no és quantes peces es perden, sinó **quines caixes passen a l'etapa 5** (secció 6.3).
- La inferència en CPU triga 0,46 s per imatge a 1024 px.

## 5.8 Integració: decisions preses amb validació

Totes les decisions d'aquesta secció s'han pres amb **validació** (`NOTEBOOKS/05_integracio.ipynb` §1–6). Test no es va fer servir fins a la secció 5.9.

### Punt de suport

No tenim anotacions de caselles, però sí una propietat que ha de complir el punt bo: **les peces es col·loquen al mig de les caselles**. Amb les 6.158 caixes **anotades** de validació (sense l'única imatge amb el tauler marcat com a fallada) hem portat cada punt candidat a la vista rectificada. Per a cada candidat hem mesurat la distància mitjana al centre de la seva casella i quantes peces cauen a una casella ja ocupada (conflictes). El criteri, fixat abans de mirar els resultats, és la distància mitjana més petita (§1.2):

| Punt | Biaix vertical (caselles) | Distància mitjana al centre (caselles) | Conflictes | Fora del tauler |
|---|---|---|---|---|
| Centre de la caixa | −0,172 | 0,450 | 447 | 789 |
| Base, f = 0 | +0,235 | 0,325 | 37 | 110 |
| f = 0,20 | +0,085 | 0,175 | 10 | 9 |
| **f = 0,30** | **+0,002** | **0,143** | **9** | 10 |
| f = 0,40 | −0,081 | 0,161 | 11 | 27 |
| f = 0,50 | −0,161 | 0,220 | 22 | 65 |

![Tria del punt de suport amb validació: desviació respecte del centre de la casella i conflictes en funció de f, i on cau el punt dins de la casella (eix vertical) per al centre de la caixa, la base i el punt triat.](RESULTATS/figures/integracio_punt_suport_validacio.png)

- El **centre de la caixa** cau gairebé sempre en una frontera o a la casella del darrere: dona 447 conflictes.
- El **punt mig del costat de baix** està esbiaixat cap a la part de davant de la casella (+0,235 caselles).
- A **f = 0,30**, el biaix vertical és pràcticament nul i la distància al centre és mínima.
- 9 dels 10 punts que queden fora del tauler són de V14, la imatge de la mostra de l'etapa 3 amb el quadrilàter desplaçat.
- Amb les caixes del detector, les xifres són pràcticament idèntiques: 0,1425 caselles i 11 conflictes (§1.4).

![Comprovació visual a tres imatges de la mostra de validació: centre de la caixa (vermell), base f = 0 (blau) i punt de suport triat (verd), a la foto i a la vista rectificada.](RESULTATS/figures/integracio_punt_suport_exemples.png)

### Filtratge espacial: marge i taulers fallats

Hem comparat el **mateix detector** (mateixes deteccions, emparellades una sola vegada) sense filtre i amb filtre, amb cinc marges i dues polítiques per als taulers fallats (§2.1). Amb el llindar de l'etapa 4 (0,37):

| Configuració | TP | FP | FN | F1 | Peces en joc perdudes |
|---|---|---|---|---|---|
| Sense filtre | 6.171 | 3 | 2 | 0,9996 | — |
| Marge 0 · filtrar-ho tot | 6.150 | 3 | 23 | 0,9979 | G076_IMG077 (10), V14 (9), 2 més |
| Marge 0,5 · no filtrar els taulers fallats | 6.163 | 3 | 10 | 0,9989 | V14 (8) |
| Marge 0,75 · filtrar-ho tot | 6.161 | 3 | 12 | 0,9988 | G076_IMG077 (10) |
| **Marge 0,75 · no filtrar els taulers fallats** | **6.171** | **3** | **2** | **0,9996** | cap |
| Marge 1 · no filtrar els taulers fallats | 6.171 | 3 | 2 | 0,9996 | cap |

- **Amb aquest llindar, el filtre no treu cap FP en cap configuració**: com vam veure a l'etapa 4, a validació no hi ha cap detecció acceptada de fora del tauler. Només pot fer perdre peces en joc, de dues imatges:
  - G076_IMG077, l'única imatge de validació amb el tauler marcat com a fallada;
  - V14, amb el quadrilàter desplaçat una fila, les peces de la qual queden a unes 0,66 caselles de la vora.
- **Regla de decisió**: F1 més alta; si hi ha empat, una configuració que filtri, perquè l'enunciat ho demana i a llindars baixos el filtre millora la F1; i, entre aquestes, el marge més petit. El desempat l'hem fixat després de veure l'empat, però abans de mirar test.
- **Configuració triada**: **marge de 0,75 caselles i sense filtrar els taulers fallats** (§2.2). La política per als taulers fallats es decideix amb **una sola imatge**.
- A validació, sense filtre i amb filtre el resultat és **idèntic** (P 0,9995, R 0,9997, F1 0,9996): el filtre no treu cap detecció acceptada (§2.3).
- Amb llindars baixos, en canvi, el filtre ajuda. Amb un llindar de 0,001, la F1 passa de 0,9724 a 0,9871. Les 189 deteccions de fora del tauler (sense comptar el tauler fallat) són totes FP, la més segura té confiança 0,322, i queden lluny del tauler: la mediana és a 4,3 caselles i només una és a menys d'una casella.

![Validació: precisió i F1 del mateix detector sense filtre i amb filtre en funció del llindar de confiança (escala logarítmica). Coincideixen a partir de ~0,3; per sota, el filtre elimina deteccions de fora del tauler.](RESULTATS/figures/integracio_filtre_validacio.png)

### La CNN sobre les deteccions

Hem avaluat la CNN sobre les deteccions conservades que tenen una anotació amb IoU ≥ 0,5. Les hem comparat amb els retalls de les **caixes anotades de les mateixes peces**; és una comparació aparellada, en què només canvia la caixa (§3.3):

| Validació | Peces | Accuracy | Macro-F1 | Errors |
|---|---|---|---|---|
| Etapa 2: tots els retalls anotats | 6.173 | 0,9913 | 0,9863 | — |
| Caixes anotades (mateixes peces) | 6.171 | 0,9912 | 0,9863 | 54 |
| **Caixes del detector** | 6.171 | **0,9901** | **0,9849** | 61 |

- Amb les caixes anotades reproduïm exactament l'etapa 2: el retall i la CNN fan el mateix.
- **La caixa del detector costa 7 errors** de 6.171. És una diferència petita i amb soroll: 24 peces passen d'encert a error i 17 fan el camí contrari.
- La causa és la precisió de la caixa:
  - amb IoU > 0,95 (4.298 peces), l'accuracy és la mateixa amb les dues caixes (0,9958);
  - amb IoU < 0,8 (9 peces), baixa a 0,56, normalment perquè la caixa talla la peça o hi afegeix la veïna.
- 59 dels 61 errors són de tipus. Les confusions són les de l'etapa 2: peces negres confoses amb peons (CN → PN, AN → PN, TN → PN), alfil ↔ cavall negre i rei ↔ dama.

![Retalls de la caixa anotada (a dalt) i de la caixa del detector (a baix) per a les parelles amb la IoU més baixa i per a algunes de típiques, amb la classe predita i la probabilitat.](RESULTATS/figures/integracio_retalls_deteccio_vs_anotacio.png)

![Validació: F1 per classe amb les caixes anotades i amb les del detector (mateixes peces), i matriu de confusió de la CNN sobre les deteccions (en color, només els errors).](RESULTATS/figures/integracio_cnn_deteccions_val.png)

### Llindar de dubte del classificador

A l'etapa 2 vam veure, a test, que el 72,8 % dels errors tenien una probabilitat < 0,7. Aquest valor ve de test i no el podem fer servir per triar res. A validació, amb les deteccions, el llindar 0,7 només marcaria el 49,2 % dels errors. Hem tractat la marca «dubtosa» com un detector d'errors i hem triat el llindar amb la F1 més alta (§3.4). El resultat és **p < 0,8**: marca 101 de les 6.171 caselles (1,6 %), conté el 68,9 % dels errors i només el 0,97 % dels encerts.

### Sistema complet a validació

Una detecció és un TP del sistema si té una anotació amb **IoU ≥ 0,5 i la classe (tipus + color) és la mateixa**. Fem servir el mateix protocol que a l'etapa 4: emparellament u a u, voraç per la confiança del detector, i recomptes globals. Una detecció ben col·locada però mal classificada compta com a FP, i la seva anotació com a FN. Amb l'emparellament «per classe» (només entre deteccions i anotacions de la mateixa classe) s'obtenen exactament els mateixos recomptes (§4).

| Validació | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Detector sol (sense mirar la classe) | 6.171 | 3 | 2 | 0,9995 | 0,9997 | 0,9996 |
| **Sistema complet** | 6.110 | 64 | 63 | **0,9896** | **0,9898** | **0,9897** |

De 63 FN, 61 són de classificació (59 de tipus i 2 de color) i 2 de detecció. De 64 FP, 61 són de classificació i 3 de detecció (caixes mal ajustades). El filtratge no hi afegeix cap error.

## 5.9 Sistema complet: avaluació final a test

Amb els paràmetres de `RESULTATS/integracio/sistema_final.json` (punt de suport f = 0,30, marge de 0,75 caselles, taulers fallats sense filtrar, llindar de dubte 0,8) hem avaluat test **una sola vegada** i no hem canviat res després (`NOTEBOOKS/05_integracio.ipynb` §7).

### El mateix detector sense filtre i amb filtre

| Test · NMS 0,6, llindar 0,37 | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Sense filtre | 7.236 | 5 | 1 | 0,9993 | 0,9999 | **0,9996** |
| Amb filtre | 7.222 | 4 | 15 | 0,9994 | 0,9979 | **0,9987** |

El filtre treu 15 deteccions:

- **1 FP**: la peça capturada de G091_IMG036, l'únic FP de fora del tauler de l'etapa 4;
- **14 peces en joc**, de 4 imatges amb el quadrilàter **desplaçat i no marcat** com a fallada:
  - G087_IMG060: 3;
  - G099_IMG011 (T20 de la mostra de l'etapa 3): 6, tota la fila del fons;
  - G099_IMG047: 3;
  - G099_IMG061: 2.

**A test el filtre empitjora la F1** (de 0,9996 a 0,9987). És el risc que vam anticipar a l'etapa 4 (secció 6.3). Les decisions preses amb validació l'han reduït: amb el punt provisional i el marge de l'etapa 4 quedaven fora 39 peces en joc en 6 imatges; ara en perdem 14. Com a validació, amb un llindar molt baix el filtre sí que ajudaria (F1 de 0,9697 a 0,9836 a 0,001).

### La CNN sobre les deteccions i el sistema complet

| Test | Peces | Accuracy | Macro-F1 | Errors |
|---|---|---|---|---|
| Etapa 2: tots els retalls anotats | 7.237 | 0,9842 | 0,9751 | — |
| Caixes anotades (mateixes peces) | 7.222 | 0,9842 | 0,9750 | 114 |
| **Caixes del detector** | 7.222 | **0,9841** | **0,9733** | 115 |

| Test | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Detector sol, amb filtre (sense mirar la classe) | 7.222 | 4 | 15 | 0,9994 | 0,9979 | 0,9987 |
| **Sistema complet** | 7.107 | 119 | 130 | **0,9835** | **0,9820** | **0,9828** |

- La CNN rendeix sobre les deteccions pràcticament igual que sobre les caixes anotades: 1 error més de 7.222.
- La macro-F1 baixa una mica més (−0,0017) perquè els errors de més cauen en classes amb poques peces.
- Les classes més febles són les de l'etapa 2:
  - dama negra, F1 0,922;
  - cavall negre, 0,949;
  - rei negre, 0,954;
  - alfil negre, 0,956.
- El sistema complet fa **F1 0,9828 a test**, davant 0,9897 a validació. La diferència ve gairebé tota de la CNN: 115 errors de classe a test davant 61 a validació, en un conjunt amb més peces i més peces per imatge. Els filtres aporten 14 FN més.
- La confusió més freqüent és dama negra → rei negre (16), i 57 dels 115 errors de classe són de la sessió G087, com a l'etapa 2.


## 5.10 Resum de les comparacions obligatòries

La taula recull les set comparacions que demana l'enunciat, amb la xifra principal de cadascuna. Totes les xifres de test s'han obtingut un sol cop, amb la configuració ja fixada amb validació.

| Component | Què hem comparat | Xifra principal (test) | Validació | Secció |
|---|---|---|---|---|
| Classificació (etapa 2) | Configuració inicial (taxa constant) davant la modificació adoptada (taxa decreixent en cosinus), mateixa xarxa i mateixes llavors; a més, augmentació, pèrdua ponderada i 96 px | Model final (64 px, cosinus): accuracy **0,9842**, macro-F1 **0,9751**, 114 errors de 7.237 (97,4 % de tipus) | Cosinus davant taxa constant: macro-F1 +0,0287 i +0,0203 (llavors 42 i 43) | 5.2, 5.3, 6.1 |
| Localització (etapa 3) | Configuració inicial (Hough + regularitat 1D) davant la variant (tria per semblança amb un damer), 20 imatges fixades | Variant: **18 correctes, 1 parcial, 1 incorrecte** de 20 | Inicial 4 / 7 / 9; variant 19 / 0 / 1 | 5.4, 5.5, 6.2 |
| Detector genèric (etapa 4) | P, R i F1 amb IoU ≥ 0,5, sense distingir les 12 classes; llindar i NMS triats amb validació | P **0,9993**, R **0,9999**, F1 **0,9996** (5 FP, 1 FN) | P 0,9995, R 0,9997, F1 0,9996 | 5.6, 5.7, 6.3 |
| Integració: filtratge espacial | Mateix detector (mateixos pesos, NMS 0,6 i llindar 0,37) sense filtre i amb filtre | F1 **0,9996 → 0,9987**: elimina 1 FP i perd 14 peces en joc de taulers desplaçats | Sense canvis (F1 0,9996 en tots dos casos) | 5.8, 5.9 |
| Classificador sobre deteccions | CNN sobre les deteccions conservades amb una anotació a IoU ≥ 0,5, davant les caixes anotades de les mateixes peces | Accuracy **0,9841**, macro-F1 **0,9733** (caixes anotades: 0,9842 i 0,9750) | Accuracy 0,9901, macro-F1 0,9849 (anotades: 0,9912 i 0,9863) | 5.8, 5.9 |
| Sistema complet | P, R i F1 amb IoU ≥ 0,5 i tipus + color correctes | P **0,9835**, R **0,9820**, F1 **0,9828** | P 0,9896, R 0,9898, F1 0,9897 | 5.8, 5.9, 6.4 |
| Reconstrucció 8 × 8 | Exemples visuals de la graella, conflictes i errors; comparació amb la matriu construïda amb les anotacions | Matriu idèntica a la de referència en el **73,7 %** de les imatges; **11 de 20** reconstruccions de la mostra probablement del tot correctes | 88,1 %; 17 de 20 | 4.4, 6.4 |

La reconstrucció 8 × 8 **no té una exactitud numèrica**, perquè el dataset no anota les posicions de les caselles: les dues xifres de l'última fila són estimacions, no mesures de la graella.

# 6. Anàlisi d'errors

## 6.1 Classificador (test)

Classifiquem els errors del model final a test com a la secció 5.1: una confusió entre etiquetes a ±6 és de **color**, una entre etiquetes del mateix color és de **tipus**, i la resta, de tipus i color (`NOTEBOOKS/02_classificacio_peces.ipynb` §6):

| Tipus d'error (test) | Errors | % dels errors |
|---|---|---|
| Tipus (mateix color, una altra peça) | 111 | 97,4 |
| Només color | 2 | 1,8 |
| Tipus i color | 1 | 0,9 |

Com a validació, la xarxa **pràcticament no confon mai el color**: en 7.237 retalls, només 3 tenen el color equivocat. Si ajuntem les dues peces de cada tipus, les confusions principals són dama → rei (18), cavall → alfil (12), torre → peó (9), cavall → peó (9) i rei → alfil (7). La més freqüent de totes és **dama negra → rei negre** (17 casos, el 7 % de les dames negres).

![Vint-i-quatre errors de test del model final triats a l'atzar amb la llavor fixa: classe real → predita (probabilitat de la predita). Es mostren els retalls de 96 px per veure'ls millor; el model ha treballat amb els de 64 px.](RESULTATS/figures/cnn_final_test_errors.png)

Als retalls mal classificats hi tornem a veure les causes de la fase 2A, amb una que ara pesa més:

1. **Peces negres amb poc contrast.** A 64 px, els detalls del capdamunt d'una peça negra (la corona de la dama, la creu del rei, les merlets de la torre) són pocs píxels foscos. Sis dels 24 errors de la mostra són dames negres preses per reis negres, i hi ha torres negres confoses amb peons, dames o cavalls.
2. **Vistes zenitals** (sobretot a la sessió G087): un cavall negre vist des de dalt és una taca negra i es classifica com a peó.
3. **Altres peces dins el retall.** Un peó negre darrere un alfil blanc gran es classifica com a alfil blanc (l'únic error de tipus i color de la mostra), i un rei blanc envoltat d'altres peces, com a alfil.

Cap de les modificacions de la secció 5.2 ataca directament aquestes causes, cosa que explica que no milloressin la base. La resolució de 96 px podria haver ajudat amb els detalls de les peces negres, però a validació no ho ha fet.

![Distribució de la probabilitat de la classe predita per als encerts i per als errors, model final a test.](RESULTATS/figures/cnn_final_test_confianca.png)

**La confiança separa bé els encerts dels errors.** El 72,8 % dels errors tenen una probabilitat de la classe predita inferior a 0,7, davant de només l'1,2 % dels encerts (§6). És una informació útil per a l'etapa 5: podrem marcar com a dubtoses les caselles amb confiança baixa en lloc d'acceptar-ne la classe a cegues.

*Per entendre-ho (annex C): la confiança d'una predicció.*

## 6.2 Localització del tauler

Hem mirat totes les fallades de la variant que hem trobat a la valoració visual (validació i test) i les imatges de puntuació baixa (`NOTEBOOKS/03_localitzacio_tauler.ipynb` §6–7):

| Imatge | Peces | Confiança | Valoració | Causa |
|---|---|---|---|---|
| V14 · G078_IMG000 | 32 | 0,472 | incorrecte | posició inicial: les files de peces tapen les vores i cap hipòtesi 1D conté la quadrícula |
| T19 · G099_IMG001 | 32 | 0,496 | parcial | desplaçat una fila: entra el marc de dalt i la fila de peces blanques del fons queda fora |
| T20 · G099_IMG011 | 32 | 0,592 | incorrecte | desplaçat dues files cap a la taula: les dues files de peces negres queden fora |
| B01 · G076_IMG077 | — | 0,128 | incorrecte | el quadrilàter surt del tauler cap a la taula |
| B10 · G078_IMG027 | — | 0,468 | parcial | paper doblegat: el tauler no és pla i una homografia no el pot rectificar |

En veiem tres causes:

1. **Taulers plens.** Les tres fallades de les dues mostres (V14, T19 i T20) són imatges amb 32 peces, tot i que la variant encerta les altres 5 imatges amb 32 peces de les mostres (V20, T06, T07, T13 i T14). A la posició inicial, les files 1, 2, 7 i 8 estan plenes: les peces tapen les vores de les files de fora i, com que són a la mateixa alçada, formen alineacions que Hough pren per línies. Si cap de les 5 sèries 1D de cada família conté la vora real, la verificació no ho pot arreglar: **només tria entre els candidats que rep**. A més, les files cobertes de peces no alternen fosc i clar, de manera que un quadrilàter que deixa fora una fila de peces s'assembla gairebé igual al damer que el correcte (T19).
2. **El tauler no és pla.** El tauler és de paper i a B10 està doblegat. Una homografia només és exacta per a un pla; amb el paper corbat, la quadrícula no pot coincidir a tot arreu, faci el que faci el mètode.
3. **Fallades grosses.** A B01 la millor combinació de línies inclou vores de la taula. És el tipus d'error que la confiança sí que detecta (0,128).

**La confiança té un límit clar.** Les peces fan baixar la semblança amb el damer encara que el quadrilàter sigui correcte (els taulers plens correctes tenen 0,40–0,46), i els errors per desplaçament en taulers plens no la fan baixar més (V14 0,472, T19 0,496, T20 0,592). Per això el llindar de 0,30 només marca les fallades grosses. Una millora seria **comparar només les caselles buides**, que sí que han d'alternar; no ho hem provat. A l'etapa 5 hem afegit un senyal independent: avisos quan hi ha peces amb el punt de suport fora de la quadrícula o peces mogudes per conflictes, que solen indicar un quadrilàter desplaçat (secció 4.4); a les mostres, aquests avisos apareixen a V14, T19 i T20.

## 6.3 Detector: errors i peces capturades

### Tipus d'errors

Amb la configuració triada (`NOTEBOOKS/04_deteccio_peces.ipynb` §6):

| | Validació | Test |
|---|---|---|
| TP | 6.171 | 7.236 |
| FP duplicat | 0 | 1 |
| FP mal localitzat | 3 | 3 |
| FP de fons | 0 | 1 (fora del tauler) |
| FN (omissions) | 2 | 1 (tots dins del tauler) |

![Errors de validació: FP i FN amb el context. Anotacions en vermell discontinu, deteccions en verd.](RESULTATS/figures/deteccio_errors_val.png)

![Errors de test.](RESULTATS/figures/deteccio_errors_test.png)

- **Caixes mal localitzades i duplicat**: totes són en **files de peces que se solapen**, vistes des d'un angle baix. La caixa agafa mitja peça, o un tros de dues, i no arriba a IoU 0,5 amb cap anotació.
- **Omissions**: tres **peons gairebé tapats** per una peça més alta del davant. En tots tres casos hi havia una detecció ben col·locada (IoU 0,76, 0,94 i 0,88), però amb confiança per sota del llindar (0,010, 0,263 i 0,013): el model la veu, però no n'està segur.
- **L'únic FP de fons** és una **peça capturada** detectada amb confiança 0,81 (G091_IMG036): un peó negre real, damunt la taula, que no està anotat.
- Cap error no ve de la il·luminació, del fons ni de la mida: **els errors que queden són d'oclusió**.

### On cauen les deteccions respecte del tauler

Per a cada caixa calculem el **punt de suport aproximat** (el punt mig del costat de baix de la caixa), el portem a la vista rectificada amb la homografia de l'etapa 3 (`RESULTATS/tauler/cantonades_val_test.csv`) i mirem si cau dins del tauler, amb un marge de mitja casella (`CODI/deteccio/analisi.py`).

Primer ho hem comprovat amb les **anotacions**, que són totes peces en joc (§7.1). A validació, 10 de 6.173 cauen fora, i totes són de G076_IMG077, el tauler que l'etapa 3 ja va marcar com a fallada. A test en cauen 39 de 7.237, en 6 imatges: G087_IMG076 (marcada com a fallada) i 5 imatges amb un quadrilàter **desplaçat** que no estava marcat, entre les quals T19 i T20 de la mostra de l'etapa 3. Amb un tauler ben localitzat, el criteri classifica bé totes les peces en joc. Quan falla, la causa és el tauler.

### Les peces capturades

Al dataset només hi ha anotades les peces en joc. Una peça capturada, al costat del tauler, no té caixa: si la detectem, compta com a FP encara que sigui una peça real. A més, a train les capturades apareixen a moltes fotos, sempre sense caixa. Per a la xarxa són **fons**, i és possible que hagi après a ignorar-les. Ho hem comprovat de dues maneres (§7.2–7.3):

| | Validació | Test |
|---|---|---|
| Peces capturades (cota, 32 − anotades) | 3.491 | 2.491 |
| Imatges amb alguna capturada | 269 | 239 |
| Deteccions fora del tauler (conf ≥ 0,37) | 10 | 40 |
| — de les quals, peces en joc (TP) amb el quadrilàter erroni | 10 | 39 |
| — de les quals, FP | 0 | 1 |
| Deteccions fora del tauler (conf ≥ 0,001) | 205 | 278 |

![Confiança de les deteccions segons si el punt de suport cau dins o fora del tauler (escala logarítmica).](RESULTATS/figures/deteccio_confianca_dins_fora.png)

De les milers de peces capturades, amb el llindar triat només en detectem **una**. Fora del tauler, les deteccions amb confiança alta són peces en joc d'imatges on el quadrilàter està desplaçat. La resta tenen gairebé totes confiança per sota de 0,05.

Per saber quantes capturades **es veuen** a la foto, les hem comptat a ull a les mostres fixes de 20 imatges de validació i 20 de test de l'etapa 3 (`RESULTATS/deteccio/capturades_visibles_mostres.csv`). Com la valoració del tauler, el recompte el va proposar Claude i l'hem **confirmat tots dos** a les 40 imatges. Hi comptem **128 capturades visibles a validació i 100 a test**. **Cap** no té una detecció amb el llindar 0,37. Només 10 tenen alguna caixa de confiança molt baixa (≤ 0,036), gairebé sempre peces tallades per la vora de la foto.

![Mostra de test de l'etapa 3: quadrilàter del tauler (blau), deteccions acceptades (verd) i deteccions per sota del llindar (taronja, amb la confiança). A T19 i T20 les deteccions verdes «fora» són peces en joc: el quadrilàter està desplaçat.](RESULTATS/figures/deteccio_capturades_mostra_test.png)

**Conclusió: el detector ha après a ignorar les peces capturades.**

### Què implica per al filtratge espacial de l'etapa 5

1. **El filtre espacial gairebé no té FP de peces capturades per eliminar**: 0 a validació i 1 a test amb el llindar triat. No el podrem justificar per una millora de la precisió del detector.
2. **El risc és el contrari: eliminar peces en joc.** El filtre depèn del quadrilàter de l'etapa 3; on aquest falla, tiraria peces correctes (10 a validació i 39 a test, concentrades en 1 i 6 imatges).
3. A l'etapa 5 haurem de **decidir amb validació** si apliquem el filtre, amb quin marge i què fem amb els taulers marcats com a fallada, mesurant el sistema sencer amb el filtre i sense, i canviant només això.
4. El filtre sí que és útil si mai **baixem el llindar**: les 205 i 278 deteccions de confiança baixa de fora del tauler entrarien, i el filtre les trauria.
5. Si volguéssim **comptar les peces capturades** (no ho demana l'enunciat), aquest detector no serviria: caldria anotar-les i tornar a entrenar.

*A l'etapa 5 ho hem confirmat: amb el llindar triat, el filtre treu 0 FP a validació i 1 a test (secció 5.9).*

## 6.4 Sistema complet: fonts d'error i reconstrucció 8 × 8

### D'on vénen els errors

L'enunciat demana distingir els errors de **detecció**, **filtratge**, **classificació** i **casella**. Per a cada anotació no trobada mirem si cap detecció acceptada la cobria (si no, és de detecció), si la cobria una detecció que el filtre ha tret (de filtratge) o si la classe és equivocada (de classificació). Per a cada FP mirem si és un error del detector o una classe equivocada (`CODI/integracio/sistema.py`, `fonts_error`).

| Font | Validació FN | Validació FP | Test FN | Test FP |
|---|---|---|---|---|
| Detecció | 2 | 3 | 1 | 4 |
| Filtratge | 0 | — | 14 | — |
| Classificació de tipus | 59 | 59 | 113 | 113 |
| Classificació de color | 2 | 2 | 2 | 2 |
| **Total** | 63 | 64 | 130 | 119 |

- **La classificació és la font dominant**: 61 de 63 FN a validació i 115 de 130 a test. El detector gairebé no hi suma res, i la caixa del detector tampoc no empitjora gaire la CNN (secció 5.9). El que falla és la mateixa CNN de l'etapa 2, sobretot amb peces negres.
- **El filtratge** només hi aporta errors quan el quadrilàter està desplaçat i no està marcat: 14 FN a test i cap a validació.

### Errors de casella

Sense anotacions de caselles, els errors de casella no es poden comptar directament. Ho abordem de tres maneres (`NOTEBOOKS/05_integracio.ipynb` §5 i §7.4):

1. **La caixa del detector gairebé no canvia la casella.** Comparem la casella del punt de suport de cada detecció amb la de la seva caixa anotada, amb la mateixa H: és la mateixa a 6.171 de 6.171 parelles de validació i a 7.221 de 7.222 de test. Els dos punts estan a 0,009 caselles de mediana.
2. **Conflictes.** Només 16 peces de validació i 24 de test es mouen per conflictes, i les causes són tres:
   - quadrilàters desplaçats, en què una fila de peces cau al marge i en desplaça d'altres (V14, T19, T20…);
   - caixes errònies del detector que ocupen la casella d'una peça real (G078_IMG001 i G078_IMG007 a validació; T06, G099_IMG007 i G099_IMG009 a test);
   - taulers marcats com a fallada.
3. **Matriu de referència.** Per a cada imatge construïm la matriu amb les caixes i les classes **anotades**, el mateix tauler i les mateixes regles, i la comparem casella a casella amb la del sistema. Aquesta comparació mesura el que hi afegeixen el detector, el filtre i la CNN, però **no** els errors del tauler, perquè totes dues matrius comparteixen el mateix quadrilàter.

| | Validació | Test |
|---|---|---|
| Matrius idèntiques a la de referència | 266 de 302 (88,1 %) | 224 de 304 (73,7 %) |
| Caselles iguals | 99,65 % | 99,35 % |
| Caselles diferents (classe / peça que falta / peça de més) | 68 (63 / 2 / 3) | 126 (119 / 2 / 5) |
| Caselles diferents marcades com a dubtoses | 67,6 % | 85,7 % |
| Caselles dubtoses en total | 126 | 308 |
| Mostra fixa de l'etapa 3: tauler correcte i matriu idèntica | 17 de 20 | 11 de 20 |

L'última fila és la nostra millor estimació de quantes reconstruccions són **del tot correctes**. Combina la valoració visual del tauler (confirmada per tots dos) amb la matriu de referència. A test, la marca de dubte p < 0,8 recull el 87,0 % dels errors de classe (100 de 115) i només marca el 2,18 % dels encerts. Revisar l'1,6 % de les caselles permetria corregir gairebé 9 de cada 10 errors de classe.

### Exemples: la reconstrucció es valora visualment

Com que el dataset no té anotacions de caselles, la reconstrucció 8 × 8 **només es pot valorar visualment**: comparem el diagrama amb la vista rectificada i amb la foto. Hem triat els exemples amb criteris fixats (`NOTEBOOKS/05_integracio.ipynb` §6 i §7.6): una imatge bona de la mostra fixa, un tauler ple, la imatge amb més errors de classe, els taulers desplaçats de la mostra de l'etapa 3 i un tauler marcat com a fallada.

![Validació. V12 (bo, 26 peces) i V20 (ple, 32 peces): reconstruccions correctes. G078_IMG011: 7 peces negres mal classificades, 6 d'elles a la fila més propera a la càmera (error de l'etapa 2), 4 d'elles marcades com a dubtoses. Panells: foto amb el quadrilàter (blau), deteccions conservades (verd; taronja si són dubtoses), filtrades (vermell) i punts de suport (groc); vista rectificada; diagrama 8 × 8.](RESULTATS/figures/integracio_exemples_val.png)

![Validació. V14: quadrilàter desplaçat no marcat; les negres apareixen una columna desplaçada i les blanques s'apilen a les dues últimes columnes (error de l'etapa 3, detectat pels avisos). G076_IMG077: tauler marcat com a fallada; només col·loquem 6 de les 16 peces detectades i l'avís invalida la matriu.](RESULTATS/figures/integracio_exemples_val_tauler.png)

![Test. T04 (bo, 24 peces): correcte. T06 (ple): correcte excepte un peó, desplaçat per una caixa errònia del detector en resoldre un conflicte. G087_IMG011: 7 peces negres mal classificades (5 a la fila més propera a la càmera), 5 de les quals marcades com a dubtoses.](RESULTATS/figures/integracio_exemples_test.png)

![Test. T19: quadrilàter desplaçat una fila; la fila 0 queda buida i les blanques s'apilen a les files 6–7. T20: desplaçat dues files; el filtre elimina la fila del fons de les negres (6 peces en joc, en vermell). G099_IMG041: tauler marcat com a fallada, amb avís.](RESULTATS/figures/integracio_exemples_test_tauler.png)

Quina etapa falla a cada exemple:

- **Bons (V12, V20, T04).** Totes les etapes funcionen. Les poques caselles dubtoses són peces correctes amb probabilitat una mica baixa.
- **Classificació (G078_IMG011, G087_IMG011).** Les dues imatges tenen el mateix patró: la majoria dels errors (6 de 7 i 5 de 7) són peces negres de la fila 7, la més propera a la càmera, vistes molt des de dalt, i es confonen sobretot amb peons. La part que distingeix les peces (la corona, la crinera, la mitra) queda tapada o escorçada. El tauler, les caixes i les caselles són correctes. **Falla l'etapa 2.**
- **Detecció i conflictes (T06).** Una caixa mal ajustada cau a la casella d'un peó real, i l'assignació mou el peó a la casella veïna. **Error de l'etapa 4 que la regla dels conflictes converteix en un error de casella.** Totes dues caselles queden marcades com a dubtoses.
- **Tauler desplaçat (V14, T19, T20).** Tota la matriu es desplaça, i a T20 el filtre a més elimina 6 peces en joc. La matriu de V14 és idèntica a la de referència i la de T19 només en difereix en una casella: **l'error només es veu mirant la imatge**. **Falla l'etapa 3.** Els avisos (peces al marge, conflictes) ho assenyalen en els tres casos, però no ho corregeixen.
- **Tauler marcat com a fallada (G076_IMG077, G099_IMG041).** El sistema sap que la matriu no és fiable i ho diu.


## 6.5 L'efecte de les oclusions a cada etapa

Les peces es tapen entre elles perquè la càmera mira el tauler de biaix i perquè, en una partida, les peces solen estar juntes. Les oclusions són la causa d'error que apareix a **totes** les etapes:

| Etapa | Què hi fan les oclusions | Evidència |
|---|---|---|
| Dades | Test té el doble d'imatges amb les 32 peces que validació (21,4 % davant 10,9 %), i per tant més oclusions | Secció 2.4 |
| 2 · Classificació | Una altra peça entra dins el retall i domina la imatge: és la primera causa d'error. Fins i tot sense marge, el 43,6 % dels retalls tenen més d'un 10 % de la superfície coberta per altres caixes | Seccions 4.1, 5.1 i 6.1 |
| 3 · Localització | Les files de peces tapen les vores de la quadrícula: les tres fallades de les mostres (V14, T19 i T20) són taulers amb 32 peces | Secció 6.2 |
| 4 · Detecció | Tots els FN són peons gairebé tapats (2 a validació, 1 a test) i els FP mal localitzats són en files de peces solapades. Les peces reals se solapen prou (75 parelles amb IoU > 0,3 a validació) perquè una NMS de 0,3 en perdi moltes (53 FN) | Seccions 5.6 i 6.3 |
| 5 · Integració | Les caixes del detector menys precises solen ser de peces parcialment tapades, i la CNN s'hi equivoca més: amb IoU < 0,8 (9 peces de validació), l'accuracy baixa a 0,56, davant 1,00 amb la caixa anotada | Secció 5.8 |

Hi ha una segona causa, relacionada però diferent: el **punt de vista**. Les peces negres de la fila més propera a la càmera es veuen gairebé des de dalt, i la part que les distingeix (la corona, la crinera, la mitra) queda escorçada. És el patró de les dues imatges de test i validació amb més errors de classe (G078_IMG011 i G087_IMG011, secció 6.4).

Per aquestes dues causes, **tots els components rendeixen una mica pitjor a test que a validació**: la macro-F1 del classificador baixa de 0,9863 a 0,9751 i la F1 del sistema complet, de 0,9897 a 0,9828.

## 6.6 Propagació d'errors entre etapes

*Per entendre-ho (annex C): propagació d'errors en un sistema per etapes.*

La taula segueix les peces anotades a través de la cadena: quantes en queden després de cada pas i quantes se'n perden. Els recomptes són els de les seccions 5.7, 5.9 i 6.4.

| Pas | Validació: peces que queden | Perdudes | Test: peces que queden | Perdudes |
|---|---|---|---|---|
| Peces anotades (en joc) | 6.173 | — | 7.237 | — |
| 1 · Detecció (IoU ≥ 0,5, llindar 0,37) | 6.171 | 2 | 7.236 | 1 |
| 2 · Filtratge espacial | 6.171 | 0 | 7.222 | 14 |
| 3 · Classificació (tipus + color correctes) = TP del sistema | 6.110 | 61 | 7.107 | 115 |
| Recall del sistema | 0,9898 | | 0,9820 | |

A més d'aquestes peces perdudes, el sistema afegeix falsos positius: a test, 4 caixes errònies del detector i 115 peces amb la classe equivocada, que compten també com a FP perquè anuncien una peça que no hi és (119 FP en total; a validació, 3 + 61 = 64).

El **quart pas, la casella**, no es pot comptar perquè no hi ha posicions anotades. El que sí que sabem és com hi arriben els errors de les etapes anteriors:

- **Detecció → casella.** Una caixa errònia del detector és un FP, però a més ocupa una casella. Si cau a la casella d'una peça real, la regla de conflictes pot moure la peça real a la casella del costat. A T06, una sola caixa mal ajustada produeix una peça de més i un peó desplaçat.
- **Tauler → filtratge i casella.** Un quadrilàter desplaçat no canvia ni la detecció ni la classe, però fa dues coses: el filtre pot treure peces en joc (6 a T20) i totes les peces es col·loquen desplaçades (V14, T19, T20). És l'error més greu: no afecta P, R ni F1 si el filtre no treu res, però la matriu sencera està malament.
- **Classificació → casella.** Una classe equivocada només afecta la seva casella: la peça és al lloc correcte amb l'etiqueta equivocada. És l'error més freqüent, i el que les marques de dubte detecten millor (87,0 % dels errors de classe de test).
- **Punt de suport → casella.** La caixa del detector gairebé mai canvia la casella respecte de l'anotada (1 de 7.222 a test), de manera que la imprecisió de les caixes no es propaga a les caselles.

En resum, **la CNN produeix la majoria dels errors, però el tauler produeix els més greus**, perquè un sol error de localització afecta totes les caselles de la imatge i les mètriques de detecció no el veuen. Per això els avisos de l'etapa 5 (tauler fallat, peces al marge, conflictes) són importants: assenyalen les matrius de V14, T19 i T20, encara que no les corregeixin.

# 7. Conclusions i limitacions

## 7.1 Què funciona

- **El sistema complet funciona en la gran majoria de casos.** A test, amb el criteri més exigent (IoU ≥ 0,5 i tipus i color correctes), fa P 0,9835, R 0,9820 i F1 0,9828. A la mostra fixa de test, estimem 11 de 20 reconstruccions 8 × 8 del tot correctes, i la matriu coincideix amb la de referència en el 73,7 % de les imatges.
- **La detecció està pràcticament resolta.** Un YOLO11s preentrenat a COCO i ajustat a Colab (millor època, la 19) arriba a F1 0,9996 a test, i ha après a ignorar les peces capturades (0 de 228 visibles detectades a les mostres).
- **La CNN entrenada des de zero és un bon classificador.** Amb 99.228 paràmetres i 64 px, fa macro-F1 0,9751 a test. Rendeix gairebé igual sobre les caixes del detector (0,9733), de manera que el procediment de retall de l'etapa 2 es pot fer servir directament a l'etapa 5.
- **La variant de localització corregeix l'error principal de la configuració inicial.** Triar el quadrilàter per semblança amb un damer evita el desplaçament d'una fila o columna que entra el marc: de 4 correctes a 19 a validació, i 18 de 20 a test.
- **El punt de suport resol el problema de la perspectiva.** La distància mitjana al centre de la casella passa de 0,450 caselles (centre de la caixa) a 0,143, i els conflictes, de 447 a 9 a validació.
- **Les marques de dubte són útils.** A test, la marca p < 0,8 recull el 87,0 % dels errors de classe i només marca el 2,18 % dels encerts; en total, les caselles dubtoses són l'1,6 % de les caselles.

## 7.2 Què no funciona

- **Els taulers plens.** Les tres fallades de localització de les mostres són taulers amb 32 peces: les peces tapen les vores i cap hipòtesi de línies conté la quadrícula. Quan el quadrilàter es desplaça, tota la matriu es desplaça, i el filtre pot treure peces en joc.
- **El filtratge espacial, amb aquest detector.** Com que el detector ja ignora les capturades, el filtre gairebé no té FP per eliminar. A test treu 1 FP però perd 14 peces en joc de taulers desplaçats, i la F1 del detector baixa de 0,9996 a 0,9987.
- **Les peces negres.** Les quatre classes amb la F1 més baixa a test són negres (dama negra, 0,935). Els errors es concentren en les vistes zenitals de la fila més propera a la càmera i en una sessió (G087).
- **La confiança del tauler.** Detecta les fallades grosses (G076_IMG077, 0,128), però no els desplaçaments en taulers plens (V14, 0,472; T19, 0,496; T20, 0,592), que és l'error que més pesa a la matriu.

## 7.3 Millores recolzades pels resultats

Cap d'aquestes millores no s'ha provat; totes surten de l'anàlisi d'errors i les proposem com a feina futura:

1. **Prioritat per confiança als conflictes de casella.** En validació i test hem vist caixes errònies del detector que desplacen peces reals (G078_IMG001, G078_IMG007, T06). Si, en un conflicte, la detecció més segura conservés la casella, aquests casos desapareixerien.
2. **Fer servir els avisos de l'etapa 5 com a marca de tauler desplaçat.** Les peces amb el punt de suport al marge i els conflictes apareixen a V14, T19 i T20, que la confiança de l'etapa 3 no marca. Si aquests taulers no es filtressin, el filtre no perdria peces en joc per aquest motiu. Caldria validar el criteri amb més imatges.
3. **Verificar el tauler només amb les caselles buides.** La semblança amb el damer baixa amb les peces encara que el quadrilàter sigui correcte (taulers plens correctes: 0,40–0,46). Fent servir només les caselles sense deteccions, la puntuació hauria de separar millor els quadrilàters correctes dels desplaçats.
4. **Més dades de peces negres vistes des de dalt** per al classificador. Les modificacions provades (augmentació, pèrdua ponderada, 96 px) no van millorar la validació, perquè no ataquen aquesta causa. Els errors de test (dama → rei negre, cavall → peó negre) apunten a la forma de les peces negres escorçades.
5. **No fer servir el filtre amb aquest detector**, o fer-lo servir només amb un llindar baix, on sí que millora la F1 (a validació, de 0,9724 a 0,9871 amb un llindar de 0,001). No ho hem canviat perquè ho hem vist a test.

## 7.4 Limitacions

**Detectades després de mirar test i no corregides.** No les hem corregides perquè seria ajustar el sistema amb test:

- L'**assignació de caselles no té en compte la confiança del detector**: una caixa errònia pot fer que es mogui una peça real (T06 a test; G078_IMG001 i G078_IMG007 a validació, analitzats després d'avaluar test). Secció 6.4.
- El **filtratge espacial empitjora la F1 a test** (de 0,9996 a 0,9987), per 14 peces en joc de 4 taulers desplaçats que l'etapa 3 no havia marcat. A validació no canviava res. Secció 5.9.

**Decisions preses amb pocs casos:**

- La **política per als taulers marcats com a fallada** (no filtrar-los) es va decidir amb **una sola imatge** de validació (G076_IMG077). Secció 5.8.
- El **marge del filtre** (0,75 caselles) és el mínim que no perd les peces de V14, l'únic tauler desplaçat de validació; el desempat a favor de filtrar el vam fixar després de veure l'empat, abans de mirar test. Secció 5.8.
- El **llindar de confiança del tauler** (0,30) es va fixar amb 20 imatges de la mostra i 10 més de puntuació baixa, amb una sola fallada grossa. Secció 5.4.
- La **localització** s'ha valorat a ull amb 20 imatges de validació i 20 de test. La valoració l'hem confirmat tots dos, però és subjectiva, i 18 de 20 és una estimació amb molta incertesa. Secció 5.5.
- La **variant de localització** es va dissenyar mirant la mateixa mostra de validació amb què es va triar, i per això el 19 de 20 de validació és optimista. Secció 5.4.
- Les **comparacions del classificador** s'han fet amb 2 llavors i 15 èpoques fixes; el soroll entre llavors (≈ 0,003) limita les diferències que podem detectar, i l'augmentació potser necessitava més èpoques. Secció 5.2.
- El **detector** s'ha entrenat una sola vegada: no hem comparat 640 i 1024 px, l'*early stopping* el va aturar a l'època 29 de 50 sense fer les èpoques finals sense *mosaic*, i el desempat entre NMS 0,5 i 0,6 és una decisió nostra. Seccions 4.3 i 5.6.

**Limitacions del dataset i de l'avaluació:**

- Totes les imatges provenen del mateix entorn de captura (mateixa taula, moqueta i tipus de tauler). El test mesura la generalització a noves posicions i sessions, no a entorns nous. Secció 2.4.
- Les peces capturades no estan anotades. Una detecció d'una capturada compta com a FP encara que sigui una peça real, i el detector ha après a ignorar-les; si calgués comptar-les, caldria anotar-les i reentrenar. Secció 6.3.
- La **reconstrucció 8 × 8 només es pot valorar visualment**, perquè no hi ha posicions de caselles anotades. La matriu de referència (construïda amb les anotacions) no veu els errors del tauler, i l'estimació de reconstruccions correctes (17 de 20 a validació, 11 de 20 a test) depèn de la valoració visual. Secció 6.4.
- No identifiquem l'orientació del tauler ni el costat de les blanques: les files i les columnes són les de la vista rectificada, sense la notació a1–h8. Secció 4.4.
- La homografia suposa que el tauler és pla; el paper doblegat (B10) no es pot rectificar bé. Secció 6.2.
- El punt de suport (y + h − 0,30·w) suposa que la base de la peça és tan ampla com la caixa i que l'elevació de la càmera és semblant a totes les fotos. Secció 5.8.

# 8. Reproducibilitat i contribucions

## 8.1 Entorn i versions

| Element | Versió o valor |
|---|---|
| Sistema local | Windows 11, CPU Intel i5-9400, 16 GB de RAM, sense GPU NVIDIA |
| Python | 3.12.10, entorn virtual `.venv`, kernel Jupyter «Python (PIV escacs)» |
| Biblioteques (local) | torch 2.14.1 (CPU), torchvision 0.29.1, numpy 2.5.4, pandas 3.1.0, opencv-python 5.0.0.93, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, pillow 13.0.0, ultralytics 8.4.239, python-docx 1.2.0 |
| Entrenament del detector | Google Colab, GPU Tesla T4, ultralytics 8.4.239, torch 2.14.1+cu130 |
| Llavor | 42 (`CODI/config.py`, `LLAVOR`) per a tot el que és aleatori; la llavor 43 només per mesurar el soroll a la fase 2B |

Les versions exactes són a `requirements.txt`, i la instal·lació (inclosa la solució a l'error `WinError 1114` de torch a Windows) és al `README.md`.

## 8.2 Dades, partició i configuracions

- **Dades**: *New Dataset* v2, Roboflow Universe, https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2. Llicència CC BY 4.0. Exportació en COCO JSON sense preprocessat ni augmentació. La carpeta `DATASET/` és de només lectura i no es puja a git.
- **Partició**: `RESULTATS/particions/manifest.csv` (imatge, grup i partició), generada de manera determinista per ordre del codi de grup; no depèn de cap llavor i no s'ha recalculat mai. Totes les etapes la llegeixen d'aquest fitxer.
- **Etiquetes**: `RESULTATS/particions/etiquetes.json`, generat des de `CODI/dades/etiquetes.py` (mapatge `id COCO − 1` i classe única «peça»).
- **Transformacions de coordenades**: `CODI/dades/coordenades.py` (redimensionat amb marges i pas de caixes i punts entre l'original i la imatge reduïda, en tots dos sentits).
- **Llavor**: 42 per a la inicialització dels pesos, l'ordre dels lots, les augmentacions i la selecció d'exemples, amb els algorismes deterministes de PyTorch activats. A la fase 2B, cada configuració s'entrena també amb la llavor 43 per mesurar el soroll; l'augmentació fa servir un generador propi (llavor + 1000) perquè l'ordre dels lots sigui idèntic amb augmentació i sense.
- **Configuracions finals**: classificador a `RESULTATS/models/classificador_final/classificador.json`; detector a `RESULTATS/deteccio/detector_final.json` (NMS 0,6, llindar 0,37); integració a `RESULTATS/integracio/sistema_final.json` (punt de suport f = 0,30, marge 0,75 caselles, taulers fallats sense filtrar, banda de frontera 0,1, llindar de dubte 0,8).

## 8.3 Models i pesos

| Model | Procedència | Fitxer | SHA-256 |
|---|---|---|---|
| Pesos inicials del detector | YOLO11s preentrenat a COCO (80 classes), *release* oficial d'Ultralytics: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt; no s'havia entrenat mai amb aquest dataset | `yolo11s.pt` | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| Detector final | YOLO11s ajustat per nosaltres a Colab (millor època, la 19) | `RESULTATS/deteccio/entrenament/best.pt` | `7609f8d385c11cb3d9db7c69a783f54cd6b416bb77b36408047a458d8aedaad5` |
| Classificador final | CNN entrenada des de zero per nosaltres (`base_64`, llavor 42) | `RESULTATS/models/classificador_final/model.pt` | `a2758846bf406dad614475f090d63e655e14d48ff1496ad8720da9f083f49ec7` |

Els fitxers de pesos (`*.pt`) no es pugen a git per la seva mida. Les empremtes permeten comprovar que els pesos que fem servir són els que han donat els resultats de l'informe.

## 8.4 Com es reprodueix cada etapa

Cada notebook es pot executar de principi a fi amb `.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace NOTEBOOKS\<nom>.ipynb`. Els que entrenen o calculen coses lentes llegeixen per defecte els resultats desats; una variable al principi del notebook permet tornar-los a calcular.

| Etapa | Notebook | Codi | Què es reutilitza per defecte | Com es torna a calcular |
|---|---|---|---|---|
| 1 · Dades | `01_preparacio_dades.ipynb` | `CODI/dades/` | El manifest (no es recalcula mai) | — |
| 2 · Classificació | `02_classificacio_peces.ipynb` | `CODI/classificacio/` | Retalls a `RESULTATS/retalls/` (es regeneren si no hi són, ≈ 75 s), historials i models desats | `FORCAR_ENTRENAMENT = True`; experiments de la 2B: `python -m CODI.classificacio.experiments base_64 lrconst_64 aug_64 aug_esborrat_64 pesos_64 base_96 --llavors 42 43` |
| 3 · Localització | `03_localitzacio_tauler.ipynb` | `CODI/tauler/` | `RESULTATS/tauler/cantonades_val_test.csv` | `FORCAR_LOCALITZACIO = True` (≈ 10–20 min a CPU) |
| 4 · Detecció (entrenament) | `04_deteccio_colab.ipynb` (Google Colab) | `CODI/deteccio/exportar_yolo.py` | `RESULTATS/deteccio/entrenament/` | Vegeu el paràgraf següent |
| 4 · Detecció (avaluació) | `04_deteccio_peces.ipynb` | `CODI/deteccio/` | Deteccions a `RESULTATS/deteccio/deteccions/` | Esborrar la memòria cau de deteccions (0,46 s per imatge a CPU) |
| 5 · Integració | `05_integracio.ipynb` | `CODI/integracio/` | `RESULTATS/integracio/classificacio_deteccions.csv` | Esborrar-lo; `analitzar_tauler(ruta)` fa tota la cadena sense memòria cau |

**Entrenament del detector a Colab, sense Google Drive.** El muntatge de Google Drive fallava amb el nostre compte, i per això el notebook `04_deteccio_colab.ipynb` treballa al disc local de la màquina de Colab:

1. En local, `python -m CODI.deteccio.exportar_yolo` exporta les imatges de train i val a 1024 px amb les etiquetes YOLO i en fa el zip `RESULTATS/deteccio/yolo_peces.zip`. **Test no hi és.**
2. A Colab (GPU T4), es puja el zip des del navegador, s'instal·la ultralytics 8.4.239, es descarreguen els pesos inicials, se'n calcula i desa l'empremta SHA-256 i es comprova que tenen les 80 classes de COCO.
3. S'entrena amb la configuració de la secció 4.3 (llavor 42, `deterministic = True`). Ha durat 28,4 minuts, d'una tirada.
4. Es descarrega un zip amb `best.pt`, `args.yaml`, `results.csv` i els resums, que es desen a `RESULTATS/deteccio/entrenament/`.

El risc d'aquesta manera de treballar és que una desconnexió de Colab obliga a començar de nou; no va passar.

**Fitxers per etapa.** Detalls dels fitxers que produeix cada etapa:

- **Retalls del classificador**: `CODI/classificacio/retalls.py`, amb marge del 10 %, marges grisos fins a quadrat i `INTER_AREA`; memòria cau a `RESULTATS/retalls/` (no es puja a git).
- **Classificador**: configuració base a `RESULTATS/models/cnn_base_96px.pt` i `cnn_base_64px.pt` amb els `.json` del mateix nom i la normalització; historials per època a `RESULTATS/historials/`; experiments de la 2B a `RESULTATS/historials/experiments_2B/` (log inclòs) i resum a `RESULTATS/historials/resum_experiments_2B.csv`; model final carregat amb `CODI/classificacio/classificador.py`.
- **Localització del tauler**: configuració inicial a `CODI/tauler/localitzacio.py`; variant a `CODI/tauler/verificacio.py`; perfils i Fourier a `CODI/tauler/perfils.py`; color après amb train a `CODI/tauler/color.py`; localitzador a `CODI/tauler/localitzador.py` (`localitzar_tauler`, llindar de confiança 0,30). Mostres de la valoració visual a `RESULTATS/particions/mostra_tauler_val.csv` i `mostra_tauler_test.csv` (llavor 42), i valoració confirmada a `RESULTATS/tauler/valoracio_visual_mostres.csv`.
- **Detector**: transformacions a `RESULTATS/deteccio/transformacions_yolo.json` i comprovacions de l'exportació a `resum_exportacio_yolo.json`; inferència i retorn a l'original a `CODI/deteccio/inferencia.py`; mètriques pròpies a `metriques.py`; deteccions de val i test a `RESULTATS/deteccio/deteccions_val_test.csv`; recompte visual de capturades a `RESULTATS/deteccio/capturades_visibles_mostres.csv`.
- **Integració**: `CODI/integracio/suport.py` (punt de suport), `filtratge.py`, `sistema.py` (classificació de les deteccions, avaluació i fonts d'error), `caselles.py` (assignació, dubtes i matriu), `integrar.py` (`SistemaEscacs` i `analitzar_tauler`) i `figures.py`; peces amb la seva casella a `RESULTATS/integracio/peces_val_test.csv` i resultats de test a `resultats_sistema.json`.
- **Informe**: `INFORME/informe.md` és la font i `INFORME/informe.docx` es genera amb `python -m CODI.informe.generar_informe`; la guia per a l'oral, amb `python -m CODI.informe.generar_informe INFORME/guia_oral.md INFORME/guia_oral.docx`.

## 8.5 Contribucions

El projecte l'hem fet entre tots dos, i tots dos hem revisat i discutit totes les decisions, de manera que qualsevol de nosaltres pot explicar el sistema sencer. El repartiment principal de la feina ha estat aquest:

| Etapa | Alumne 1 | Alumne 2 |
|---|---|---|
| 1 · Preparació de dades | Lectura del COCO, mapatge d'etiquetes, exploració i particions per grups | Verificació de les dimensions i de les transformacions de coordenades, comprovacions de duplicats |
| 2 · Classificació | Experiments de la fase 2B (protocol estable, modificacions i regla de decisió) | Retalls, CNN base, entrenament i corbes (fase 2A), avaluació a test i anàlisi d'errors |
| 3 · Localització | Canny, Hough, configuració inicial i valoració visual de les mostres | Variant (semblança amb un damer), perfils i Fourier, color i localitzador |
| 4 · Detecció | Exportació YOLO i entrenament a Colab | Inferència local, mètriques pròpies, tria del llindar i de la NMS, peces capturades |
| 5 · Integració | Punt de suport, filtratge espacial i avaluació del sistema complet | Classificació de les deteccions, assignació a caselles, matriu 8 × 8 i `analitzar_tauler` |
| Informe i oral | Seccions 1–3, 6 i 7 | Seccions 4, 5 i 8, annexos i guia per a l'oral |

La valoració visual de la localització i el recompte de peces capturades els hem confirmat tots dos.

## 8.6 Citacions i recursos externs

**Dades i models**

- *New Dataset* (versió 2). Roboflow Universe, projecte `test-t6dds/new-dataset-lv9sg`. https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2. Llicència **CC BY 4.0**.
- G. Jocher i J. Qiu. *Ultralytics YOLO11* (versió 8.4.239), 2024. https://github.com/ultralytics/ultralytics. Llicència **AGPL-3.0**. N'hem fet servir el model YOLO11s preentrenat i la biblioteca per entrenar-lo i fer la inferència. Si publiquéssim el codi que en depèn, l'hauríem de distribuir amb una llicència compatible amb l'AGPL-3.0.
- T.-Y. Lin et al. «Microsoft COCO: Common Objects in Context». *ECCV*, 2014. Conjunt amb què es van preentrenar els pesos inicials del detector.

**Biblioteques**

- A. Paszke et al. «PyTorch: An Imperative Style, High-Performance Deep Learning Library». *NeurIPS*, 2019. https://pytorch.org (llicència BSD-3-Clause). Per a la CNN i com a base d'Ultralytics.
- G. Bradski. «The OpenCV Library». *Dr. Dobb's Journal of Software Tools*, 2000. https://opencv.org (llicència Apache 2.0). Lectura d'imatges, Canny, Hough, homografia i retalls.
- C. R. Harris et al. «Array programming with NumPy». *Nature* 585, 2020 (BSD-3-Clause); pandas (BSD-3-Clause); F. Pedregosa et al. «Scikit-learn: Machine Learning in Python». *JMLR* 12, 2011 (BSD-3-Clause), per a les mètriques de classificació i el k-means que agrupa les línies en dues famílies; P. Virtanen et al. «SciPy 1.0». *Nature Methods* 17, 2020 (BSD-3-Clause), per a l'assignació òptima (`linear_sum_assignment`); J. D. Hunter. «Matplotlib: A 2D Graphics Environment». *Computing in Science & Engineering*, 2007; Pillow; python-docx (MIT), per generar el Word; Jupyter.

**Mètodes**

- J. Canny. «A Computational Approach to Edge Detection». *IEEE TPAMI* 8(6), 1986.
- R. O. Duda i P. E. Hart. «Use of the Hough Transformation to Detect Lines and Curves in Pictures». *Communications of the ACM* 15(1), 1972.
- H. W. Kuhn. «The Hungarian Method for the Assignment Problem». *Naval Research Logistics Quarterly* 2, 1955.
- S. Ioffe i C. Szegedy. «Batch Normalization». *ICML*, 2015. D. P. Kingma i J. Ba. «Adam: A Method for Stochastic Optimization». *ICLR*, 2015. I. Loshchilov i F. Hutter. «SGDR: Stochastic Gradient Descent with Warm Restarts» (taxa en cosinus), *ICLR*, 2017, i «Decoupled Weight Decay Regularization» (AdamW), *ICLR*, 2019.

**Eina d'IA de suport**

Hem fet servir **Claude** (Anthropic), un assistent d'IA, a través de Claude Code, com a eina de suport durant tot el projecte. L'hem fet servir per:

- escriure i revisar codi de `CODI/` i dels notebooks;
- redactar esborranys de les explicacions dels notebooks, de l'informe i de la guia per a l'oral;
- proposar la valoració visual de la localització i el recompte de peces capturades, que després hem revisat i confirmat nosaltres;
- revisar la coherència de les xifres de l'informe amb les sortides dels notebooks.

Les decisions de disseny, els criteris d'avaluació i la interpretació dels resultats els hem revisat i validat nosaltres, i tots els números de l'informe surten de sortides reals dels notebooks.

[[SALT]]

# Annex A. Glossari

- **Partició train / val / test**: divisió de les dades en un conjunt per aprendre, un per triar i un per avaluar al final.
- **Fuita de dades**: quan informació del test arriba a l'entrenament i fa que el resultat sigui massa optimista.
- **Caixa COCO** `[x, y, w, h]`: rectangle definit per la cantonada superior esquerra, l'amplada i l'alçada, en píxels.
- **MD5**: empremta d'un fitxer que només coincideix si els fitxers són idèntics byte a byte.
- **dHash i distància de Hamming**: resum de 64 bits de l'aspecte d'una imatge i nombre de bits en què difereixen dos resums.
- **Macro-F1**: mitjana de la F1 de cada classe, sense ponderar per la seva freqüència; penalitza que el model falli les classes minoritàries.
- **Mapatge d'etiquetes**: correspondència fixa entre les categories del dataset i els números de classe que fa servir el model (aquí, `etiqueta = id COCO − 1`).
- **Bijecció**: correspondència en què cada element d'un conjunt va a un sol element de l'altre i al revés; garanteix que el mapatge es pot desfer sense ambigüitat.
- **Desequilibri de classes i ràtio de desequilibri**: situació en què unes classes tenen molts més exemples que d'altres; el ràtio és el nombre d'exemples de la classe més freqüent dividit pel de la menys freqüent (aquí, 10,0).
- **Relació d'aspecte**: proporció entre l'alçada i l'amplada d'una imatge o caixa (`h / w`).
- **Padding (marges) o letterbox**: omplir amb un color neutre l'espai que sobra en portar una imatge a una mida de destí sense deformar-la.
- **Orientació EXIF**: etiqueta de metadades que indica com s'ha de girar una foto per mostrar-la; unes biblioteques l'apliquen en llegir i d'altres no.
- **Registre de la transformació**: els paràmetres (escala i marges) que permeten portar coordenades de la imatge reduïda a l'original i al revés.
- **Punt de suport**: punt on la peça toca el tauler, aproximat pel centre de la base, (x + w/2, y + h − 0,30·w); és el que fem servir per decidir si la peça és sobre el tauler i a quina casella és.
- **Retall**: imatge petita i quadrada que conté una sola peça, extreta de la foto original a partir de la seva caixa.
- **INTER_AREA**: mètode de reducció d'imatges que fa la mitjana dels píxels originals que cauen dins de cada píxel nou; evita l'*aliasing*.
- **Normalització per canal**: restar a cada canal de color la seva mitjana i dividir-lo per la seva desviació estàndard (calculades amb train).
- **CNN (xarxa convolucional)**: xarxa neuronal que aplica filtres petits que llisquen per la imatge; aprèn ella mateixa quins filtres li serveixen.
- **Batch normalization (BatchNorm)**: capa que normalitza les activacions de cada canal amb la mitjana i la desviació del lot; estabilitza i accelera l'entrenament.
- **Max pooling i mitjana global**: reduccions de la mida espacial; el *max pooling* es queda el màxim de cada finestra de 2 × 2 i la mitjana global fa la mitjana de tot un mapa d'activació.
- **Logits i softmax**: els logits són les puntuacions sense normalitzar que dona la xarxa per a cada classe; la softmax les converteix en probabilitats que sumen 1.
- **Entropia creuada**: funció de pèrdua de classificació; val −log de la probabilitat que el model dona a la classe correcta.
- **Època, lot i taxa d'aprenentatge**: una època és una passada per tot train; un lot (*batch*) és el grup d'exemples amb què es fa cada actualització dels pesos; la taxa d'aprenentatge fixa la mida de cada actualització.
- **Adam**: optimitzador que adapta la mida del pas de cada pes segons la història dels seus gradients.
- **Sobreajust (overfitting)**: quan el model millora a train però no a validació perquè aprèn particularitats dels exemples d'entrenament.
- **Parada anticipada (early stopping)**: aturar l'entrenament quan la mètrica de validació deixa de millorar durant unes quantes èpoques.
- **Checkpoint**: còpia dels pesos del model en un moment de l'entrenament (aquí, la de la millor macro-F1 de validació).
- **Matriu de confusió**: taula amb una fila per classe real i una columna per classe predita; normalitzada per files, la diagonal és el recall de cada classe.
- **Precisió, recall i F1**: la precisió és la fracció de prediccions d'una classe que són correctes; el recall, la fracció d'exemples d'una classe que es detecten; la F1 n'és la mitjana harmònica.
- **Confusió de tipus i de color**: error en què la peça predita té el mateix color però un altre tipus (tipus), o el mateix tipus però l'altre color (color, etiquetes a ±6).
- **Mostreig estratificat**: dividir la població en grups (estrats) i triar exemples dins de cada un, perquè la mostra els cobreixi tots.
- **Histograma**: recompte de quants píxels té cada valor d'intensitat o de color; no conserva la posició dels píxels.
- **Retroprojecció d'un histograma**: mapa que dona a cada píxel la freqüència del seu color dins l'histograma d'una regió de referència.
- **Saturació (HSV)**: en l'espai de color HSV (to, saturació, valor), quant de «pur» és un color; els grisos, el blanc i el negre tenen saturació baixa.
- **Suavitzat gaussià**: filtre passa-baixos que substitueix cada píxel per una mitjana ponderada dels seus veïns amb pesos gaussians de desviació σ.
- **Gradient i detector de Canny**: el gradient mesura com canvia la intensitat; Canny marca com a vores els màxims locals del gradient, amb dos llindars i histèresi.
- **Transformada de Hough**: mètode de votació que troba rectes (ρ, θ) amb molts punts de vora alineats.
- **Supressió de no-màxims**: quedar-se només amb la millor de diverses deteccions gairebé iguals (aquí, rectes de Hough).
- **k-means**: algorisme que agrupa dades en k grups assignant cada punt al centre més proper i recalculant els centres.
- **Punt de fuga**: punt de la imatge cap al qual convergeixen rectes que al món real són paral·leles.
- **Homografia**: transformació projectiva de 8 paràmetres entre dos plans; es determina amb 4 correspondències de punts.
- **Vista rectificada**: imatge del tauler vista «des de dalt», obtinguda aplicant la homografia; aquí, de 512 × 512 px.
- **Criteri de regularitat**: en el nostre localitzador, buscar 9 línies que encaixin amb un espaiat regular vist en perspectiva.
- **Decreixement en cosinus de la taxa d'aprenentatge (*cosine annealing*)**: horari en què la taxa d'aprenentatge baixa des del valor inicial fins a 0 seguint mig període d'un cosinus; fa que el model final sigui estable.
- **Model final i millor checkpoint**: el model final és el de l'última època; el millor checkpoint és el de l'època amb la millor mètrica de validació (un pic, i per tant un valor optimista).
- **Soroll d'entrenament**: variació del resultat d'una mateixa configuració quan només canvia la llavor (pesos inicials i ordre dels lots).
- **Comparació aparellada**: comparar dues configuracions amb la mateixa llavor, de manera que comencen igual i només difereixen en el canvi que estudiem.
- **Augmentació de dades**: transformacions aleatòries que conserven la classe (mirall, escala, translació, brillantor, contrast) aplicades als exemples de train a cada època.
- **Esborrat aleatori (*random erasing*)**: augmentació que tapa un rectangle petit del retall amb un color neutre.
- **Pèrdua ponderada**: entropia creuada en què cada exemple es multiplica per un pes que depèn de la seva classe; aquí N / (12 · n_c), perquè totes les classes contribueixin igual.
- **Confiança d'una predicció**: probabilitat que la softmax dona a la classe predita.
- **Perfil de projecció**: corba que resumeix una imatge sumant, per a cada columna (o fila), un valor dels seus píxels; aquí, el mòdul del gradient horitzontal.
- **Transformada de Fourier (FFT) i espectre**: descomposició d'un senyal en sinusoides; l'espectre (mòdul) diu quanta energia té cada freqüència. La FFT és l'algorisme ràpid per calcular-la.
- **Harmònic**: freqüència múltiple de la fonamental (16, 24… cicles per a un patró de 8 cicles); apareix quan el patró té pics estrets en lloc de ser una sinusoide.
- **Fase**: on comença un patró periòdic; dos perfils desplaçats tenen el mateix espectre però una fase diferent.
- **Finestra de Hann**: multiplicació del senyal per una campana que el porta a zero als extrems abans de la FFT, per evitar energia falsa causada pel tall.
- **Índex de periodicitat**: en el nostre treball, fracció de l'energia de l'espectre del perfil rectificat que cau a 8, 16 i 24 cicles (±1).
- **Correlació de Pearson**: mesura entre −1 i 1 de si dos conjunts de valors pugen i baixen junts; no depèn de la mitjana ni de l'escala.
- **Ajust de plantilla (*template matching*)**: comparar una imatge amb un patró ideal (aquí, un damer de ±1) per mesurar-ne la semblança.
- **Hipòtesi 1D**: sèrie de 9 línies d'una família que encaixa amb el criteri de regularitat; la variant en guarda les 5 millors per família.
- **Candidat desplaçat**: quadrilàter obtingut movent un altre una casella en una direcció a l'espai rectificat i tornant a la foto amb la homografia inversa.
- **Configuració inicial i variant**: les dues configuracions comparades a l'etapa 3; només difereixen en com es tria el quadrilàter final.
- **Puntuació de confiança del tauler**: semblança amb el damer del quadrilàter triat; si és inferior a 0,30 marquem la localització com a fallada probable.
- **Valoració visual correcte / parcial / incorrecte**: classificació manual de cada localització amb els criteris de l'enunciat (tot el tauler, sense el marc, quadrícula alineada).
- **Detector d'objectes**: model que, a partir d'una imatge, retorna caixes amb una classe i una confiança; aquí, una sola classe «peça».
- **YOLO**: família de detectors d'una sola passada que, per a cada posició d'una graella, predien una caixa i una confiança.
- **Ajust fi (*fine-tuning*)**: continuar l'entrenament d'un model preentrenat amb les nostres dades en lloc de començar de zero.
- **IoU (intersecció sobre unió)**: àrea compartida per dues caixes dividida per l'àrea que ocupen entre totes dues; val 1 si coincideixen i 0 si no es toquen.
- **NMS (supressió de no-màxims)**: pas que, entre caixes solapades, es queda la de més confiança i elimina les que s'hi solapen per sobre d'un llindar de IoU.
- **Llindar de confiança**: confiança mínima perquè acceptem una detecció.
- **TP, FP i FN en detecció**: deteccions emparellades amb una peça, deteccions sense parella i peces sense cap detecció.
- **Emparellament u a u**: cada anotació justifica com a molt una detecció; aquí, de manera voraç per ordre de confiança.
- **Duplicat, caixa mal localitzada i FP de fons**: FP sobre una peça que ja tenia detecció, FP amb IoU entre 0,1 i 0,5 amb alguna peça, i FP lluny de qualsevol peça anotada.
- **Recomptes globals**: sumar TP, FP i FN de totes les imatges abans de calcular P, R i F1.
- **AP@0,5 i mAP50**: àrea sota la corba precisió–recall amb IoU ≥ 0,5; la mAP és la mitjana per classes (aquí n'hi ha una).
- **mAP50-95**: mitjana de l'AP amb llindars d'IoU de 0,5 a 0,95; premia les caixes molt ajustades.
- **Aptitud (*fitness*)**: mètrica que Ultralytics fa servir per desar el millor model i per a l'*early stopping* (aquí, mAP50-95 de val).
- **Mosaic i `close_mosaic`**: augmentació que enganxa quatre imatges en una graella de 2 × 2, i nombre d'èpoques finals en què es desactiva.
- **AdamW**: variant d'Adam amb el decaïment dels pesos separat de l'actualització del gradient.
- **AMP (precisió mixta)**: entrenar amb nombres de 16 bits on es pot, per anar més de pressa i gastar menys memòria a la GPU.
- **Peça capturada**: peça que ja no és en joc i queda al costat del tauler; al dataset no està anotada.
- **Punt de suport aproximat (etapa 4)**: punt mig del costat de baix de la caixa (f = 0); a l'etapa 5 l'hem substituït pel punt de suport amb f = 0,30.
- **Filtratge espacial**: conservar només les deteccions amb el punt de suport dins del tauler (ampliat amb un marge), sense mirar la imatge.
- **Marge del filtre**: distància, en caselles, que ampliem el tauler per cada costat abans de filtrar (aquí, 0,75).
- **Tauler marcat com a fallada**: imatge en què la semblança amb el damer del quadrilàter és inferior a 0,30; no la filtrem i n'invalidem la matriu amb un avís.
- **Casella natural**: casella on cau el punt de suport rectificat, ⌊v / 64⌋ i ⌊u / 64⌋.
- **Conflicte de casella**: dues o més peces amb la mateixa casella natural.
- **Algorisme hongarès (assignació òptima)**: mètode que assigna cada peça a una casella diferent minimitzant la suma de costos (aquí, distàncies² al centre de la casella).
- **Casella dubtosa**: casella amb probabilitat del classificador < 0,8, amb el punt a menys de 0,1 caselles d'una frontera o amb una peça moguda per un conflicte.
- **Matriu de referència**: matriu 8 × 8 construïda amb les caixes i les classes anotades, el mateix tauler i les mateixes regles; serveix per mesurar els errors del detector, del filtre i de la CNN, però no els del tauler.
- **TP del sistema**: detecció amb IoU ≥ 0,5 amb una anotació i amb la mateixa classe (tipus i color).
- **Propagació d'errors**: un error d'una etapa arriba a les següents (una peça no detectada no es pot classificar; un tauler desplaçat desplaça totes les caselles).
- **Comparació aparellada**: comparar dues variants sobre els mateixos elements (aquí, les mateixes peces amb la caixa anotada i amb la del detector), de manera que només canvia una cosa.

# Annex B. Preguntes per preparar l'oral

Preguntes que ens pot fer el professor a la prova oral i com les respondríem. Estan ordenades per etapes i, dins de cada etapa, de les més probables a les menys. Totes les xifres surten de les seccions 5 i 6 de l'informe.

## B.1 Visió de conjunt i metodologia

**Expliqueu el sistema en un minut.** A partir d'una foto, dues branques independents: l'etapa 3 localitza la quadrícula amb processat clàssic (Canny, Hough, tria del quadrilàter que més s'assembla a un damer) i en calcula la homografia H, i l'etapa 4 detecta totes les peces amb un YOLO11s d'una sola classe. A l'etapa 5, cada caixa es redueix al seu punt de suport, que portem a la vista rectificada amb H: si cau dins del tauler (amb marge), retallem la caixa de la foto original i la classifiquem amb la CNN de l'etapa 2 (12 classes); finalment l'assignem a una casella i construïm la matriu 8 × 8, amb les caselles dubtoses marcades. Totes les decisions s'han pres amb validació i test s'ha fet servir un sol cop per etapa.

**Quins són els resultats finals?** A test: classificador sobre retalls anotats, accuracy 0,9842 i macro-F1 0,9751; localització (variant), 18 correctes, 1 parcial i 1 incorrecte de 20; detector, P 0,9993, R 0,9999 i F1 0,9996; amb filtratge, F1 0,9987; CNN sobre deteccions, accuracy 0,9841 i macro-F1 0,9733; sistema complet amb tipus i color, P 0,9835, R 0,9820 i F1 0,9828. La matriu 8 × 8 només es pot valorar visualment: és idèntica a la de referència en el 73,7 % de les imatges de test i estimem 11 de 20 reconstruccions del tot correctes a la mostra fixa.

**Com us heu assegurat de no fer servir test per decidir res?** Test té els seus propis 3 grups i no s'ha fet servir per triar cap paràmetre: el model de la CNN, la resolució, la variant de localització, el llindar i la NMS del detector, el punt de suport, el marge del filtre i el llindar de dubte s'han triat amb validació. Cada etapa s'ha avaluat a test un sol cop, amb tot fixat (els paràmetres de l'etapa 5 es van desar a `sistema_final.json` abans). El zip del detector per a Colab no contenia test. Quan, després de mirar test, hem vist problemes (el filtre que empitjora, la regla de conflictes), no els hem corregit: els expliquem com a limitacions.

**D'on vénen els errors del sistema complet?** A test, de 130 peces no trobades, 115 són errors de classificació (113 de tipus i 2 de color), 14 les ha tret el filtre perquè el tauler estava desplaçat i 1 és un peó tapat que el detector no troba. Dels 119 FP, 115 són els mateixos errors de classe i 4 són errors del detector. Per tant, la CNN és la font dominant; el tauler és la font més greu, perquè quan es desplaça mou tota la matriu (secció 6.6).

**Com classifiqueu cada error com de detecció, filtratge, classificació o casella?** Per a cada anotació no trobada mirem, en ordre: si cap detecció acceptada la cobria amb IoU ≥ 0,5 (si no, és de detecció); si la cobria una detecció que el filtre ha tret (filtratge); i si la detecció hi era però la classe és equivocada (classificació, de tipus o de color). Els FP es reparteixen entre errors del detector (duplicats, caixes mal ajustades, fons) i classes equivocades. Els errors de casella no es poden comptar perquè no hi ha posicions anotades: els estimem amb la matriu de referència i amb la valoració visual del tauler.

**Què canviaríeu si tornéssiu a començar?** Tres coses recolzades pels resultats: en un conflicte de casella, donar prioritat a la detecció més segura (els FP del detector han desplaçat peces reals a T06 i a G078_IMG001); fer servir els avisos de l'etapa 5 (peces al marge, conflictes) com a senyal de tauler desplaçat i no filtrar-lo, perquè els 14 FN de test vénen de taulers desplaçats no marcats; i dedicar més esforç a les peces negres vistes des de dalt, que concentren els errors de la CNN. Cap d'aquestes millores no s'ha provat: les proposem a la secció 7.3.

## B.2 Dades i protocol (etapa 1)

**Per què no repartiu les imatges a l'atzar?** Perquè les fotos d'un mateix grup són de la mateixa sessió i gairebé iguals entre elles; repartir-les a l'atzar provocaria fuita de dades i un test massa optimista.

**Com sabeu que no hi ha duplicats entre particions?** Hem comprovat noms originals, MD5 i un hash perceptual. Les quatre parelles més semblants són el mateix entorn amb posicions diferents, no la mateixa foto.

**Per què heu fet la partició per ordre i no amb una llavor?** Perquè és simple i determinista. El risc era que l'ordre estigués relacionat amb les condicions de captura; ho hem comprovat (classes presents a tot arreu, proporcions semblants) i només hem vist que test té una mica més de peces per imatge.

**Què passa amb les peces capturades?** No estan anotades. Per a l'enunciat, una detecció fora del tauler sense anotació és un fals positiu. A la pràctica, el detector ha après a ignorar-les (a train mai no tenien caixa): a les mostres de 40 imatges hi ha 228 capturades visibles i cap no es detecta per sobre del llindar, i a tot val i test només n'hi ha una de detectada (G091_IMG036), que el filtre espacial elimina.

**Per què test té més peces per imatge?** Perquè el 21,4 % de les seves imatges tenen les 32 peces sobre el tauler, el doble que train (10,3 %) i validació (10,9 %). Hi ha més oclusions, i ho veiem als resultats: tots els components rendeixen una mica pitjor a test que a validació, i les fallades de localització de les mostres són totes en taulers plens.

**Com de desequilibrades estan les classes i què hi heu fet?** Els peons són el 51,4 % de les caixes i les dames el 5,3 %; el ràtio entre la classe més i la menys freqüent és 10. Per això triem i avaluem amb la macro-F1. A la fase 2B vam provar una pèrdua ponderada per classe i no va millorar (+0,0002 i −0,0031): les classes minoritàries no són les pitjors, i els errors vénen de la forma de les peces negres.

**Per què les etiquetes van de 0 a 11 i no de 1 a 12, com al JSON?** Perquè la funció de pèrdua de PyTorch interpreta l'etiqueta com la posició de la sortida correcta de la xarxa, que comença a 0. Amb els ids del JSON caldrien 13 sortides i una no veuria mai cap exemple (la categoria `Chess-Pieces`, que no té anotacions). Restem 1 a cada id.

**On es defineix el mapatge i com sabeu que és correcte?** Una sola vegada, a `CODI/dades/etiquetes.py`, amb una còpia a `etiquetes.json`. El codi comprova que les categories del JSON són exactament les esperades, que el mapatge és bijectiu i que les 43.142 caixes reben etiqueta. Si el dataset canviés d'ordre, la comprovació fallaria.

**Quina diferència hi ha entre les etiquetes del classificador i les del detector?** Són les mateixes caixes i les mateixes imatges: el classificador fa servir les 12 classes (0–11) i el detector, una sola classe «peça». El detector diu on hi ha una peça i el classificador diu quina és.

**Quina mida tenen les imatges? Totes iguals?** No: n'hi ha de 3.024 × 3.024 (1.447) i de 3.072 × 3.072 (630), segons el grup. Ho hem comprovat llegint la mida real de cada fitxer, i coincideix amb el JSON. Per això el factor d'escala es calcula per a cada imatge.

**Com sabeu que la transformació de coordenades és correcta?** De dues maneres. Numèricament, anar a la imatge reduïda i tornar a l'original dona un error màxim de l'ordre de 10⁻¹³ px per a les 43.142 caixes (criteri: < 10⁻⁶ px). Visualment, les caixes transformades cauen sobre les peces a la imatge reduïda. La comprovació visual és necessària perquè un error simètric (per exemple, oblidar el marge en tots dos sentits) passaria la prova numèrica.

**Heu tingut problemes amb l'orientació EXIF?** No. Cap imatge té etiquetes EXIF, i ho hem confirmat llegint una mostra amb OpenCV aplicant i ignorant l'orientació: mateixa forma i mateixos píxels.

## B.3 Classificació (etapa 2)

**Quina és la modificació justificada que heu adoptat?** La taxa d'aprenentatge decreixent amb un cosinus i 15 èpoques fixes, avaluant el model final en lloc del millor checkpoint. La comparació és controlada: mateixa xarxa, mateixes dades, mateixes llavors i mateix ordre dels lots, i només canvia l'horari de la taxa. Amb el cosinus, la macro-F1 de validació millora +0,0287 i +0,0203 amb les dues llavors respecte a la taxa constant, i la corba és unes deu vegades més estable a les últimes èpoques (rang de 0,0035 davant 0,0337).

**Quin és el resultat final del classificador?** A test, accuracy 0,9842 i macro-F1 0,9751 (114 errors de 7.237 retalls). L'hem avaluat una sola vegada, amb el model ja triat, i no hem canviat res després. A validació, el mateix model tenia 0,9913 i 0,9863.

**Quins errors fa el model final?** El 97,4 % són de tipus; només 3 de 7.237 retalls tenen el color equivocat. Les quatre classes pitjors són negres; la confusió més freqüent és dama negra → rei negre (17 casos), seguida de cavall negre → alfil negre. Les causes són el poc contrast dels detalls de les peces negres a 64 px, les vistes zenitals i les peces veïnes dins el retall.

**Com sabeu que una diferència és real i no casualitat?** Entrenant cada configuració amb dues llavors i comparant-les llavor a llavor. La mateixa configuració base dona 0,9863 i 0,9895 només canviant la llavor: aquest és el soroll (0,0032). Una modificació només compta si millora amb totes les llavors i la millora mitjana supera aquest soroll. La regla la vam escriure abans de veure els resultats.

**Per què 64 px i no 96?** Amb el protocol estable i dues llavors, 96 px queda per sota de 64 px (−0,0029 i −0,0044) i costa 2,4 vegades més per època i 2,25 vegades més memòria. Que no ajudi pot ser perquè, a 64 px, la peça ocupa encara uns 53 px, suficients per veure'n la silueta.

**Per què no adopteu l'augmentació, si redueix el sobreajust?** Perquè la nostra regla demana que millori la macro-F1 de validació a totes les llavors, i no ho fa (−0,0013 i −0,0148). Sí que elimina la distància entre train i validació (de 0,0121 a 0,0008), però la base ja generalitza bé a sessions noves del mateix entorn. A més, amb 15 èpoques la xarxa amb augmentació encara no ha après del tot train. Potser amb més èpoques ajudaria, però provar-ho seria canviar dues coses alhora.

**Si la pèrdua ponderada no millora, vol dir que el desequilibri no importa?** Vol dir que no és el que limita aquest classificador. Les classes minoritàries (les dames) no són les pitjors en general, i la pèrdua ponderada millora la dama blanca però empitjora una mica els cavalls i l'alfil negres: el balanç és nul (+0,0002 i −0,0031). Els errors són de forma: peces negres amb poc contrast, vistes zenitals i oclusions.

**Per què trieu el model per macro-F1 i no per accuracy?** Perquè els peons són el 51 % dels retalls: l'accuracy pot pujar encara que empitjorin les dames. La macro-F1 dona el mateix pes a les 12 classes.

**Per què test dona pitjor que validació?** Per dos motius. Test és més dens (el doble d'imatges amb les 32 peces), de manera que hi ha més oclusions. I la configuració s'ha triat amb validació, de manera que el valor de validació és una mica optimista. Per això reportem el de test.

**Per què feu els retalls de la imatge original i no d'una còpia reduïda?** Perquè el costat llarg de les caixes és d'entre 101 i 521 px a l'original, i a 96 px sempre les reduïm. Si primer reduíssim la foto sencera a 640 px, una peça típica quedaria en uns 26 px d'amplada, menys que el retall final, i hauríem perdut detall que ja no es pot recuperar.

**Com feu servir el classificador a l'etapa 5?** Amb `ClassificadorPeces.carregar()` i `classificar_caixes(imatge, caixes)`: llegeix el preprocessament del JSON desat amb el model i retalla cada caixa del detector de la foto original exactament com a train (marge del 10 %, gris fins a quadrat, 64 px, normalització de train). Retorna la classe i la seva probabilitat, que guardem separada de la confiança del detector. Amb les caixes anotades reprodueix exactament el resultat de l'etapa 2 (validació, accuracy 0,9912 i macro-F1 0,9863 sobre les mateixes peces).

**Per què no redimensioneu els retalls directament a 96 × 96?** Perquè les caixes són verticals (`h / w` mediana de 1,64) i amb un aspecte que depèn del tipus de peça (2,2 el rei, 1,6 el peó). Redimensionar-les directament les deformaria de manera diferent per a cada tipus. Per això hi afegim marges grisos fins a fer-les quadrades i després les reduïm a 64 px.

**Per què afegiu un marge del 10 % a les caixes?** Perquè les caixes anotades són molt ajustades i a l'etapa 5 retallem caixes del detector, que no són exactes: un marge evita tallar la peça. L'hem triat mirant retalls amb marges de 0 a 20 % i mesurant, a train, quanta superfície ocupen altres peces: amb el 10 % passa de 0,144 a 0,160. No l'hem ajustat amb validació. A l'etapa 5 hem vist que funciona: la CNN fa gairebé el mateix amb les caixes del detector que amb les anotades (1 error més de 7.222 a test).

**Per què ompliu de gris i no agafeu més imatge al voltant per fer el retall quadrat?** Perquè agafar més imatge als costats hi faria entrar més peces veïnes, que ja són la primera causa d'error. El gris (114) és un valor neutre, el mateix que fem servir en redimensionar imatges senceres, i és igual a tots els retalls, de manera que la xarxa aprèn a ignorar-lo.

**Per què calculeu la normalització només amb train?** Perquè qualsevol estadística calculada amb validació o test és informació d'aquests conjunts que entra en el model. L'efecte seria petit, però la regla és que validació i test no intervenen en cap decisió d'entrenament. La guardem per aplicar-la igual als retalls del detector.

**Podeu saber quan el classificador s'equivoca?** En part, amb la confiança. A test, el 72,8 % dels errors tenen una probabilitat de la classe predita inferior a 0,7, davant de l'1,2 % dels encerts. A l'etapa 5 ho fem servir per marcar caselles dubtoses, amb un llindar de 0,8 triat amb validació: a test, aquesta marca recull el 87,0 % dels errors de classe.

**Com distingiu un error de tipus d'un de color?** Per com hem definit les etiquetes: 0–5 negres i 6–11 blanques amb el mateix ordre de tipus. El tipus és l'etiqueta mòdul 6 i el color, la divisió entera per 6. Dues etiquetes a ±6 són la mateixa peça de l'altre color.

**Per què una xarxa tan petita?** Perquè entrenem a CPU i la fase 2B necessita diverses comparacions. Hem mesurat que la xarxa amb el doble de filtres triga unes 2,4 vegades més per lot. Les corbes mostren que la petita arriba al 99,8 % d'accuracy a train, de manera que capacitat no li'n falta.

**Per què la CNN té 4 blocs i acaba amb una mitjana global?** Quatre blocs porten un retall de 96 px a mapes de 6 × 6 i fan que les últimes capes vegin pràcticament tota la peça. La mitjana global resumeix cada mapa en un número: la xarxa té pocs paràmetres (99.228), sobreajusta menys que amb capes denses grans i la mateixa arquitectura serveix per a 64 i 96 px.

**Què fa la BatchNorm i per què les convolucions no tenen biaix?** Normalitza cada canal amb la mitjana i la desviació del lot i després hi aplica una escala i un desplaçament apresos; estabilitza l'entrenament. Com que ja aprèn un desplaçament, el biaix de la convolució anterior seria redundant. En avaluar, fa servir mitjanes acumulades, per això posem el model en mode `eval()`.

**Per què la configuració base no té augmentació ni pesos de classe?** Perquè és la referència contra la qual mesurarem les modificacions de la fase 2B. Si la base ja ho portés tot, no podríem dir què aporta cada cosa. Cada modificació canviarà una sola cosa respecte a aquesta base.

**Quin rendiment té el model base?** A validació, accuracy 0,9844 i macro-F1 0,9762 a 96 px, amb 96 errors de 6.173 retalls. No l'hem avaluat a test: a test només hem avaluat el model final de la fase 2B (macro-F1 0,9751).

**Quins errors feia el model base?** Pràcticament tots són de tipus (93 de 96) i cap és només de color. Les causes que veiem són una altra peça dins el retall (sobretot peons tapats per peces més grans), les vistes gairebé zenitals i les peces negres sobre caselles fosques.

**La xarxa sobreajusta?** Una mica, en la configuració base: a la millor època, la macro-F1 és de 0,994 a train i de 0,976 a validació. A la fase 2B, l'augmentació va eliminar aquesta distància (de 0,0121 a 0,0008), però no va millorar la macro-F1 de validació, i per això no l'hem adoptada.

**Per què oscil·lava la corba de validació i com ho vau resoldre?** A la configuració base (fase 2A), la taxa d'aprenentatge era constant (10⁻³) i, al final de l'entrenament, Adam encara feia passos grans; a més, la validació són només 3 sessions, de manera que un petit canvi del model fa fallar molts retalls alhora (a 96 px, la macro-F1 passava de 0,962 a 0,855 i tornava a 0,961 en tres èpoques). A la fase 2B ho vam resoldre amb la taxa decreixent en cosinus: el rang de la macro-F1 a les 5 últimes èpoques baixa de 0,0337 a 0,0035.

**Per què vau deixar de fer servir la parada anticipada?** A la configuració base (fase 2A), aturàvem quan la macro-F1 de validació feia 5 èpoques que no millorava i ens quedàvem el millor checkpoint. A la fase 2B la vam substituir per 15 èpoques fixes amb taxa decreixent i el model final, perquè triar el millor checkpoint era triar un pic de validació, i el resultat era optimista.

**Per què només 2 llavors?** Per temps de CPU: cada execució triga 14 min a 64 px i 33 min a 96 px. Les 3 llavors previstes eren ≈ 5,5 h; amb 2, 3,6 h. Havíem previst una tercera llavor per a les finalistes si quedaven més a prop que el soroll, però no ha calgut: la segona millor (`pesos_64`) ja empitjora amb la llavor 43, i cap resultat de la tercera podria fer-la complir la regla.

**Per què el model final és el de la llavor 42 i no el de la 43, que surt millor a validació?** Perquè triar la llavor amb la millor validació seria tornar a triar un pic, i el resultat seria optimista. La llavor del model final la vam fixar abans d'entrenar (la 42, la del projecte).

**L'entrenament és reproduïble?** Sí: llavor 42 per a Python, NumPy i PyTorch, generador fix per a l'ordre dels lots, algorismes deterministes de PyTorch, partició fixa al manifest i retalls regenerables des del notebook. El checkpoint i la configuració completa estan desats.

## B.4 Localització del tauler (etapa 3)

**Quina és la configuració inicial i quina la variant?** La inicial és la cadena de la revisió intermèdia sense cap canvi: Canny i Hough a 640 px, dues famílies de línies amb k-means, la millor sèrie de 9 línies regulars de cada família i la homografia. La variant canvia només la tria final: guarda les 5 millors sèries de cada família, hi afegeix els quadrilàters desplaçats una casella i tria el que s'assembla més a un damer a la vista rectificada.

**Quins resultats heu obtingut?** A les 20 imatges de validació, la inicial dona 4 correctes, 7 parcials i 9 incorrectes, i la variant, 19 correctes i 1 incorrecte. A les 20 de test, només amb la variant: 18 correctes, 1 parcial i 1 incorrecte.

**Com heu valorat la localització?** Visualment, com demana l'enunciat, amb el quadrilàter sobre la foto original i la quadrícula 8 × 8 sobre la vista rectificada, mostrant també una casella de context al voltant per veure si el marc queda fora. Correcte vol dir les 64 caselles, sense marc i amb un desajust inferior a un quart de casella; parcial, un error d'una fila o columna com a màxim, o un desajust més gran; incorrecte, la resta. Les mostres (20 de validació i 20 de test) es van fixar abans d'ajustar el mètode. La valoració la vam confirmar tots dos, i la reportem com a valoració manual, no com a exactitud geomètrica.

**Per què falla V14?** És la posició inicial amb 32 peces: les dues files de peces de cada costat tapen les vores de les files de fora, i cap de les 5 sèries 1D de cada família conté la quadrícula. La verificació només pot triar entre els candidats que rep.

**El resultat de validació no és optimista?** Sí. Hem dissenyat la variant mirant aquestes 20 imatges: hi hem descartat la mediana i el color. Per això el resultat que reportem és el de test (18 de 20), que hem mirat una sola vegada, amb tot decidit, i després del qual no hem canviat res.

**Quantes cantonades calen per a la homografia i per què?** Quatre. La homografia té 8 paràmetres i cada correspondència de punts dona 2 equacions. Si les cantonades estan mal triades, la quadrícula 8 × 8 superposada no coincideix amb les caselles, i és així com ho validem visualment.

**Per què heu canviat la tria i no els paràmetres de Hough o de Canny?** Perquè a l'exploració l'error típic era triar una sèrie desplaçada una línia: entrava el marc o es perdia la vora. Les línies bones hi eren, però el criteri 1D no podia distingir-les de les del marc. Canviar σ o els vots no ataca això. A més, canviant una sola idea la comparació és controlada.

**Què mostren els perfils de projecció i la transformada de Fourier?** Que abans de rectificar el perfil no és periòdic (la perspectiva canvia l'espaiat i hi ha marc, taula i moqueta) i que després té un pic cada 64 px, amb pics a l'espectre a 8 cicles per amplada i als harmònics. Les peces hi afegeixen vores, però no destrueixen la periodicitat.

**La periodicitat demostra que heu trobat el tauler?** No. La moqueta també és un damer, i un tauler correcte amb moltes peces pot ser poc periòdic (V06, 0,275). A més, el mòdul de Fourier no depèn de la fase: un quadrilàter desplaçat una casella té la mateixa periodicitat. A la mostra, el quadrilàter triat només és el més periòdic dels seus 9 veïns a 5 de 20 imatges.

**Llavors, per què la semblança amb el damer sí que funciona?** Perquè té fase: el patró ideal diu on ha d'haver-hi casella fosca i on clara. Un quadrilàter desplaçat mitja casella dona correlació gairebé 0 i un de desplaçat una casella sencera hi fa entrar el marc o la taula, que no alternen. A la mostra, el triat supera el millor dels seus veïns en 0,029 com a mínim.

**Per què no feu servir el color, si la proposta inicial l'incloïa?** L'hem après amb 70 imatges de train, com calia, però el marc és del mateix paper que la quadrícula: amb els quadrilàters de la variant, el 82 % (mediana) dels píxels de l'anell del marc tenen color de tauler. Una restricció de color no hauria eliminat l'error principal, i a més accepta les rajoles clares de la moqueta. Afegir-la hauria estat canviar dues coses a la vegada sense benefici.

**Què vol dir la puntuació de confiança i per què 0,30?** És la semblança amb el damer del quadrilàter triat. L'hem fixat mirant validació: les imatges de puntuació més baixa fora de la mostra eren sobretot taulers correctes amb moltes peces, i l'únic error gros (G076_IMG077, 0,128) era molt per sota. A 0,30 marquem 1 imatges de validació i 4 de test.

**La confiança detecta totes les fallades?** No. Les peces fan baixar la semblança encara que el quadrilàter sigui correcte, i un quadrilàter desplaçat una fila en un tauler buit pot tenir una semblança alta. Els errors de V14 (0,472), T19 (0,496) i T20 (0,592) no queden marcats. La marca només avisa de les fallades grosses; a l'etapa 5 hi hem afegit avisos independents (peces al marge i conflictes), que apareixen a V14, T19 i T20 però no corregeixen la matriu.

**Per què un histograma no localitza el tauler?** Perquè compta valors però no sap on són els píxels: dues zones diferents poden aportar els mateixos valors. A la imatge sencera domina la taula de fusta, i fora del tauler també hi ha blancs i negres (el marge del paper, les peces capturades, la moqueta). El color sí que serveix per seleccionar regions candidates: la retroprojecció elimina la fusta i gairebé tota la moqueta, però dona una regió irregular que inclou el marc.

**Com distingiu la quadrícula del marc?** Amb el criteri de regularitat: busquem 9 línies que encaixin amb un espaiat regular vist en perspectiva. Les línies del marc són a una fracció de casella i no segueixen aquest espaiat. Funciona quan les vores de la quadrícula són visibles; falla quan les peces les tapen, perquè llavors una línia del marc ocupa el lloc de la vora. *(A la fase 3 ho hem resolt amb la variant: entre els candidats desplaçats una casella, el que conté el marc s'assembla menys a un damer; vegeu les preguntes de la fase 3.)*

**Per què les dues famílies de línies no són perpendiculars ni paral·leles?** Per la perspectiva. Les línies que al tauler són paral·leles convergeixen a la foto cap a un punt de fuga, i l'angle entre les dues direccions depèn del punt de vista: a la nostra exploració va de 54° a 81°.

**Per què suavitzeu abans de Canny?** Perquè el gradient amplifica el soroll i les textures fines. Sense suavitzat, a V07 hi ha un 5,7 % de píxels de vora i 569 línies candidates; amb σ = 1,5, un 4,0 % i 86 línies, i les vores del tauler es conserven. Amb σ = 3 es comencen a perdre vores.

**Per què les peces surten deformades a la vista rectificada?** Perquè la homografia només és correcta per als punts del pla del tauler. Les peces sobresurten del pla i apareixen estirades en la direcció contrària a la càmera. Per això a l'etapa 5 assignem cada peça a una casella amb el punt de suport de la base, i retallem les peces de la foto original, no de la vista rectificada.

**Les cantonades són a 640 px o a l'original?** A l'original. Les trobem a 640 px, les portem a l'original amb la `Transformacio` i calculem la homografia allà. Hem comprovat que la homografia porta les cantonades exactament a les del quadrat de 512 × 512.

**Per què heu fixat la mostra de 20 imatges abans de provar res?** Perquè si la triéssim després de veure el mètode, sense voler triaríem imatges on surt bé i la valoració seria optimista. És el mateix principi que separar validació i test. L'hem estratificada per grup i per densitat de peces amb la llavor 42, i està desada en un fitxer que no canviarem.

**Per què localitzeu a 640 px i no a l'original?** Les línies del tauler fan centenars de píxels fins i tot a 640 px, i tot el processat va molt més ràpid. Guardem la transformació (escala 0,20833 o 0,21164 segons la mida de la foto) per portar les cantonades a l'original abans d'aplicar-hi la geometria; hem comprovat que les dues homografies coincideixen.

**La moqueta de quadres us confon?** En part. Amb l'histograma de la mateixa imatge, la retroprojecció la descartava gairebé tota; amb l'histograma après amb train (fase 3), en canvi, accepta les rajoles clares, que són d'un gris poc saturat com el blanc del paper. A més, les seves vores són rectes en direccions semblants a les del tauler i, en algun cas, el criteri de regularitat les agafa com a vores de la quadrícula. A la foto original aporta energia a freqüències baixes de l'espectre. Amb la variant, cap quadrilàter triat de les mostres salta a la moqueta (amb la inicial, V17 sí).

**Per què el valor absolut de la correlació?** Perquè no sabem si la casella de la cantonada que hem triat com a primera és fosca o clara: depèn de com estigui girat el tauler a la foto. Un damer en contrafase (correlació −1) és igual de bo que un en fase (+1).

**Per què píxel a píxel i no la mediana de cada casella, com pensàveu al principi?** Perquè la mediana resumeix cada casella en un valor i no veu desajustos de fins a mitja casella ni una franja del marc dins la casella. Amb medianes es triaria un candidat diferent a 19 de 20 imatges de la mostra, i a V01 i V02 es triaria un quadrilàter que inclou el marc. La correlació compara cada píxel amb el lloc exacte on hi hauria d'haver el canvi de casella.

**Per què vau haver de treure les peces per aprendre el color del tauler?** Perquè les peces blanques són de fusta clara, del mateix color que la taula. Amb les peces a la regió de referència, la màscara acceptava del 76 al 96 % de la imatge, taula inclosa; sense, entre el 48 i el 56 %.

**Quant triga?** Al notebook 03, la configuració inicial triga 1,05 s per imatge (amb la lectura de l'original) i la variant, 0,93 s sobre la còpia de 640 px (225 rectificacions petites de 128 × 128 px); els temps varien una mica entre execucions. Per a les 606 imatges de validació i test, això són uns 10–20 minuts a CPU, i per això les cantonades es desen a `cantonades_val_test.csv` i l'etapa 5 les llegeix en lloc de tornar a localitzar. A `analitzar_tauler`, que localitza cada foto en el moment, la localització i el detector s'emporten gairebé tot el temps (≈ 0,4–0,8 s i ≈ 0,5 s per imatge; secció 4.4).

## B.5 Detecció (etapa 4)

**Quin detector heu fet servir i d'on surten els pesos?** YOLO11s d'Ultralytics 8.4.239, preentrenat a COCO (80 classes), descarregat de la *release* oficial (`yolo11s.pt`, v8.4.0). N'hem desat l'empremta SHA-256 a `resum_entrenament.json`, i abans d'entrenar hem comprovat que tenia les 80 classes de COCO: no s'havia entrenat amb el nostre dataset. L'hem ajustat a una sola classe «peça».

**Per què 1024 px i no 640?** A 640, la peça mediana fa 26 px d'amplada i la més petita, 15. Com que les peces són juntes i la mètrica exigeix IoU ≥ 0,5, un error de 2 px pesa molt més. A 1024, la mediana fa 42 px. L'entrenament va cabre en 28 minuts en una T4. No hem comparat les dues resolucions amb dos entrenaments.

**Com heu triat el llindar i la NMS?** Amb validació, per F1 màxima. NMS 0,5 i 0,6 empataven; hem triat 0,6 perquè el màxim s'hi assoleix en un tram de llindars més ample, i com a llindar el centre d'aquest tram (0,37). És un desempat que hem decidit nosaltres; les diferències entre NMS 0,5 i 0,8 són de 1 a 4 errors sobre 6.173 peces.

**Per què no una NMS de 0,3, que elimina més duplicats?** Perquè les peces reals se solapen: a val hi ha 75 parelles de peces amb IoU > 0,3. Amb NMS 0,3, la detecció d'una peça parcialment tapada s'esborra, i a la F1 màxima tenim 53 FN.

**Quins resultats té a test?** TP 7.236, FP 5, FN 1: P = 0,9993, R = 0,9999, F1 = 0,9996. És el mateix que a validació (0,9995, 0,9997 i 0,9996).

**Com emparelleu deteccions i anotacions?** Imatge per imatge, de més a menys confiança: cada detecció s'emporta l'anotació lliure amb què té més IoU, si és ≥ 0,5. Una anotació ja emparellada no en pot justificar una altra, de manera que una segona caixa sobre la mateixa peça és un duplicat (FP). Els TP, FP i FN se sumen per a totes les imatges i després es calculen P, R i F1.

**Les mètriques no són massa bones per ser certes?** Les hem comprovat de tres maneres. Les caixes coincideixen amb les anotacions sobre la foto original (IoU mediana 0,963). Si oblidem desfer la reducció, no s'emparella cap detecció. I el nostre codi reprodueix l'avaluador d'Ultralytics. Test no es va fer servir mai a Colab. El problema és fàcil per a un detector preentrenat: peces grans, fons de taula i una sola classe. Ja a l'època 1, mAP50 = 0,999.

**Quins errors fa el detector?** Gairebé només d'oclusió: peons tapats per una peça més alta (el model hi posa una caixa, però amb poca confiança) i caixes mal ajustades en files de peces solapades. A test hi ha a més un FP sobre una peça capturada.

**El detector troba les peces capturades?** Pràcticament mai. A les mostres de 40 imatges hem comptat (i confirmat tots dos) 228 capturades visibles, i cap no té una detecció per sobre del llindar. A tot val i test només n'hi ha una. Com que a train mai no tenien caixa, la xarxa ha après que són fons.

**Per què un detector d'una sola classe i no un de 12 classes?** Perquè l'enunciat demana separar la detecció («aquí hi ha una peça») de la classificació («quina peça és»). Així podem mesurar cada etapa per separat i saber d'on ve cada error: a test, el detector sol té F1 0,9996 i gairebé tots els errors del sistema són de la CNN. Un detector de 12 classes barrejaria les dues fonts d'error.

**Per què recomptes globals i no una mitjana per imatge?** Perquè les imatges tenen de 6 a 32 peces. Amb una mitjana per imatge, un error en una foto amb 6 peces pesaria més de 5 vegades més que en una de 32. Amb recomptes globals, cada peça compta igual.

**Què vol dir que l'*early stopping* l'ha aturat a l'època 29?** Que la millor aptitud de val (mAP50-95 = 0,941) es va assolir a l'època 19 i en les 10 èpoques següents no es va superar. Ens quedem amb el model de l'època 19. La conseqüència és que les 10 últimes èpoques previstes, sense *mosaic*, no s'han fet, i la taxa d'aprenentatge encara era el 45 % de la inicial. Probablement afecta sobretot l'ajust fi de les caixes, que no és el que mesurem amb IoU ≥ 0,5.

**Per què no vau fer servir Google Drive?** El muntatge fallava. Vam adaptar el notebook al disc local de Colab: el zip de dades es puja des del navegador i els resultats es descarreguen en un altre zip. El risc era perdre-ho tot si Colab es desconnectava; no va passar.

**Per què les vostres P i R no coincideixen amb les d'Ultralytics?** Sí que coincideixen si es mesuren al mateix llindar. Ultralytics prediu amb conf 0,001, però dona P i R al llindar de F1 màxima d'una corba suavitzada. Al nostre llindar de F1 màxima obtenim 0,9997 i 0,9994, davant de 0,9997 i 0,9992. L'AP@0,5 és idèntic (0,9999).

## B.6 Integració i sistema complet (etapa 5)

**Quins resultats té el sistema complet?** Amb IoU ≥ 0,5 i tipus + color correctes: validació P 0,9896, R 0,9898, F1 0,9897; test P 0,9835, R 0,9820, F1 0,9828. A test, de 130 peces no trobades, 115 són errors de classificació, 14 del filtre i 1 del detector.

**Quant millora el punt de suport respecte del centre de la caixa?** Molt. El centre de la caixa cau damunt del cos de la peça, sovint a la casella del darrere. Amb les caixes anotades de validació, el centre és de mitjana a 0,450 caselles del centre de la seva casella i provoca 447 conflictes. El punt de suport triat és a 0,143 i en provoca 9.

**D'on surt la fórmula y + h − 0,3·w?** La base és un disc que, vist de biaix, és una el·lipse. El costat de baix de la caixa toca la vora de davant de l'el·lipse; el centre del disc queda r·sin θ més amunt, amb r ≈ w/2. Hem provat f de 0 a 0,5 i hem triat amb validació la que deixa el punt més a prop del centre de les caselles: 0,30, que correspon a una elevació d'uns 37°. A f = 0,30 el biaix vertical és pràcticament zero.

**Com sabeu que el punt de suport és bo si no hi ha anotacions de caselles?** Fem servir dues propietats que ha de complir qualsevol punt bo: les peces es col·loquen al mig de les caselles, i dues peces no poden ser a la mateixa casella. Mesurem la distància al centre i els conflictes amb les caixes anotades, i ho comprovem visualment a la vista rectificada.

**Què heu comparat exactament per al filtratge?** El mateix detector, amb els mateixos pesos, la mateixa NMS (0,6), el mateix llindar (0,37) i les mateixes deteccions, sense filtre i amb filtre. Només canvia si la detecció es conserva. A validació donen exactament el mateix (F1 0,9996). A test, el filtre treu 1 FP (una peça capturada) i 14 peces en joc de 4 taulers desplaçats, i la F1 baixa de 0,9996 a 0,9987.

**Per què presenteu un filtre que empitjora el resultat a test?** Perquè la comparació és obligatòria i el resultat és el que és. A validació, el filtre no canviava res (F1 0,9996 en tots dos casos) i el vam mantenir amb una regla de desempat fixada abans de mirar test. A test elimina 1 FP però perd 14 peces en joc de 4 taulers desplaçats que l'etapa 3 no havia marcat, i la F1 del detector baixa de 0,9996 a 0,9987. No l'hem tret després de veure-ho, perquè seria ajustar el sistema amb test. La lliçó és que, amb un detector que ja ignora les capturades, el filtre només aporta risc, i la seva qualitat depèn del quadrilàter.

**Llavors, per què filtreu?** Perquè l'enunciat ho demana i perquè, si el detector deixés passar més coses de fora del tauler, el filtre seria necessari: a validació, amb un llindar de 0,001, la F1 passa de 0,9724 a 0,9871. Amb el nostre detector, que ja ignora les capturades, el filtre gairebé no té feina. A validació, filtrar amb un marge de 0,75 caselles empatava amb no filtrar; el desempat a favor de filtrar és una decisió nostra, presa abans de mirar test.

**Per què un marge de 0,75 caselles?** Amb marges més petits, a validació perdíem peces en joc de V14, que té el quadrilàter desplaçat i les peces a unes 0,66 caselles de la vora. 0,75 és el marge més petit que no en perd cap. Les deteccions de fora del tauler que sí que volem treure (peces capturades) són molt més lluny: a 4,3 caselles de mediana.

**Què feu quan el tauler està marcat com a fallada?** No el fem servir per filtrar: conservem totes les deteccions d'aquella foto, perquè el quadrilàter no és fiable. Construïm la matriu igualment, però amb un avís que la invalida. Ho hem decidit amb validació, però a validació només hi ha una imatge fallada, de manera que l'evidència és feble.

**Per què retalleu de la foto original i no de la vista rectificada?** Perquè la homografia només és correcta per als punts del pla del tauler. Les peces surten del pla i a la vista rectificada queden estirades i deformades. A més, la CNN s'ha entrenat amb retalls de la foto original; per això hem fet servir la mateixa funció de retall que a l'etapa 2.

**La CNN funciona igual amb les caixes del detector?** Gairebé. A test, sobre les mateixes 7.222 peces, fa 115 errors amb les caixes del detector i 114 amb les anotades (accuracy 0,9841 davant 0,9842). Les caixes del detector només perjudiquen quan són poc precises: amb IoU < 0,8, l'accuracy de validació baixa a 0,56, però només hi ha 9 casos.

**Per què no combineu la confiança del detector i la probabilitat del classificador?** Perquè responen preguntes diferents: si hi ha una peça, i quina peça és. Separades, sabem quina etapa dubta. La confiança del detector decideix si acceptem la detecció (llindar 0,37), i la probabilitat del classificador decideix si la casella és dubtosa (p < 0,8).

**Com resoleu dues peces a la mateixa casella?** Amb una assignació òptima de totes les peces de la foto (algorisme hongarès): cada peça a una casella diferent, minimitzant la suma de distàncies² al centre de les caselles. Sense conflictes, cada peça queda a la seva casella; amb un conflicte, es mou a una casella veïna la que té el punt més a prop de la frontera. La peça moguda queda marcada com a dubtosa.

**Per què només permeteu moure una peça a una casella veïna?** Perquè un conflicte ve d'un punt de suport que cau a prop d'una frontera, d'una caixa errònia o d'un tauler desplaçat, i en tots tres casos la casella bona és, com a molt, la del costat. Si deixéssim moure una peça a qualsevol casella, l'algorisme podria posar-la lluny per reduir el cost total, i l'error seria més difícil de veure. Si no hi ha cap veïna lliure, la peça queda sense casella i ho avisem.

**Aquesta regla de conflictes té algun problema?** Sí. No té en compte la confiança del detector: si una caixa errònia cau a la casella d'una peça real, pot fer que es mogui la peça real (T06, G078_IMG001). Seria millor que la detecció més segura conservés la casella. Ho vam veure analitzant els conflictes després d'avaluar test i, per no ajustar res després de mirar test, no ho hem canviat.

**Com heu triat el llindar de 0,8 per marcar caselles dubtoses?** Amb validació. Hem considerat la marca un detector d'errors i hem triat el llindar amb la F1 més alta. El 0,7 de l'etapa 2 venia de test i no el podíem fer servir per triar. A test, el llindar de 0,8 marca el 87 % dels errors de classe i el 2,2 % dels encerts.

**On s'equivoca més el sistema?** La CNN, amb peces negres: dama ↔ rei, i cavall, alfil i torre confosos amb peons. Sovint són les peces negres de la fila més propera a la càmera, vistes des de dalt. L'error més greu, però, és el del tauler: si el quadrilàter es desplaça, tota la matriu es desplaça, i el filtre pot eliminar una fila de peces correctes.

**Com sabeu si la matriu 8 × 8 és correcta?** Només visualment, perquè no hi ha anotacions de caselles. Com a ajuda, la comparem amb una matriu de referència construïda amb les caixes i les classes anotades i el mateix tauler. És idèntica en el 88,1 % de les imatges de validació i el 73,7 % de les de test. Aquesta comparació no veu els errors del tauler: V14 té la matriu idèntica a la de referència i, tanmateix, està desplaçada. A les mostres fixes estimem 17 de 20 (validació) i 11 de 20 (test) reconstruccions del tot correctes.

**Com es fa servir el sistema amb una foto nova?** `analitzar_tauler(ruta)` a `CODI/integracio/integrar.py`. Localitza el tauler, detecta, filtra, classifica i assigna caselles, i retorna la matriu i la figura. Triga ≈ 1,2 s per imatge en CPU, a més de la càrrega inicial dels models (uns 8 s).

**El filtre espacial té sentit amb aquest detector?** Amb el nostre detector, gairebé no: amb el llindar 0,37 només hi ha 1 FP de fora del tauler a tot val i test. Seria útil amb un llindar més baix: a validació, amb un llindar de 0,001, la F1 passa de 0,9724 sense filtre a 0,9871 amb filtre, perquè les deteccions de confiança baixa de fora del tauler són totes FP.

[[SALT]]

# Annex C. Per entendre-ho: conceptes clau

Aquests requadres expliquen amb paraules senzilles els conceptes que fem servir al llarg de l'informe. Els hem tret del text principal perquè no l'allarguin; al text, cada concepte té una referència a aquest annex. Estan ordenats per la secció on apareixen.

## C · 1. Objectiu i sistema proposat

> **Per entendre-ho · per què separem detecció i classificació.** Podríem entrenar un únic detector de 12 classes, però l'enunciat ens demana separar-ho: un detector genèric que només diu «aquí hi ha una peça» i una CNN que decideix quina peça és a partir del retall. Així podem mesurar on es produeix cada error (detecció, filtrat, classificació o casella) i entendre millor el sistema.

## C · 2. Dades i protocol

> **Per entendre-ho · el format COCO.** Un fitxer COCO JSON té tres llistes relacionades per identificadors: `images` (una entrada per foto, amb `id`, nom de fitxer i mida), `categories` (les classes) i `annotations` (una entrada per caixa, amb l'`image_id` de la foto a què pertany, el `category_id` de la classe i la caixa `bbox = [x, y, amplada, alçada]`). L'origen de coordenades és la cantonada superior esquerra de la imatge i els valors són en píxels.

> **Per entendre-ho · per què les etiquetes han d'anar de 0 a 11.** Una xarxa de classificació té una sortida per classe, i la funció de pèrdua de PyTorch (`CrossEntropyLoss`) interpreta l'etiqueta de cada exemple com la **posició** de la sortida correcta: 0 és la primera, 11 la dotzena. Si féssim servir directament els ids del JSON (1–12), necessitaríem 13 sortides i la sortida 0 no veuria mai cap exemple. Restant 1 a cada id i excloent la categoria buida, les 12 classes ocupen exactament les posicions 0–11.

> **Per entendre-ho · per què el desequilibri importa.** Un classificador que digués sempre «peó negre» ja encertaria el 26,2 % de les vegades, i un que encertés el color i digués sempre «peó», el 51,4 %. Aprendre bé els peons ja dona una accuracy alta encara que les dames es classifiquin malament. L'**accuracy** (percentatge d'encerts) queda dominada per les classes freqüents. La **macro-F1** calcula la F1 de cada classe per separat i en fa la mitjana sense ponderar, de manera que fallar totes les dames la fa baixar tant com fallar tots els peons. Per això, a l'etapa 2 mesurarem totes dues i provarem algun tractament del desequilibri (pèrdua ponderada o mostreig).

> **Per entendre-ho · relació d'aspecte i marges (padding).** La relació d'aspecte és la proporció entre l'alçada i l'amplada d'una imatge o d'una caixa. Si portem un rectangle de 124 × 200 px a 96 × 96 escalant cada eix per separat, l'eix vertical es redueix més que l'horitzontal i la peça queda més ampla i baixa del que és. L'alternativa és escalar els dos eixos pel mateix factor (el que fa cabre el costat llarg) i omplir l'espai que sobra amb un color neutre: la peça queda més petita, però amb la forma real.

> **Per entendre-ho · fuita de dades (data leakage).** Hi ha fuita de dades quan informació del conjunt de test «s'escola» a l'entrenament. El model no fa trampa conscientment, però si ha vist pràcticament la mateixa imatge durant l'entrenament, la seva nota a test ja no mesura com es comportarà amb dades noves. Separar per grups és la manera d'evitar-ho en aquest dataset.

> **Per entendre-ho · MD5 i dHash.** L'MD5 és una empremta del fitxer: si canvia un sol byte, canvia completament, de manera que només detecta còpies exactes. El dHash, en canvi, resumeix l'*aspecte* de la imatge: la reduïm a 9 × 8 píxels en gris i, per a cada píxel, anotem un 1 si és més clar que el del costat i un 0 si no. Obtenim 64 bits. Dues fotos gairebé iguals (encara que tinguin una altra compressió o mida) donen hashos amb pocs bits diferents. Aquest nombre de bits diferents és la **distància de Hamming**: 0 vol dir pràcticament iguals i ~32 vol dir sense relació.

## C · 3. Preprocessat i resolució

> **Per entendre-ho · l'orientació EXIF.** Els mòbils guarden la foto tal com la capta el sensor i hi afegeixen una etiqueta EXIF d'**orientació** que diu, per exemple, «gira-la 90° per mostrar-la». Algunes biblioteques apliquen aquest gir en llegir la imatge (OpenCV, per defecte) i d'altres no (PIL). Si les anotacions s'haguessin fet sobre la imatge girada i nosaltres la llegíssim sense girar, totes les caixes quedarien fora de lloc. En el nostre dataset no hi ha cap etiqueta EXIF, de manera que aquest risc no existeix.

> **Per entendre-ho · transformar coordenades en redimensionar.** Una caixa és només un parell de punts (cantonada superior esquerra i dimensions). Si encongim la imatge a la meitat, tots els punts s'apropen a l'origen a la meitat de distància i les dimensions es redueixen a la meitat: és una multiplicació pel factor d'escala. Si després enganxem la imatge reduïda deixant un marge de 80 px a l'esquerra, tots els punts es desplacen 80 px a la dreta: és una suma. Desfer-ho és fer les operacions inverses en ordre invers: restar el marge i dividir pel factor.

## C · 4. Mètodes

> **Per entendre-ho · INTER_AREA.** Quan reduïm una imatge, cada píxel nou correspon a diversos píxels de l'original. Els mètodes d'interpolació més simples (veí més proper, bilineal) només miren uns pocs d'aquests píxels i poden produir *aliasing*: patrons falsos o vores dentades, sobretot en detalls fins com la creu del rei. `INTER_AREA` fa la mitjana de tots els píxels de l'original que cauen dins cada píxel nou, que és el que recomana OpenCV per reduir.

> **Per entendre-ho · què és una CNN.** Una xarxa convolucional aplica a la imatge uns **filtres** petits (aquí de 3 × 3 píxels) que llisquen per tota la imatge i en cada posició calculen una suma ponderada dels píxels veïns. Els pesos dels filtres no els dissenyem nosaltres: la xarxa els **aprèn** durant l'entrenament. Com que el mateix filtre s'aplica a tot arreu, la xarxa detecta un patró (una vora, una corba, la crin d'un cavall) sigui on sigui dins el retall. Entre bloc i bloc, el *max pooling* es queda el valor màxim de cada finestra de 2 × 2: redueix la mida a la meitat i fa que les capes següents «vegin» una zona més gran de la imatge. La ReLU (posar a zero els valors negatius) és la no-linealitat que permet a la xarxa combinar els patrons en formes cada vegada més complexes.

> **Per entendre-ho · batch normalization.** Durant l'entrenament, la distribució de les sortides de cada capa canvia contínuament perquè els pesos de les capes anteriors canvien. La BatchNorm normalitza cada canal amb la mitjana i la desviació **del lot** actual i després hi aplica una escala i un desplaçament que també s'aprenen. Això fa l'entrenament més estable i permet taxes d'aprenentatge més altes. Té un detall important: durant l'entrenament fa servir les estadístiques del lot, però en avaluar fa servir unes mitjanes acumulades durant l'entrenament; per això cal posar el model en mode avaluació (`model.eval()`) abans de predir. Com que la BatchNorm ja aprèn un desplaçament, les convolucions que la precedeixen no porten biaix.

> **Per entendre-ho · la funció de pèrdua (entropia creuada).** La xarxa dona 12 puntuacions (*logits*) i la **softmax** les converteix en 12 probabilitats que sumen 1. L'entropia creuada val −log(p), on p és la probabilitat que la xarxa ha donat a la classe **correcta**: si p = 0,99, la pèrdua és 0,01; si p = 0,5, és 0,69; si p = 0,01, és 4,6. Per tant, no només penalitza equivocar-se, sinó també encertar amb poca seguretat. Entrenar és ajustar els pesos (amb l'optimitzador Adam, a partir dels gradients) per fer baixar la pèrdua mitjana de train.

> **Per entendre-ho · la macro-F1.** Per a cada classe, la **precisió** és la fracció de les prediccions d'aquesta classe que són correctes i el **recall**, la fracció dels exemples d'aquesta classe que la xarxa troba. La **F1** combina totes dues (és la seva mitjana harmònica): només és alta si totes dues ho són. La **macro-F1** és la mitjana de les 12 F1 **sense ponderar per la freqüència**: fallar la meitat de les dames blanques (130 retalls a validació) la fa baixar tant com fallar la meitat dels peons blancs (1.674). Per això triem el checkpoint per macro-F1 i no per accuracy, que en un dataset on els peons són el 51 % podria millorar encara que empitjoressin les classes petites.

> **Per entendre-ho · taxa d'aprenentatge decreixent (cosinus).** La taxa d'aprenentatge és la mida de cada pas que fa l'optimitzador. Si es manté gran fins al final, els pesos continuen saltant d'una època a l'altra i el resultat depèn de l'època exacta en què parem. Amb el decreixement en cosinus, la taxa val 10⁻³ · ½ · (1 + cos(π t / T)), on t és el lot actual i T el total de lots: comença a 10⁻³, baixa a poc a poc i a les últimes èpoques és tan petita que els pesos gairebé no es mouen. Així el model final és estable i no cal triar cap època amb validació.

> **Per entendre-ho · llavors, soroll d'entrenament i comparació aparellada.** La llavor fixa els pesos inicials i l'ordre en què la xarxa veu els lots. Dues llavors diferents donen dos models una mica diferents amb la mateixa configuració: aquesta diferència és el **soroll d'entrenament**, i cap diferència entre configuracions més petita que ell és fiable. En una **comparació aparellada**, comparem dues configuracions amb la **mateixa llavor**: comencen amb els mateixos pesos i veuen els lots en el mateix ordre, de manera que la diferència és deguda al canvi i no a l'atzar. Si el canvi és bo, ho ha de ser amb totes les llavors.

> **Per entendre-ho · augmentació de dades.** Consisteix a mostrar a la xarxa, a cada època, versions lleugerament modificades dels retalls de train (en mirall, una mica desplaçats o ampliats, més clars o més foscos). La xarxa veu més varietat i no pot memoritzar cada exemple, cosa que redueix el sobreajust. Les transformacions han de conservar la classe: una peça en mirall continua sent la mateixa peça, però no l'hem girada cap per avall (no passa mai a les fotos) ni li hem canviat el to (el color forma part de la classe). L'augmentació només s'aplica a train; validació i test es veuen sempre sense modificar. L'**esborrat aleatori** (*random erasing*) tapa un rectangle petit del retall amb gris, com quan una peça veïna en tapa una part.

> **Per entendre-ho · pèrdua ponderada.** Amb l'entropia creuada normal, cada retall pesa igual, i com que la meitat dels retalls són peons, la xarxa «s'esforça» sobretot a encertar peons. Amb la pèrdua ponderada multipliquem la pèrdua de cada retall per un pes que depèn de la seva classe, N / (12 · n_c), on n_c és el nombre de retalls de la classe a train: la dama negra (774 retalls) pesa 3,20 i el peó negre (7.804), 0,32. Així, totes les classes contribueixen igual a la pèrdua total.

> **Per entendre-ho · mostreig estratificat.** Si triéssim 20 imatges completament a l'atzar, per mala sort podríem acabar amb gairebé totes d'un sol grup o de densitats semblants. En el mostreig estratificat dividim primer la població en estrats (aquí, grup i franja de nombre de peces) i triem dins de cada estrat. La mostra continua sent aleatòria dins de cada estrat, però cobreix per construcció totes les situacions que ens interessen.

> **Per entendre-ho · histograma i retroprojecció.** L'histograma d'una imatge compta quants píxels hi ha de cada valor (de 0 a 255 en gris, o per a cada combinació de to i saturació en color). Perd tota la informació de posició: si barregem els píxels d'una foto a l'atzar, l'histograma no canvia. La **retroprojecció** fa el camí invers: a partir de l'histograma d'una regió de referència, dona a cada píxel de la imatge un valor proporcional a com de freqüent és el seu color en aquella regió. El resultat és un mapa de «semblança de color», no una forma.

> **Per entendre-ho · el detector de Canny i el suavitzat.** Una vora és un lloc on la intensitat canvia bruscament, és a dir, on el **gradient** és gran. Canny calcula el gradient, es queda només amb els màxims locals en la direcció del gradient (vores d'un píxel de gruix) i aplica una **histèresi** amb dos llindars: un píxel amb gradient per sobre del llindar alt és vora, i un d'intermedi només ho és si està connectat a una vora forta. El gradient amplifica el soroll i les textures fines, i per això abans suavitzem la imatge amb un filtre gaussià: és un filtre passa-baixos que fa una mitjana ponderada dels veïns, tant més ampla com més gran és σ.

> **Per entendre-ho · la transformada de Hough.** Una recta es pot escriure com `x·cos θ + y·sin θ = ρ`, on θ és l'angle de la seva normal i ρ la distància a l'origen. Per cada punt de vora hi passen infinites rectes, totes les (ρ, θ) que compleixen l'equació. Hough fa una taula (l'**acumulador**) amb una casella per a cada (ρ, θ) i cada punt de vora hi suma un **vot** a totes les rectes que hi passen. Les caselles amb molts vots són rectes amb molts punts de vora alineats, encara que estiguin interrompudes (per exemple, per una peça). La **supressió de no-màxims** evita quedar-nos amb moltes caselles veïnes que representen la mateixa recta.

> **Per entendre-ho · perspectiva i punt de fuga.** Les vores de les columnes del tauler són paral·leles al món real, però a la foto no: convergeixen cap a un punt, el **punt de fuga**, com les vies del tren. Per això les línies d'una mateixa família tenen angles diferents, i les caselles llunyanes es veuen més petites que les properes. Una homografia és precisament la transformació que desfà aquest efecte en un pla.

> **Per entendre-ho · la homografia.** Una homografia és la transformació que relaciona dues vistes d'un mateix pla. Porta cada punt (x, y) a `u = (a·x + b·y + c) / (g·x + h·y + 1)` i `v = (d·x + e·y + f) / (g·x + h·y + 1)`. Té 8 paràmetres (a–h) i cada correspondència de punts dona 2 equacions, de manera que 4 punts (les 4 cantonades del tauler i les 4 d'un quadrat) la determinen. Només és exacta per als punts del pla: per això, a la vista rectificada, les caselles queden quadrades però les peces, que sobresurten del pla, apareixen estirades.

> **Per entendre-ho · perfil de projecció.** Un perfil de projecció resumeix una imatge en una corba: per a cada columna (o fila), sumem un valor de tots els seus píxels. Si sumem la intensitat del gradient horitzontal, les columnes on hi ha una vora vertical llarga donen un pic. En una vista rectificada del tauler, les 9 vores verticals de la quadrícula donen 9 pics equiespaiats; a la foto original, la perspectiva fa que les vores no siguin verticals ni equiespaiades i els pics es desdibuixen.

> **Per entendre-ho · transformada de Fourier i periodicitat.** La transformada de Fourier descompon un senyal en una suma de sinusoides de diferents freqüències; el **mòdul** de cada component diu quanta energia té el senyal a aquella freqüència. Un senyal que es repeteix cada 64 px en una amplada de 512 té 8 repeticions, i per això té pics a 8 cicles per amplada i als múltiples (16, 24…), els **harmònics**, perquè els pics del perfil són estrets. Abans de calcular-la multipliquem el perfil per una **finestra de Hann**, que el porta suaument a zero als extrems i evita que el tall del senyal aparegui com a energia falsa a totes les freqüències. El mòdul no depèn de la **fase**, és a dir, de on comença el patró: dos perfils iguals però desplaçats tenen el mateix mòdul.

> **Per entendre-ho · correlació amb un patró (ajust de plantilla).** El coeficient de correlació de Pearson entre dues imatges del mateix tamany mesura si els seus píxels pugen i baixen junts: resta a cada imatge la seva mitjana, multiplica els píxels un a un, suma i divideix per les dues desviacions. Val 1 si una és una versió més clara o més contrastada de l'altra, −1 si és la inversa i 0 si no hi tenen relació. Comparar una imatge amb una **plantilla** ideal així s'anomena ajust de plantilla (*template matching*). No depèn de la il·luminació (resta la mitjana) ni del contrast (divideix per la desviació), només de la forma del patró, i a diferència de la periodicitat **sí que depèn de la fase**: un damer desplaçat mitja casella dona correlació 0.

> **Per entendre-ho · *fine-tuning* (ajust fi) d'un detector preentrenat.** Un detector com YOLO té una **columna vertebral** que extreu característiques de la imatge (vores, textures, formes), un **coll** que les combina a diverses escales i un **cap** que, per a cada posició d'una graella, prediu una caixa i una confiança. Les primeres capes aprenen coses que serveixen per a qualsevol foto. Per això no comencem de zero: partim dels pesos apresos amb COCO (més de 100.000 imatges) i continuem l'entrenament amb les nostres fotos, de manera que la xarxa només ha d'aprendre què és una «peça» en el nostre context. Amb 1.471 imatges de train, entrenar un detector des de zero seria molt més difícil. A diferència de l'etapa 2, aquí l'enunciat permet els pesos preentrenats, sempre que se n'indiqui la procedència i no s'hagin entrenat amb aquest mateix dataset.

> **Per entendre-ho · mosaic.** En comptes de mostrar a la xarxa una foto sencera, se'n tallen quatre i s'enganxen en una graella de 2 × 2 amb un punt de tall a l'atzar. A cada iteració la xarxa veu més peces, a mides diferents i amb fons barrejats. Com que aquestes imatges no s'assemblen a les fotos reals (hi ha costures, taulers tallats), Ultralytics apaga el mosaic a les darreres èpoques (`close_mosaic`) perquè el model s'ajusti a fotos normals.

> **Per entendre-ho · *early stopping* (parada anticipada) i aptitud.** Després de cada època, Ultralytics avalua el model a validació i en calcula una **aptitud** (aquí, el mAP50-95). Desa el model de millor aptitud (`best.pt`) i, si en 10 èpoques seguides (`patience`) no l'ha superada, s'atura. Així no gastem temps de GPU en èpoques que no milloren i ens quedem el millor model segons validació, no segons train. Té dos inconvenients que hem vist aquí: la decisió depèn d'una mètrica sorollosa (un pic a l'època 19 pot ser en part sort), i en aturar-se es perden les fases que havien de venir al final del calendari (la baixada de la taxa d'aprenentatge i les èpoques sense mosaic). Com que la decisió es pren amb validació, el resultat de validació de `best.pt` és lleugerament optimista; el número honest és el de test.

> **Per entendre-ho · NMS (supressió de no-màxims).** Un detector com YOLO no dona una caixa per peça sinó moltes de solapades: cada posició de la graella que veu la peça en proposa una. La NMS les ordena per confiança, es queda la millor i **elimina les que s'hi solapen amb una IoU més gran que un llindar**; després repeteix amb la següent que queda. Un llindar baix elimina més caixes: menys duplicats, però si dues peces reals estan molt juntes, també pot eliminar la caixa correcta de la segona. Un llindar alt conserva les peces juntes, però deixa passar més duplicats. És la mateixa idea que vam fer servir amb les rectes de Hough a l'etapa 3.

> **Per entendre-ho · IoU (intersecció sobre unió).** Per decidir si una caixa predita «encerta» una peça comparem les dues caixes: dividim l'àrea que comparteixen (intersecció) per l'àrea que ocupen entre totes dues (unió). Val 1 si coincideixen exactament i 0 si no es toquen. Amb el llindar de 0,5, una caixa de la mateixa mida que la real, desplaçada en una sola direcció, ha d'estar desplaçada menys d'un terç del seu costat. És una mesura relativa: un mateix error en píxels baixa molt més la IoU d'una caixa petita que la d'una de gran.

> **Per entendre-ho · precisió, recall i F1 en detecció.** La **precisió** (P) és la fracció de deteccions que corresponen a una peça real: TP / (TP + FP). El **recall** (R) és la fracció de peces reals que hem trobat: TP / (TP + FN). Totes dues depenen del **llindar de confiança**: si el pugem, acceptem menys deteccions, la precisió sol pujar i el recall, baixar. La **F1** = 2PR / (P + R) és la seva mitjana harmònica, i només és alta si totes dues ho són. A diferència de la classificació, aquí no hi ha «veritables negatius»: el fons no es pot comptar.

> **Per entendre-ho · emparellament u a u per ordre de confiança.** Per comptar encerts cal decidir quina detecció correspon a cada peça. Si una peça pogués justificar totes les caixes que s'hi solapen, un detector que repetís cada caixa tres vegades tindria la mateixa precisió que un de net. Per això cada peça s'aparella com a molt amb una detecció i la detecció més segura tria primer; les altres caixes sobre la mateixa peça són **duplicats** i compten com a FP. Una conseqüència pràctica: el destí d'una detecció només depèn de les que tenen més confiança, de manera que aplicar un llindar és quedar-se amb el principi de la llista ordenada. Emparellem una sola vegada i obtenim P, R i F1 a tots els llindars (ho hem comprovat numèricament, `NOTEBOOKS/04_deteccio_peces.ipynb` §3.1).

> **Per entendre-ho · el punt de suport.** Imaginem un got vist de biaix: la boca és una el·lipse, i el punt més baix de l'el·lipse és la vora de davant, no el centre. Amb la base d'una peça passa el mateix. Si la base té radi r i la càmera mira el tauler amb una elevació θ, el centre de la base queda r·sin θ per sobre del costat de baix de la caixa. Com que la base és la part més ampla de la peça, r ≈ w/2, i el desplaçament és f·w amb f = sin θ / 2. Amb una elevació d'uns 37°, f ≈ 0,30. Portant aquest punt a la vista rectificada amb la homografia, cau al mig de la casella on hi ha la peça. Amb el centre de la caixa, en canvi, cauria sobre el cos inclinat de la peça, sovint a la casella del darrere.

> **Per entendre-ho · filtratge espacial.** És un filtre que no mira la imatge: només mira *on* és cada detecció respecte del tauler. Hi ha dues raons per les quals pot fallar. Si el quadrilàter és correcte, una peça de la vora pot tenir el punt de suport just fora de la quadrícula; per això hi afegim un marge. Si el quadrilàter està desplaçat, una fila sencera de peces en joc pot quedar «fora», i el filtre la treu. Per tant, la qualitat del filtre depèn de la de l'etapa 3. L'enunciat demana comparar el **mateix detector** (mateixos pesos, mateixa NMS, mateix llindar) sense filtre i amb filtre, perquè l'única diferència entre les dues mesures sigui el filtre.

> **Per entendre-ho · l'assignació òptima (algorisme hongarès).** Tenim N peces i 64 caselles, i volem que cada peça vagi a una casella diferent amb el mínim «cost» total; aquí el cost és la distància² de cada punt de suport al centre de la casella. Provar totes les combinacions seria impossible, però l'algorisme hongarès troba la solució òptima de manera eficient. Si no hi ha conflictes, posa cada peça a la seva casella; si n'hi ha, decideix quina peça del conflicte es mou, mirant totes les peces alhora. Té un punt feble que hem vist a les dades: no sap quina detecció és més fiable. Si una caixa errònia del detector cau a la casella d'una peça real, pot fer que sigui la peça real la que es mogui (secció 6.4).

## C · 5. Experiments i resultats

> **Per entendre-ho · llegir unes corbes d'aprenentatge.** Si la pèrdua de train no baixa, el model no té prou capacitat o l'entrenament està mal configurat (**subajust**). Si la de train baixa però la de validació s'estanca o puja, el model està memoritzant particularitats de train (**sobreajust**). La distància entre les dues corbes mesura com generalitza. La **parada anticipada** atura l'entrenament quan la mètrica de validació fa unes quantes èpoques que no millora, i ens quedem amb el model de la millor època.

> **Per entendre-ho · la matriu de confusió.** És una taula amb una fila per a cada classe real i una columna per a cada classe predita: la casella (i, j) compta quantes peces de la classe i la xarxa ha classificat com a j. Els encerts són a la diagonal. Si **normalitzem per files** (dividim cada fila pel seu total), cada fila suma 100 % i la diagonal és el **recall** de cada classe; les caselles de fora de la diagonal diuen amb quina classe es confon. Normalitzar és important amb classes desequilibrades: sense fer-ho, les files dels peons tindrien números molt més grans i amagarien els errors de les dames.

> **Per entendre-ho · per què un resultat negatiu també és un resultat.** Que l'augmentació o la pèrdua ponderada no millorin no vol dir que l'experiment hagi fallat: ens diu on **no** és el límit del classificador. Si el problema fos el sobreajust, l'augmentació hauria ajudat; si fos el desequilibri, ho hauria fet la pèrdua ponderada. Com que no ho fan, i els errors són de forma (secció 6.1), sabem que per millorar caldria atacar les oclusions i les vistes difícils, no afegir més regularització.

## C · 6. Anàlisi d'errors

> **Per entendre-ho · la confiança d'una predicció.** La softmax dona una probabilitat per a cada classe, i la de la classe predita és la **confiança** del model en la seva resposta. Un model ben calibrat té poca confiança quan s'equivoca. No és una garantia (hi ha errors amb probabilitat 0,9 o més, sobretot quan una altra peça domina el retall), però permet ordenar les prediccions de més a menys fiables.

> **Per entendre-ho · propagació d'errors en un sistema per etapes.** Cada etapa rep la sortida de l'anterior i hi afegeix els seus errors, però també n'hereta els de les etapes anteriors. Si el detector no troba una peça, la CNN no la pot classificar. Si el quadrilàter està desplaçat, el filtre pot treure peces correctes i les caselles es desplacen totes. En canvi, un error de la CNN no afecta les etapes anteriors. Per això mesurem cada etapa per separat (el detector sol, la CNN sobre deteccions emparellades) i després el sistema sencer: la diferència entre totes dues mesures diu quant hi afegeix cada pas. Una peça ben trobada però mal classificada compta dues vegades al sistema, com a FP (la peça que diem no hi és) i com a FN (la que hi és no l'hem trobada). Per això P i R baixen gairebé el mateix.

[[SALT]]

# Annex D. Seguiment del projecte

Aquest annex conserva el seguiment del projecte per fases i el guió que vam preparar per a la revisió intermèdia (sense entrega). No forma part de l'avaluació final, però documenta com han evolucionat les decisions.

## Estat del projecte

| Fase | Etapa | Estat | Notebook |
|---|---|---|---|
| 0 | Entorn i verificació del dataset | Fet: entorn `.venv` (Python 3.12, PyTorch CPU) i dataset verificats | — |
| 1 | Preparació de dades | Fet: mapatge d'etiquetes, exploració, exemples, particions i verificació de coordenades | 01 |
| 2 | Classificació (CNN) | Fet: retalls, CNN base, protocol estable (taxa en cosinus), 5 modificacions comparades amb 2 llavors, 64 px, test (macro-F1 0,9751), anàlisi d'errors i classificador final desat | 02 |
| R | Revisió intermèdia | Fet: guia per a la revisió (secció següent), notebooks 01 i 02 reexecutats sense errors | — |
| 3 | Localització del tauler | Fet: configuració inicial (Hough + regularitat 1D) i variant (tria per semblança amb un damer), perfils i Fourier, valoració visual de 20 imatges de validació (inicial 4 / 7 / 9, variant 19 / 0 / 1 correctes / parcials / incorrectes) i de 20 de test amb la variant (18 / 1 / 1); cantonades de totes les imatges de validació i test desades per a l'etapa 5. Valoració visual confirmada per tots dos | 03 |
| 4 | Detecció de peces | Fet: YOLO11s preentrenat a COCO ajustat a Colab (1024 px, aturat a l'època 29, millor 19); NMS 0,6 i llindar 0,37 triats a validació; test P 0,9993, R 0,9999, F1 0,9996; el detector ignora les peces capturades; deteccions desades per a l'etapa 5. Recompte visual de capturades confirmat per tots dos | 04 |
| 5 | Integració i 8 × 8 | Fet: punt de suport f = 0,30 i filtre (marge 0,75 caselles, taulers fallats sense filtrar) triats a validació; mateix detector sense filtre i amb filtre (test F1 0,9996 → 0,9987); CNN sobre deteccions (test macro-F1 0,9733); sistema complet amb classe (test P 0,9835, R 0,9820, F1 0,9828); caselles amb assignació òptima i marques de dubte; `analitzar_tauler`. Reconstrucció 8 × 8 valorada només visualment | 05 |
| 6 | Informe final i oral | Fet: informe de 8 seccions amb la taula de comparacions obligatòries, coherència de xifres revisada, requadres a l'annex C, preguntes de l'annex B reordenades per etapes i guia per a l'oral (`INFORME/guia_oral.md`); els 5 notebooks reexecutats | — |

## Guia per a la revisió intermèdia

La revisió intermèdia no té entrega: hi portem els notebooks i els resultats i els comentem amb el professor. L'enunciat demana parlar de quatre coses: la **partició per grups**, les distribucions i la verificació de coordenades; la **primera CNN**, amb les corbes i alguns errors; l'**estat de la localització** del tauler; i les **decisions de resolució**, les dificultats i el **pla per acabar**. Aquesta secció és el nostre guió. Tots dos hem de poder explicar qualsevol punt, no només el que hàgim programat cadascú.

### Què ensenyarem i en quin ordre

| # | Què | On | Missatge principal |
|---|---|---|---|
| 1 | Partició per grups | `01_preparacio_dades.ipynb` §5.2–5.4 i figura de peces per grup | 14 / 3 / 3 grups; el grup és la unitat perquè les fotos d'una sessió són gairebé iguals; comprovacions superades |
| 2 | Distribucions | `01_preparacio_dades.ipynb` §3.1–3.4 | Desequilibri 10:1 (peons / dames); caixes petites respecte a la foto però grans en píxels; test més dens |
| 3 | Verificació de coordenades | `01_preparacio_dades.ipynb` §6.1–6.4 | Mides reals comprovades (3.024 i 3.072 px), anada i tornada amb error de 10⁻¹³ px i comprovació visual |
| 4 | Retalls: marge i mida | `02_classificacio_peces.ipynb` §1.3–1.4 | Retalls de l'original, marge del 10 %, quadrat amb gris; 64 o 96 px |
| 5 | CNN base i corbes | `02_classificacio_peces.ipynb` §2.2–2.4 i §3.1 | 4 blocs, 99.228 paràmetres, des de zero; aprèn bé train però la validació oscil·la |
| 6 | Errors a validació | `02_classificacio_peces.ipynb` §3.2–3.4 | Macro-F1 0,9762; 93 de 96 errors són de tipus, cap només de color; peces veïnes dins el retall |
| 7 | 64 davant 96 px | `02_classificacio_peces.ipynb` §3.5 | 64 px no és pitjor i és 2,4 vegades més ràpid, però la diferència és més petita que l'oscil·lació |
| 8 | Localització (preliminar) | `03_localitzacio_tauler.ipynb` §1, §3.1, §3.3, §3.4 i §3.5 | Mostra fixada abans d'ajustar; Hough troba la quadrícula; el criteri de regularitat funciona en casos nets i falla pel marc, les peces i el fons |
| 9 | Pla per acabar | Aquesta secció | 2B, 3, 4 a Colab, 5 i 6 |

### Decisions que hem de saber defensar

- **Partició per grups i per ordre del codi.** Les ≈ 100 fotos d'un grup són d'una mateixa sessió (mateix tauler, llum i càmera, posicions semblants). Repartir-les a l'atzar posaria fotos gairebé idèntiques a train i a test. Hem assignat els grups per ordre del codi (simple i determinista) i hem comprovat que les 12 classes són a totes les particions i que no hi ha duplicats (noms, MD5, dHash). L'única diferència que hem trobat és que test és més dens (secció 2.4).
- **96 px davant 64 px.** Amb la mateixa configuració, 64 px dona una macro-F1 de validació de 0,9835 davant 0,9762 i és 2,4 vegades més ràpid (66 s per època davant 156 s). Però la diferència (0,007) és més petita que l'oscil·lació entre èpoques, de manera que **no diem que 64 px sigui millor**, sinó que no és pitjor i és molt més barat. La decisió final es prendrà a la fase 2B amb validació (secció 5.1). *Decisió presa a la 2B: 64 px (secció 5.2).*
- **Marge del 10 %.** Protegeix contra caixes del detector una mica justes (etapa 5) amb poc cost: la fracció del retall coberta per altres caixes passa de 0,144 a 0,160 i la peça encara ocupa 80 dels 96 px. És una decisió de preprocessament presa amb train i inspecció visual, no ajustada amb validació (secció 4.1).
- **Configuració base de la CNN.** Una xarxa petita (99.228 paràmetres) perquè entrenem a CPU i la fase 2B necessita diverses comparacions: la versió amb el doble de filtres triga 2,4 vegades més per lot. És deliberadament simple (Adam 10⁻³, lot de 128, sense augmentació ni pesos de classe) perquè serveixi de **referència** per a les modificacions. El checkpoint es tria per macro-F1 de validació perquè l'accuracy està dominada pels peons (secció 4.1).
- **Localització a 640 px i mostra fixada abans d'ajustar.** A 640 px les línies del tauler encara fan centenars de píxels i tot va molt més ràpid; les cantonades es porten a l'original amb la `Transformacio` registrada. Hem fixat la mostra de 20 imatges de validació abans de provar cap mètode, per no triar sense voler les imatges que surten bé (secció 4.2).

### Dificultats

- **Oscil·lació de la corba de validació.** La macro-F1 de validació a 96 px passa de 0,962 (època 10) a 0,855 (època 11) i torna a 0,961 (època 12). Probablement es deu a la taxa d'aprenentatge constant i al fet que la validació són només 3 sessions. **Conseqüència sobre la selecció del model**: triar l'època amb la millor macro-F1 de validació és triar un pic, i aquest valor és optimista; a més, cap diferència entre configuracions més petita que l'oscil·lació és concloent. Què farem a la fase 2B: (1) provar una taxa d'aprenentatge decreixent, que hauria de reduir l'oscil·lació, com a modificació controlada; (2) si les diferències són petites, repetir les configuracions candidates amb 2–3 llavors (a 64 px una època triga 66 s, cosa que ho fa viable); (3) informar, a més del millor checkpoint, la mitjana de les últimes èpoques; (4) deixar que el test, que no hem tocat, doni l'estimació honesta.
- **Solapament de peces veïnes en els retalls.** Per la perspectiva, fins i tot sense marge el 43,6 % dels retalls tenen més d'un 10 % de superfície coberta per altres caixes. És la primera causa d'error (p. ex. 18 peons blancs classificats com a cavall blanc perquè el retall està dominat per una peça més gran). A l'etapa 5 passarà el mateix amb les caixes del detector.
- **Desequilibri de classes.** Ràtio 10 entre la classe més freqüent i la menys freqüent. Mesurem la macro-F1 i, a la 2B, provarem una pèrdua ponderada. En la configuració base, però, les dames (classes minoritàries) no són les pitjors: ho són els cavalls i l'alfil negre.
- **Test més dens.** Test té 23,8 peces per imatge (20,4 a validació) i el 21,4 % de les seves imatges tenen les 32 peces (10,9 % a validació). Hi haurà més oclusions i esperem resultats una mica pitjors a test que a validació. No és motiu per canviar la partició, però ho tindrem en compte en interpretar els resultats.
- **Localització del tauler.** El marc (doble línia i vora del paper) són línies més fortes que la vora real de la quadrícula, les peces tapen les vores, i la taula i la moqueta aporten línies rectes en les mateixes direccions. El primer intent funciona en casos nets i falla en taulers plens o quan les línies del fons encaixen en una sèrie regular (secció 4.2).

### Pla per acabar

1. **Fase 2B (classificació)** — *feta després de la revisió; vegeu les seccions 5.2, 5.3 i 6.1.* Una modificació justificada amb comparació controlada (augmentació, pèrdua ponderada o taxa d'aprenentatge decreixent) decidida amb macro-F1 de validació; elecció de 64 o 96 px; avaluació final a test (accuracy, macro-F1, matriu de confusió) i anàlisi d'errors de tipus i de color; desar el model i el preprocessament.
2. **Fase 3 (localització)** — *feta després de la revisió; vegeu les seccions 4.2, 5.4, 5.5 i 6.2.* Configuració inicial i una variant (color o regularitat 2D), perfils de projecció i Fourier abans i després de rectificar, i valoració visual correcte / parcial / incorrecte de les 20 imatges de validació fixades i de 20 de test.
3. **Fase 4 (detecció, a Google Colab).** Detector d'una classe «peça» amb pesos preentrenats (no entrenats amb aquest dataset), exportant les dades amb el mateix manifest; llindar de confiança i NMS triats amb validació; P, R i F1 amb IoU ≥ 0,5 i aparellament un a un amb codi propi.
4. **Fase 5 (integració)** — *feta; vegeu les seccions 4.4, 5.8, 5.9 i 6.4.* Punt de suport de cada detecció i filtrat pel quadrilàter (el mateix detector abans i després), retalls de l'original i classificació amb la CNN, assignació a caselles amb la homografia i matriu 8 × 8; avaluació del sistema complet.
5. **Fase 6 (informe final i oral).** Completar les vuit seccions, revisar la coherència de les xifres i preparar les preguntes de l'annex B.

