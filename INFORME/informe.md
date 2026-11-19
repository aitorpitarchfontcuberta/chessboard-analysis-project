---
titol: Anàlisi automàtica d'un tauler d'escacs
subtitol: Informe del projecte
assignatura: Processament d'Imatge i Vídeo (PIV) · Image and Video Processing Group, TSC
autors: Aitor Pitarch i Miquel Navarro
centre: ETSETB · Universitat Politècnica de Catalunya
curs: Curs 2026-2027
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
- Les seccions pendents porten l'etiqueta [Pendent · Fase N]. En acabar cada fase: omplir-les, actualitzar la taula
  «Estat del projecte» i afegir preguntes a l'annex B.
-->

# Com llegir aquest informe

Aquest document recull, a mesura que avancem, **què hem fet, per què ho hem fet així i què n'hem après** en el projecte d'anàlisi automàtica d'un tauler d'escacs. L'hem escrit amb dos objectius: que serveixi de base per a l'informe final i que ens ajudi a entendre (i saber explicar) cada decisió de cara a la revisió intermèdia i a la prova oral.

El treball pràctic es fa en uns notebooks de Jupyter, un per etapa, que contenen el codi executat, les sortides i les figures. Aquest informe no repeteix el codi: n'explica el raonament i remet a la secció concreta del notebook on es pot veure cada resultat.

| Notebook | Contingut |
|---|---|
| `NOTEBOOKS/01_preparacio_dades.ipynb` | Etapa 1: lectura del dataset, mapatge d'etiquetes, exploració, particions i verificació de coordenades |
| `NOTEBOOKS/02_classificacio_peces.ipynb` | Etapa 2: CNN de classificació de peces |
| `NOTEBOOKS/03_localitzacio_tauler.ipynb` | Etapa 3: localització i rectificació del tauler (pendent) |
| `NOTEBOOKS/04_deteccio_peces.ipynb` | Etapa 4: detector de peces (pendent) |
| `NOTEBOOKS/05_integracio.ipynb` | Etapa 5: integració i matriu 8 × 8 (pendent) |

El codi reutilitzable que criden els notebooks és a la carpeta `CODI/` (un subpaquet per etapa) i els resultats que es conserven (partició, figures, models) són a `RESULTATS/`.

> **Per entendre-ho · els requadres com aquest.** Al llarg de l'informe, els requadres blaus expliquen els conceptes que fem servir (fuita de dades, homografia, IoU…) amb paraules senzilles. A l'informe final els podrem resumir o treure; ara ens serveixen per estudiar.

## Estat del projecte

| Fase | Etapa | Estat | Notebook |
|---|---|---|---|
| 0 | Entorn i verificació del dataset | Fet: entorn `.venv` (Python 3.12, PyTorch CPU) i dataset verificats | — |
| 1 | Preparació de dades | Fet: mapatge d'etiquetes, exploració, exemples, particions i verificació de coordenades | 01 |
| 2 | Classificació (CNN) | En curs: fase 2A feta (retalls, CNN base a 96 i 64 px, corbes, primers errors a validació); falta la fase 2B (modificació, resolució final i test) | 02 |
| 3 | Localització del tauler | Pendent | 03 |
| 4 | Detecció de peces | Pendent | 04 |
| 5 | Integració i 8 × 8 | Pendent | 05 |

[[SALT]]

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

> **Per entendre-ho · per què separem detecció i classificació.** Podríem entrenar un únic detector de 12 classes, però l'enunciat ens demana separar-ho: un detector genèric que només diu «aquí hi ha una peça» i una CNN que decideix quina peça és a partir del retall. Així podem mesurar on es produeix cada error (detecció, filtrat, classificació o casella) i entendre millor el sistema.

[Pendent · Fase 5: esquema gràfic del sistema complet amb les connexions entre etapes.]

[[SALT]]

# 2. Dades i protocol

## 2.1 El dataset

Fem servir la **versió 2** del dataset *New Dataset* de Roboflow Universe (`test-t6dds/new-dataset-lv9sg`), descarregat en format **COCO JSON**. El dataset es distribueix amb llicència **CC BY 4.0**, que ens obliga a citar-ne la font (vegeu la secció 8).

Les xifres principals, comprovades a `NOTEBOOKS/01_preparacio_dades.ipynb` §1, són:

- **2.077 imatges** i **43.142 caixes** anotades, totes dins una única carpeta `train/`.
- **13 categories** al JSON, de les quals la `0 · Chess-Pieces` és una supercategoria genèrica de Roboflow **sense cap anotació**. Per tant, treballem amb **12 classes efectives**: 6 tipus de peça × 2 colors.
- Imatges quadrades de gran resolució: 1.447 de 3.024 × 3.024 píxels i 630 de 3.072 × 3.072 píxels.
- Cada fitxer porta el prefix d'un **grup** (`G000`, `G006`…); hi ha 20 grups d'unes 100 imatges cadascun.

> **Per entendre-ho · el format COCO.** Un fitxer COCO JSON té tres llistes relacionades per identificadors: `images` (una entrada per foto, amb `id`, nom de fitxer i mida), `categories` (les classes) i `annotations` (una entrada per caixa, amb l'`image_id` de la foto a què pertany, el `category_id` de la classe i la caixa `bbox = [x, y, amplada, alçada]`). L'origen de coordenades és la cantonada superior esquerra de la imatge i els valors són en píxels.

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

> **Per entendre-ho · per què les etiquetes han d'anar de 0 a 11.** Una xarxa de classificació té una sortida per classe, i la funció de pèrdua de PyTorch (`CrossEntropyLoss`) interpreta l'etiqueta de cada exemple com la **posició** de la sortida correcta: 0 és la primera, 11 la dotzena. Si féssim servir directament els ids del JSON (1–12), necessitaríem 13 sortides i la sortida 0 no veuria mai cap exemple. Restant 1 a cada id i excloent la categoria buida, les 12 classes ocupen exactament les posicions 0–11.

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

> **Per entendre-ho · per què el desequilibri importa.** Un classificador que digués sempre «peó negre» ja encertaria el 26,2 % de les vegades, i un que encertés el color i digués sempre «peó», el 51,4 %. Aprendre bé els peons ja dona una accuracy alta encara que les dames es classifiquin malament. L'**accuracy** (percentatge d'encerts) queda dominada per les classes freqüents. La **macro-F1** calcula la F1 de cada classe per separat i en fa la mitjana sense ponderar, de manera que fallar totes les dames la fa baixar tant com fallar tots els peons. Per això, a l'etapa 2 mesurarem totes dues i provarem algun tractament del desequilibri (pèrdua ponderada o mostreig).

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

> **Per entendre-ho · relació d'aspecte i marges (padding).** La relació d'aspecte és la proporció entre l'alçada i l'amplada d'una imatge o d'una caixa. Si portem un rectangle de 124 × 200 px a 96 × 96 escalant cada eix per separat, l'eix vertical es redueix més que l'horitzontal i la peça queda més ampla i baixa del que és. L'alternativa és escalar els dos eixos pel mateix factor (el que fa cabre el costat llarg) i omplir l'espai que sobra amb un color neutre: la peça queda més petita, però amb la forma real.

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

> **Per entendre-ho · fuita de dades (data leakage).** Hi ha fuita de dades quan informació del conjunt de test «s'escola» a l'entrenament. El model no fa trampa conscientment, però si ha vist pràcticament la mateixa imatge durant l'entrenament, la seva nota a test ja no mesura com es comportarà amb dades noves. Separar per grups és la manera d'evitar-ho en aquest dataset.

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

> **Per entendre-ho · MD5 i dHash.** L'MD5 és una empremta del fitxer: si canvia un sol byte, canvia completament, de manera que només detecta còpies exactes. El dHash, en canvi, resumeix l'*aspecte* de la imatge: la reduïm a 9 × 8 píxels en gris i, per a cada píxel, anotem un 1 si és més clar que el del costat i un 0 si no. Obtenim 64 bits. Dues fotos gairebé iguals (encara que tinguin una altra compressió o mida) donen hashos amb pocs bits diferents. Aquest nombre de bits diferents és la **distància de Hamming**: 0 vol dir pràcticament iguals i ~32 vol dir sense relació.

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

> **Per entendre-ho · l'orientació EXIF.** Els mòbils guarden la foto tal com la capta el sensor i hi afegeixen una etiqueta EXIF d'**orientació** que diu, per exemple, «gira-la 90° per mostrar-la». Algunes biblioteques apliquen aquest gir en llegir la imatge (OpenCV, per defecte) i d'altres no (PIL). Si les anotacions s'haguessin fet sobre la imatge girada i nosaltres la llegíssim sense girar, totes les caixes quedarien fora de lloc. En el nostre dataset no hi ha cap etiqueta EXIF, de manera que aquest risc no existeix.

**2. Caixes dins dels límits (§6.2).** Les 43.142 caixes tenen amplada i alçada positives i són completament dins la seva imatge. La més propera a una vora en queda a 268,5 px: les peces (i el tauler) no toquen mai les vores de la foto. També hem vist que 32.226 caixes tenen coordenades amb mig píxel (totes són múltiples de 0,5), així que treballarem sempre amb coordenades reals, sense arrodonir-les.

**3. Redimensionat amb marges i transformació de caixes (§6.3).** Quan una etapa necessiti la imatge a una altra mida (512 o 640 px per localitzar el tauler, 640–1.024 px per al detector), la reduirem sense deformar-la: l'escalem pel mateix factor en els dos eixos, el màxim que la fa cabre dins la mida de destí, i omplim la resta amb un marge gris. Les caixes es transformen amb les mateixes operacions:

```
s = min(W'/W, H'/H)                     (factor d'escala comú)
[x', y', w', h'] = [sx·x + px,  sy·y + py,  sx·w,  sy·h]          (anada)
[x, y, w, h]     = [(x' − px)/sx, (y' − py)/sy, w'/sx, h'/sy]      (tornada)
```

on `px` i `py` són els marges a l'esquerra i a dalt, i `sx`, `sy` són els factors efectius després d'arrodonir la mida escalada a píxels sencers (en la pràctica, `sx ≈ sy ≈ s`). Tot el que cal per anar i tornar es guarda en un objecte `Transformacio` de `CODI/dades/coordenades.py`: és el **registre de la transformació** que demana l'enunciat, i ens permetrà portar les prediccions dels models a l'original abans d'avaluar-les. Per exemple, una foto de 3.024 px reduïda a 640 × 640 té `sx = sy = 0,2116` i cap marge, mentre que reduïda a 640 × 480 té `sx = sy = 0,1587` i un marge de 80 px a cada costat.

> **Per entendre-ho · transformar coordenades en redimensionar.** Una caixa és només un parell de punts (cantonada superior esquerra i dimensions). Si encongim la imatge a la meitat, tots els punts s'apropen a l'origen a la meitat de distància i les dimensions es redueixen a la meitat: és una multiplicació pel factor d'escala. Si després enganxem la imatge reduïda deixant un marge de 80 px a l'esquerra, tots els punts es desplacen 80 px a la dreta: és una suma. Desfer-ho és fer les operacions inverses en ordre invers: restar el marge i dividir pel factor.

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

[Pendent · Fases 2–4: taula amb la resolució triada a cada etapa i la justificació experimental (temps, memòria i pèrdua de detall).]

# 4. Mètodes

## 4.1 Classificador de peces

### Extracció de retalls

El classificador rep el **retall** d'una sola peça. Hem extret un retall per a cada una de les 43.142 caixes anotades seguint aquest procediment (`NOTEBOOKS/02_classificacio_peces.ipynb` §1.2), implementat a `CODI/classificacio/retalls.py`:

1. **Marge**: ampliem la caixa un 10 % de l'amplada a cada costat i un 10 % de l'alçada a dalt i a baix.
2. **Retall de la imatge original**, mai d'una còpia reduïda. A l'etapa 1 vam veure que el costat llarg de les caixes fa entre 101 i 521 px a l'original, mentre que amb la foto reduïda a 640 px una peça típica en faria només 26 d'amplada (secció 2.3).
3. **Quadrat sense deformar**: completem el retall amb gris (114, 114, 114) fins a fer-lo quadrat i el reduïm a 64 × 64 o 96 × 96 amb interpolació `INTER_AREA`. Reutilitzem la mateixa funció de redimensionat amb marges de la secció 3.1.

Els retalls es fan **després de partir**: cada retall hereta la partició de la seva foto segons el manifest oficial. Hem comprovat que hi ha exactament un retall per caixa, que cada retall és a la partició de la seva imatge, que cap grup no queda repartit i que les 12 classes són a totes tres particions (§1.5). La funció de retall accepta **qualsevol caixa**, de manera que a l'etapa 5 l'aplicarem tal qual a les caixes del detector.

> **Per entendre-ho · INTER_AREA.** Quan reduïm una imatge, cada píxel nou correspon a diversos píxels de l'original. Els mètodes d'interpolació més simples (veí més proper, bilineal) només miren uns pocs d'aquests píxels i poden produir *aliasing*: patrons falsos o vores dentades, sobretot en detalls fins com la creu del rei. `INTER_AREA` fa la mitjana de tots els píxels de l'original que cauen dins cada píxel nou, que és el que recomana OpenCV per reduir.

**Per què un marge del 10 %** (§1.3). Hem comparat visualment retalls amb marges de 0, 5, 10 i 20 % i hem mesurat, en 300 imatges de train, quina fracció del retall queda coberta per caixes d'altres peces:

| Marge | Costat llarg de la peça en un retall de 96 px | Fracció mitjana coberta per altres caixes | Retalls amb > 10 % d'altres caixes |
|---|---|---|---|
| 0 % | 96,0 px | 0,144 | 43,6 % |
| 5 % | 87,3 px | 0,152 | 47,4 % |
| 10 % | 80,0 px | 0,160 | 50,7 % |
| 20 % | 68,6 px | 0,174 | 56,5 % |

![Retalls de 96 px de sis peces de train amb marges de 0, 5, 10 i 20 %.](RESULTATS/figures/retalls_marges.png)

Sense marge, la peça toca les vores del retall (a l'exemple del rei negre, la creu queda just al límit). A l'etapa 5 retallarem caixes del detector, que no seran exactes, i un marge petit evita que una caixa una mica justa talli la peça. Cada punt de marge, però, fa entrar més peces veïnes i resta resolució a la peça. Amb el 10 %, la fracció coberta per altres caixes només passa de 0,144 a 0,160 i la peça encara ocupa 80 dels 96 px. És una decisió de preprocessament presa amb train i inspecció visual; si a la fase 2B veiem errors deguts a peces veïnes, la revisarem amb una comparació controlada.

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

> **Per entendre-ho · què és una CNN.** Una xarxa convolucional aplica a la imatge uns **filtres** petits (aquí de 3 × 3 píxels) que llisquen per tota la imatge i en cada posició calculen una suma ponderada dels píxels veïns. Els pesos dels filtres no els dissenyem nosaltres: la xarxa els **aprèn** durant l'entrenament. Com que el mateix filtre s'aplica a tot arreu, la xarxa detecta un patró (una vora, una corba, la crin d'un cavall) sigui on sigui dins el retall. Entre bloc i bloc, el *max pooling* es queda el valor màxim de cada finestra de 2 × 2: redueix la mida a la meitat i fa que les capes següents «vegin» una zona més gran de la imatge. La ReLU (posar a zero els valors negatius) és la no-linealitat que permet a la xarxa combinar els patrons en formes cada vegada més complexes.

> **Per entendre-ho · batch normalization.** Durant l'entrenament, la distribució de les sortides de cada capa canvia contínuament perquè els pesos de les capes anteriors canvien. La BatchNorm normalitza cada canal amb la mitjana i la desviació **del lot** actual i després hi aplica una escala i un desplaçament que també s'aprenen. Això fa l'entrenament més estable i permet taxes d'aprenentatge més altes. Té un detall important: durant l'entrenament fa servir les estadístiques del lot, però en avaluar fa servir unes mitjanes acumulades durant l'entrenament; per això cal posar el model en mode avaluació (`model.eval()`) abans de predir. Com que la BatchNorm ja aprèn un desplaçament, les convolucions que la precedeixen no porten biaix.

**Per què aquesta mida de xarxa.** Hem mesurat el temps d'un pas d'entrenament amb un lot de 128 retalls de 96 px per a aquesta xarxa i per a una amb el doble de filtres a cada bloc (§2.2): la petita necessita 0,531 s per lot (≈ 2,1 min per època de train estimats) i la gran, amb 391.980 paràmetres, 1,392 s per lot (≈ 5,4 min). Hem triat la petita perquè la fase 2B requereix diverses comparacions controlades i tot s'entrena a CPU. Les corbes (secció 5.1) mostren que té capacitat de sobres: arriba al 99,8 % d'accuracy a train.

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

> **Per entendre-ho · la funció de pèrdua (entropia creuada).** La xarxa dona 12 puntuacions (*logits*) i la **softmax** les converteix en 12 probabilitats que sumen 1. L'entropia creuada val −log(p), on p és la probabilitat que la xarxa ha donat a la classe **correcta**: si p = 0,99, la pèrdua és 0,01; si p = 0,5, és 0,69; si p = 0,01, és 4,6. Per tant, no només penalitza equivocar-se, sinó també encertar amb poca seguretat. Entrenar és ajustar els pesos (amb l'optimitzador Adam, a partir dels gradients) per fer baixar la pèrdua mitjana de train.

> **Per entendre-ho · la macro-F1.** Per a cada classe, la **precisió** és la fracció de les prediccions d'aquesta classe que són correctes i el **recall**, la fracció dels exemples d'aquesta classe que la xarxa troba. La **F1** combina totes dues (és la seva mitjana harmònica): només és alta si totes dues ho són. La **macro-F1** és la mitjana de les 12 F1 **sense ponderar per la freqüència**: fallar la meitat de les dames blanques (130 retalls a validació) la fa baixar tant com fallar la meitat dels peons blancs (1.674). Per això triem el checkpoint per macro-F1 i no per accuracy, que en un dataset on els peons són el 51 % podria millorar encara que empitjoressin les classes petites.

Hem guardat el checkpoint de la millor època a `RESULTATS/models/cnn_base_96px.pt`, i al costat un JSON amb la configuració completa (arquitectura, preprocessament amb la mida, el marge i la normalització, paràmetres d'entrenament, millor època i mètriques de validació), de manera que l'etapa 5 pugui reproduir exactament el preprocessament. L'historial per època és a `RESULTATS/historials/cnn_base_96px.csv`.

Per fer viable l'entrenament a CPU hem fet servir dos detalls tècnics: els retalls es llegeixen de la memòria cau i es mantenen a la memòria RAM, i la xarxa treballa en format de memòria *channels last*, que en el nostre equip accelera les convolucions; només canvia l'ordre de les operacions i, per tant, els arrodoniments.

## 4.2 Localització i rectificació del tauler

[Pendent · Fase 3.]

## 4.3 Detector de peces

[Pendent · Fase 4.]

## 4.4 Filtrat espacial i assignació a caselles

[Pendent · Fase 5.]

# 5. Experiments i resultats

## 5.1 Classificador: configuració base (validació)

Tots els resultats d'aquesta secció són de **validació**. El conjunt de test no s'ha fet servir; es reserva per a l'avaluació final del model triat a la fase 2B.

### Corbes d'aprenentatge a 96 px

![Pèrdua, accuracy i macro-F1 de train i de validació a cada època, configuració base a 96 px. La línia discontínua marca la millor època (15).](RESULTATS/figures/cnn_base_96px_corbes.png)

L'entrenament a 96 px s'ha aturat a l'època 20 per la parada anticipada; la **millor època és la 15** (`NOTEBOOKS/02_classificacio_peces.ipynb` §2.4 i §3.1). Cada època ha trigat 156 s de mitjana (train i avaluació de validació) i l'entrenament sencer, 52,1 min. De les corbes en traiem tres observacions:

- **La xarxa aprèn bé train.** La pèrdua de train baixa de manera suau fins a 0,010 i l'accuracy de train arriba al 99,8 %: la xarxa petita no es queda curta.
- **La validació oscil·la molt d'una època a l'altra.** La macro-F1 de validació passa de 0,962 (època 10) a 0,855 (època 11) i torna a 0,961 (època 12). Hi veiem dues causes probables: la taxa d'aprenentatge és constant, de manera que els passos de l'optimitzador continuen sent grans al final de l'entrenament, i la validació són només 3 sessions de captura, de manera que un petit canvi del model pot fer fallar alhora molts retalls d'una mateixa sessió.
- **Hi ha una mica de sobreajust.** A la millor època, la macro-F1 és de 0,994 a train i de 0,976 a validació. És esperable sense augmentació ni regularització.

> **Per entendre-ho · llegir unes corbes d'aprenentatge.** Si la pèrdua de train no baixa, el model no té prou capacitat o l'entrenament està mal configurat (**subajust**). Si la de train baixa però la de validació s'estanca o puja, el model està memoritzant particularitats de train (**sobreajust**). La distància entre les dues corbes mesura com generalitza. La **parada anticipada** atura l'entrenament quan la mètrica de validació fa unes quantes èpoques que no millora, i ens quedem amb el model de la millor època.

Aquesta oscil·lació té una conseqüència metodològica. Com que triem l'època amb la millor macro-F1 de validació entre valors que pugen i baixen, el valor de validació del model triat és una mica **optimista**: hem triat un pic. Per això l'estimació honesta del rendiment serà la de test, i en comparar configuracions no donarem per bona una diferència més petita que aquesta oscil·lació.

### Mètriques i matriu de confusió del millor model

| Mètrica (validació, 6.173 retalls) | 96 px |
|---|---|
| Accuracy | 0,9844 |
| Macro-F1 | 0,9762 |
| Errors | 96 (1,56 %) |

![F1 per classe (esquerra; barres fosques = peces negres) i matriu de confusió normalitzada per files (dreta), a validació, configuració base a 96 px.](RESULTATS/figures/cnn_base_96px_val_f1_confusio.png)

La F1 per classe va de 0,942 (cavall blanc) a 0,995 (rei blanc) (§3.2). Les classes més difícils són els **cavalls** (CB 0,942, CN 0,952), l'**alfil negre** (0,952) i les **dames** (0,970 i 0,973). Les dames són les classes minoritàries (≈ 2 % de les caixes), però no són les pitjors: en aquesta configuració, el desequilibri no sembla la causa principal dels errors.

> **Per entendre-ho · la matriu de confusió.** És una taula amb una fila per a cada classe real i una columna per a cada classe predita: la casella (i, j) compta quantes peces de la classe i la xarxa ha classificat com a j. Els encerts són a la diagonal. Si **normalitzem per files** (dividim cada fila pel seu total), cada fila suma 100 % i la diagonal és el **recall** de cada classe; les caselles de fora de la diagonal diuen amb quina classe es confon. Normalitzar és important amb classes desequilibrades: sense fer-ho, les files dels peons tindrien números molt més grans i amagarien els errors de les dames.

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

[Pendent · Fase 2B: modificació justificada (augmentació, regularització o tractament del desequilibri) comparada amb aquesta configuració base, elecció de la resolució i avaluació final a test.]

[Pendent · Fases 3–5: localització del tauler, detector i sistema complet.]

# 6. Anàlisi d'errors

[Pendent · Fases 2–5.]

# 7. Conclusions i limitacions

Limitacions que ja hem identificat:

- Totes les imatges provenen del mateix entorn de captura; el test mesura generalització a noves posicions, no a entorns nous (secció 2.4).
- El test té més peces per imatge que la validació, i per tant pot ser una mica més difícil (secció 2.4).
- Les peces capturades no estan anotades, de manera que les deteccions fora del tauler compten com a errors encara que siguin peces reals (secció 2.1).
- El terra de totes les escenes és una moqueta de quadres, un patró de damer que pot confondre la localització del tauler (secció 2.3).
- Les classes estan molt desequilibrades (ràtio 10 entre peons i dames), cosa que pot fer que el classificador falli més les classes minoritàries (secció 2.3).
- La macro-F1 de validació del classificador oscil·la molt entre èpoques i la validació només té 3 sessions; el valor del model triat és lleugerament optimista i les diferències petites entre configuracions no són concloents (secció 5.1).
- Moltes caixes contenen part d'altres peces per la perspectiva; és la causa principal dels errors del classificador i també afectarà els retalls del detector (secció 5.1).

[Pendent · Fase 6: conclusions finals.]

# 8. Reproducibilitat i contribucions

- **Dades**: *New Dataset* v2, Roboflow Universe, https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2. Llicència CC BY 4.0. Exportació en COCO JSON sense preprocessat ni augmentació.
- **Partició**: `RESULTATS/particions/manifest.csv`, generada de manera determinista per ordre del codi de grup (no depèn de cap llavor).
- **Etiquetes**: `RESULTATS/particions/etiquetes.json`, generat des de `CODI/dades/etiquetes.py` (mapatge `id COCO − 1` i classe única «peça»).
- **Transformacions de coordenades**: `CODI/dades/coordenades.py` (redimensionat amb marges i pas de caixes i punts entre l'original i la imatge reduïda, en tots dos sentits).
- **Retalls del classificador**: `CODI/classificacio/retalls.py`, amb marge del 10 %, marges grisos fins a quadrat i `INTER_AREA`; memòria cau a `RESULTATS/retalls/` (no es puja a git i es regenera des del notebook 02 en uns 75 s).
- **Classificador (configuració base)**: pesos a `RESULTATS/models/cnn_base_96px.pt` i `cnn_base_64px.pt`, configuració completa (arquitectura, preprocessament, normalització, entrenament i mètriques de validació) als `.json` del mateix nom, normalització a `normalitzacio_96px.json` i `normalitzacio_64px.json`, i historials per època a `RESULTATS/historials/`.
- **Llavor**: 42 (`CODI/config.py`), per a tots els processos aleatoris (inicialització de pesos, ordre dels lots, augmentacions, selecció d'exemples), amb els algorismes deterministes de PyTorch activats.
- **Entorn**: Python 3.12, PyTorch per a CPU; versions exactes a `requirements.txt`.

[Pendent: configuracions finals, procedència dels pesos preentrenats, repartiment de la feina i citacions de codi i models.]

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
- **Punt de suport**: punt de la base d'una peça (no el centre de la caixa) que farem servir per decidir en quina casella és.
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

# Annex B. Preguntes per preparar la revisió

Preguntes que ens pot fer el professor i com les respondríem.

**Per què no repartiu les imatges a l'atzar?** Perquè les fotos d'un mateix grup són de la mateixa sessió i gairebé iguals entre elles; repartir-les a l'atzar provocaria fuita de dades i un test massa optimista.

**Per què heu fet la partició per ordre i no amb una llavor?** Perquè és simple i determinista. El risc era que l'ordre estigués relacionat amb les condicions de captura; ho hem comprovat (classes presents a tot arreu, proporcions semblants) i només hem vist que test té una mica més de peces per imatge.

**Com sabeu que no hi ha duplicats entre particions?** Hem comprovat noms originals, MD5 i un hash perceptual. Les quatre parelles més semblants són el mateix entorn amb posicions diferents, no la mateixa foto.

**Què passa amb les peces capturades?** No estan anotades. Per al detector, una detecció fora del tauler és un fals positiu; per això a l'etapa 5 filtrem les deteccions pel quadrilàter del tauler.

**Per què les etiquetes van de 0 a 11 i no de 1 a 12, com al JSON?** Perquè la funció de pèrdua de PyTorch interpreta l'etiqueta com la posició de la sortida correcta de la xarxa, que comença a 0. Amb els ids del JSON caldrien 13 sortides i una no veuria mai cap exemple (la categoria `Chess-Pieces`, que no té anotacions). Restem 1 a cada id.

**On es defineix el mapatge i com sabeu que és correcte?** Una sola vegada, a `CODI/dades/etiquetes.py`, amb una còpia a `etiquetes.json`. El codi comprova que les categories del JSON són exactament les esperades, que el mapatge és bijectiu i que les 43.142 caixes reben etiqueta. Si el dataset canviés d'ordre, la comprovació fallaria.

**Quina diferència hi ha entre les etiquetes del classificador i les del detector?** Són les mateixes caixes i les mateixes imatges: el classificador fa servir les 12 classes (0–11) i el detector, una sola classe «peça». El detector diu on hi ha una peça i el classificador diu quina és.

**Com de desequilibrades estan les classes i què fareu?** Els peons són el 51,4 % de les caixes i les dames el 5,3 %; el ràtio entre la classe més i la menys freqüent és 10. Mesurarem la macro-F1 a més de l'accuracy i provarem una pèrdua ponderada o un mostreig a l'etapa 2, triant amb validació.

**Per què no redimensioneu els retalls directament a 96 × 96?** Perquè les caixes són verticals (`h / w` mediana de 1,64) i amb un aspecte que depèn del tipus de peça (2,2 el rei, 1,6 el peó). Redimensionar-les directament les deformaria de manera diferent per a cada tipus. Afegirem marges fins a fer-les quadrades.

**Per què feu els retalls de la imatge original i no d'una còpia reduïda?** Perquè el costat llarg de les caixes és d'entre 101 i 521 px a l'original, i a 96 px sempre les reduïm. Si primer reduíssim la foto sencera a 640 px, una peça típica quedaria en uns 26 px d'amplada, menys que el retall final, i hauríem perdut detall que ja no es pot recuperar.

**Quina mida tenen les imatges? Totes iguals?** No: n'hi ha de 3.024 × 3.024 (1.447) i de 3.072 × 3.072 (630), segons el grup. Ho hem comprovat llegint la mida real de cada fitxer, i coincideix amb el JSON. Per això el factor d'escala es calcula per a cada imatge.

**Heu tingut problemes amb l'orientació EXIF?** No. Cap imatge té etiquetes EXIF, i ho hem confirmat llegint una mostra amb OpenCV aplicant i ignorant l'orientació: mateixa forma i mateixos píxels.

**Com sabeu que la transformació de coordenades és correcta?** De dues maneres. Numèricament, anar a la imatge reduïda i tornar a l'original dona un error màxim de l'ordre de 10⁻¹³ px per a les 43.142 caixes (criteri: < 10⁻⁶ px). Visualment, les caixes transformades cauen sobre les peces a la imatge reduïda. La comprovació visual és necessària perquè un error simètric (per exemple, oblidar el marge en tots dos sentits) passaria la prova numèrica.

**Per què no feu servir el centre de la caixa per saber en quina casella és una peça?** Perquè, per la perspectiva, la caixa d'una peça alta també cobreix la casella del darrere, i el centre pot caure-hi. Als exemples es veu clarament; per això a l'etapa 5 farem servir un punt de suport a la base.

**Per què test té més peces per imatge?** Perquè el 21,4 % de les seves imatges tenen les 32 peces sobre el tauler, el doble que train (10,3 %) i validació (10,9 %). Hi ha menys finals de partida. Això pot fer test una mica més difícil per les oclusions, i ho tindrem en compte en interpretar els resultats.

**Per què afegiu un marge del 10 % a les caixes?** Perquè les caixes anotades són molt ajustades i a l'etapa 5 retallarem caixes del detector, que no seran exactes: un marge evita tallar la peça. L'hem triat mirant retalls amb marges de 0 a 20 % i mesurant, a train, quanta superfície ocupen altres peces: amb el 10 % passa de 0,144 a 0,160 i la peça encara ocupa 80 dels 96 px. No l'hem ajustat amb validació.

**Per què ompliu de gris i no agafeu més imatge al voltant per fer el retall quadrat?** Perquè agafar més imatge als costats hi faria entrar més peces veïnes, que ja són la primera causa d'error. El gris (114) és un valor neutre, el mateix que fem servir en redimensionar imatges senceres, i és igual a tots els retalls, de manera que la xarxa aprèn a ignorar-lo.

**Per què calculeu la normalització només amb train?** Perquè qualsevol estadística calculada amb validació o test és informació d'aquests conjunts que entra en el model. L'efecte seria petit, però la regla és que validació i test no intervenen en cap decisió d'entrenament. La guardem per aplicar-la igual als retalls del detector.

**Per què una xarxa tan petita?** Perquè entrenem a CPU i la fase 2B necessita diverses comparacions. Hem mesurat que la xarxa amb el doble de filtres triga unes 2,6 vegades més per lot. Les corbes mostren que la petita arriba al 99,8 % d'accuracy a train, de manera que capacitat no li'n falta.

**Què fa la BatchNorm i per què les convolucions no tenen biaix?** Normalitza cada canal amb la mitjana i la desviació del lot i després hi aplica una escala i un desplaçament apresos; estabilitza l'entrenament. Com que ja aprèn un desplaçament, el biaix de la convolució anterior seria redundant. En avaluar, fa servir mitjanes acumulades, per això posem el model en mode `eval()`.

**Per què trieu el model per macro-F1 i no per accuracy?** Perquè els peons són el 51 % dels retalls: l'accuracy pot pujar encara que empitjorin les dames. La macro-F1 dona el mateix pes a les 12 classes.

**Per què la validació oscil·la tant i què implica?** Probablement perquè la taxa d'aprenentatge és constant i perquè la validació són només 3 sessions: un petit canvi del model fa fallar molts retalls semblants alhora. Implica que el valor de validació del model triat és una mica optimista (triem un pic) i que no podem donar per bones diferències petites entre configuracions.

**Quin rendiment té el model base?** A validació, accuracy 0,9844 i macro-F1 0,9762 a 96 px, amb 96 errors de 6.173 retalls. No l'hem avaluat a test: ho farem només amb el model final de la fase 2B.

**Quins errors fa?** Pràcticament tots són de tipus (93 de 96) i cap és només de color. Les causes que veiem són una altra peça dins el retall (sobretot peons tapats per peces més grans), les vistes gairebé zenitals i les peces negres sobre caselles fosques.

**Com distingiu un error de tipus d'un de color?** Per com hem definit les etiquetes: 0–5 negres i 6–11 blanques amb el mateix ordre de tipus. El tipus és l'etiqueta mòdul 6 i el color, la divisió entera per 6. Dues etiquetes a ±6 són la mateixa peça de l'altre color.

**Per què no feu servir 64 px si dona millor resultat?** Perquè la diferència de macro-F1 (0,9835 davant 0,9762) és més petita que l'oscil·lació entre èpoques i només tenim un entrenament per mida. Sí que sabem que 64 px no és pitjor i que és 2,4 vegades més ràpida, i per això és la candidata principal per a la fase 2B, on decidirem amb validació.

**L'entrenament és reproduïble?** Sí: llavor 42 per a Python, NumPy i PyTorch, generador fix per a l'ordre dels lots, algorismes deterministes de PyTorch, partició fixa al manifest i retalls regenerables des del notebook. El checkpoint i la configuració completa estan desats.
