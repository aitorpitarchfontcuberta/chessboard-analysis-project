---
titol: Anàlisi automàtica d'un tauler d'escacs
subtitol: Informe del projecte
assignatura: Processament d'Imatge i Vídeo (PIV) · Image and Video Processing Group, TSC
autors: Aitor Pitarch i Miquel Navarro
centre: ETSETB · Universitat Politècnica de Catalunya
curs: Curs 2026-2027
versio: Versió final
nivells_index: 1-1
---

<!--
Informe d'entrega (versió reduïda). Font: aquest fitxer. Word:
  .venv\Scripts\python -m CODI.informe.generar_informe INFORME/informe_AitorPitarch_MiquelNavarro.md INFORME/informe_AitorPitarch_MiquelNavarro.docx
Totes les xifres es copien de INFORME/informe.md (informe llarg, verificat contra els notebooks); no s'hi recalcula res.
-->

# 1. Objectiu i sistema proposat

L'objectiu del projecte és que, a partir d'una fotografia d'un tauler d'escacs, el sistema localitzi la quadrícula de joc (sense el marc amb lletres i números), detecti les peces que hi ha sobre el tauler, reconegui cada peça (tipus i color, és a dir, 12 classes) i construeixi una representació 8 × 8 de les caselles.

Hem dividit el problema en les cinc etapes que proposa l'enunciat (taula 1), cadascuna amb una entrada i una sortida ben definides, de manera que s'ha pogut desenvolupar i avaluar per separat abans d'encadenar-les.

*Taula 1. Etapes del sistema.*

| # | Etapa | Entrada | Sortida | Tècnica principal |
|---|---|---|---|---|
| 1 | Preparació de dades | Dataset COCO | Particions i etiquetes verificades | Anàlisi de dades |
| 2 | Classificació | Retall d'una peça | 12 probabilitats | CNN entrenada des de zero |
| 3 | Localització del tauler | Foto completa | 4 cantonades + vista rectificada | Processat clàssic (vores, Hough, homografia) |
| 4 | Detecció | Foto completa | Caixes «peça» + confiança | Detector preentrenat ajustat |
| 5 | Integració | Sortides de 2, 3 i 4 | Matriu 8 × 8 | Filtrat espacial + homografia |

La figura 1 mostra com s'encadenen les etapes. La foto original entra a dues branques independents: la localització del tauler, que en dona les cantonades, la homografia H i una marca de fallada, i el detector, que en dona les caixes de les peces amb la seva confiança. Cada caixa es redueix a un punt de suport a la seva base, que es porta a la vista rectificada amb H per decidir si la peça és sobre el tauler i a quina casella va; les caixes conservades es retallen de la foto original i les classifica la CNN. Separem detecció i classificació perquè el detector només ha de dir on hi ha una peça, mentre que quina és ho decideix un classificador entrenat amb retalls.

![Esquema del sistema complet. Blau: etapes desenvolupades per separat; taronja: passos de la integració; verd: sortida.](RESULTATS/figures/integracio_esquema_sistema.png){amplada=13}

A test, amb el criteri més exigent (IoU ≥ 0,5 i tipus i color correctes), el sistema complet fa P 0,9835, R 0,9820 i F1 0,9828.

# 2. Dades i protocol

## 2.1 El dataset

Fem servir la versió 2 del dataset *New Dataset* de Roboflow Universe (`test-t6dds/new-dataset-lv9sg`), en format COCO JSON i amb llicència CC BY 4.0. Conté 2.077 imatges i 43.142 caixes anotades. El JSON té 13 categories, però la `0 · Chess-Pieces` és una supercategoria sense cap anotació, de manera que treballem amb 12 classes efectives (6 tipus × 2 colors). Les imatges són quadrades i de gran resolució (1.447 de 3.024 × 3.024 px i 630 de 3.072 × 3.072 px), i cada fitxer porta el prefix d'un grup: hi ha 20 grups d'unes 100 imatges, cadascun d'una sessió de captura.

Les anotacions tenen dues limitacions que condicionen tot el projecte. Només hi ha anotades les peces sobre el tauler: una peça capturada que el detector trobi comptarà com a fals positiu. I no hi ha cantonades del tauler ni posicions de caselles, de manera que la detecció es pot avaluar numèricament però la reconstrucció 8 × 8 només es pot valorar visualment.

Hem definit un mapatge únic `etiqueta = id COCO − 1` i hem comprovat que és bijectiu: les etiquetes 0–5 són les peces negres i les 6–11 les blanques, en el mateix ordre de tipus. El detector fa servir una única classe «peça». A la matriu fem servir abreviatures (R rei, D dama, T torre, A alfil, C cavall, P peó; B blanc, N negre).

## 2.2 Característiques que condicionen les decisions

L'exploració ens ha donat quatre fets que expliquen decisions posteriors:

- **Desequilibri de tipus, no de color.** Els peons són el 51,4 % de les caixes i les dames només el 5,3 %, amb un ràtio de desequilibri de 10,0; els dos colors estan equilibrats (21.691 caixes negres i 21.451 de blanques). Per això mesurem la macro-F1 (la mitjana de la F1 de cada classe, que pesa igual les classes minoritàries) a més de l'accuracy.
- **Peces petites respecte a la foto però grans en píxels.** La caixa mediana fa 124 × 200 px. Si la foto es redueix a 640 px, una peça típica fa només 26 px d'amplada; a 1.024 px, uns 42 px. Per això els retalls del classificador es fan de l'original i la resolució del detector és una decisió important (taula 3).
- **Caixes verticals.** La relació d'aspecte h / w té una mediana de 1,64 i depèn del tipus. Redimensionar cada caixa a un quadrat la deformaria de manera diferent segons el tipus; per això completem els retalls amb marges fins a fer-los quadrats.
- **Test és més dens.** El 21,4 % de les imatges de test tenen les 32 peces, davant del 10,3 % a train i el 10,9 % a validació. Més peces vol dir més oclusions, i per tant esperem un test lleugerament més difícil.

## 2.3 Particions per grups

Les fotos d'un mateix grup són de la mateixa sessió: mateix tauler, mateixa llum i posicions molt semblants entre fotos consecutives. Si repartíssim les imatges a l'atzar, fotos gairebé idèntiques acabarien alhora a entrenament i a test (fuita de dades) i el resultat seria massa optimista. Per això el grup és la unitat mínima de separació: totes les fotos d'un grup, i tots els retalls que se n'extreuen, van a la mateixa partició.

Hem ordenat els 20 grups pel seu codi i hem assignat els 14 primers a entrenament, els 3 següents a validació (G076, G078, G083) i els 3 últims a test (G087, G091, G099). El criteri és simple i determinista, i com que els grups tenen mides semblants dona proporcions molt properes al 70/15/15 (taula 2, figura 2). Com que la numeració podia estar relacionada amb les condicions de captura, hem fet les tres comprovacions que demana l'enunciat, totes satisfactòries:

1. Cap grup no apareix en dues particions.
2. Les 12 classes són presents a train, val i test.
3. No hi ha duplicats entre particions: cap nom original repetit, cap fitxer idèntic (MD5) i, amb un hash perceptual (dHash), 4 parelles a una distància ≤ 8 bits sobre 64 que, inspeccionades, comparteixen l'entorn però tenen posicions de peces diferents.

*Taula 2. Resum de les particions.*

| Partició | Grups | Imatges | Peces | % imatges | Peces / imatge | % imatges amb 32 peces |
|---|---|---|---|---|---|---|
| train | 14 | 1.471 | 29.732 | 70,8 | 20,2 | 10,3 |
| val | 3 | 302 | 6.173 | 14,5 | 20,4 | 10,9 |
| test | 3 | 304 | 7.237 | 14,6 | 23,8 | 21,4 |

![Densitat de peces anotades per imatge a cada grup, acolorida per partició. La línia discontínua és la mitjana.](RESULTATS/figures/particions_peces_per_grup.png){amplada=12}

Les proporcions de classes són semblants a les tres particions, i hi ha exactament un rei de cada color per imatge. La partició es desa a `RESULTATS/particions/manifest.csv` i totes les etapes la llegeixen d'aquest fitxer; no s'ha recalculat mai. Com que tot el dataset s'ha capturat en el mateix entorn, el test mesura la generalització a noves sessions i posicions, però no a taulers, fons o il·luminacions diferents.

## 2.4 Protocol d'avaluació

Validació serveix per triar entre alternatives i test només per a l'avaluació final de cada etapa, una sola vegada i sense canviar res després. Cada comparació canvia una sola cosa respecte a la seva referència, i tot el que és aleatori fa servir la llavor 42. Les mètriques són:

- Classificador: accuracy i macro-F1 sobre retalls, i anàlisi d'errors de tipus i de color.
- Detector i sistema complet: precisió (P), recall (R) i F1 amb emparellament u a u per ordre de confiança i IoU ≥ 0,5 (la IoU és l'àrea compartida per dues caixes dividida per l'àrea que ocupen entre totes dues), sumant TP, FP i FN de totes les imatges. Al sistema complet, a més, la classe (tipus i color) ha de ser correcta.
- Localització i reconstrucció 8 × 8: valoració visual sobre 20 imatges fixades abans de provar cap mètode, amb tres nivells (correcte, parcial, incorrecte).

# 3. Preprocessat i resolució

## 3.1 Verificació de les imatges i de les coordenades

Hem llegit la capçalera de les 2.077 imatges: totes coincideixen amb la mida del JSON, hi ha dues mides (cada grup en té una de sola) i cap imatge té orientació EXIF. Les 43.142 caixes són dins de la seva imatge.

Quan una etapa necessita la imatge a una altra mida, la reduïm sense deformar-la (el mateix factor d'escala en tots dos eixos i un marge gris per omplir la resta) i transformem les caixes amb les mateixes operacions. Tot el que cal per anar i tornar es guarda en un objecte `Transformacio`, el registre de la transformació que demana l'enunciat. L'anada i la tornada de totes les caixes té un error màxim de l'ordre de 10⁻¹³ px; com que aquesta prova no detecta un error simètric, hem dibuixat també les caixes sobre les imatges reduïdes: s'ajusten a les peces, i oblidant el marge cauen 80 px a l'esquerra.

## 3.2 Resolució de cada etapa

*Taula 3. Resolució de treball de cada etapa.*

| Etapa | Resolució | Justificació |
|---|---|---|
| 2 · Classificador | retalls de 64 × 64 px des de l'original | 96 px no millora la macro-F1 de validació (−0,0029 i −0,0044) i costa 2,4 vegades més per època (secció 5.2) |
| 3 · Localització | còpia de 640 × 640 px per trobar les línies; homografia a l'original; vista rectificada de 512 × 512 | les línies del tauler fan centenars de píxels fins i tot a 640 px; la homografia es calcula a l'original |
| 4 · Detector | 1024 × 1024 px; prediccions tornades a l'original | a 640 px la peça mediana fa 26 px d'amplada i la mínima, 15; a 1024, 42 i 24 px. No hem comparat les dues resolucions amb dos entrenaments |

# 4. Mètodes

## 4.1 Classificador de peces

**Retalls.** Per a cada caixa ampliem un 10 % l'amplada a cada costat i un 10 % l'alçada a dalt i a baix, retallem de la imatge original, completem amb gris (114, 114, 114) fins a fer el retall quadrat i el reduïm a 64 px amb `INTER_AREA` (que fa la mitjana dels píxels originals i evita l'*aliasing*). Cada retall hereta la partició de la seva foto. El marge del 10 % evita que una caixa del detector una mica justa talli la peça, i la fracció mitjana del retall coberta per altres caixes només passa de 0,144 (sense marge) a 0,160. La normalització per canal es calcula només amb train.

**Arquitectura.** Una CNN petita entrenada des de zero: quatre blocs de convolució 3 × 3 (16, 32, 64 i 128 filtres) amb BatchNorm, ReLU i *max pooling* 2 × 2, una mitjana global de cada mapa i una capa lineal de 128 a 12, amb 99.228 paràmetres en total. L'hem triada davant d'una versió amb el doble de filtres (391.980 paràmetres, 1,302 s per lot davant 0,537 s) perquè tot s'entrena a CPU i calia fer diverses comparacions; té capacitat de sobres (99,8 % d'accuracy a train).

**Configuració base.** Entropia creuada, Adam amb taxa 10⁻³ constant, lots de 128, màxim 30 èpoques amb parada anticipada si la macro-F1 de validació no millora en 5, i checkpoint amb la millor macro-F1 de validació. Sense augmentació ni pesos de classe, perquè és la referència de les comparacions.

**Protocol estable per comparar.** A la configuració base la macro-F1 de validació oscil·lava molt d'una època a l'altra (secció 5.1), i comparar configuracions pel seu millor checkpoint seria comparar pics. Per això vam fixar un protocol comú: taxa que baixa de 10⁻³ a 0 seguint un cosinus, 15 èpoques fixes, avaluació del model de l'última època i dues llavors (42 i 43) per mesurar el soroll d'entrenament. Hem entrenat sis configuracions, cadascuna amb un sol canvi:

- `base_64`: referència (64 px, sense augmentació ni pesos de classe).
- `lrconst_64`: taxa constant, per comprovar que el cosinus és el que estabilitza la validació.
- `aug_64`: augmentació de dades (volteig horitzontal, escala ±10 %, translació ±6 %, brillantor i contrast ±20 %), contra el sobreajust i les caixes imprecises del detector.
- `aug_esborrat_64`: `aug_64` més esborrat aleatori d'un rectangle petit, perquè la primera causa d'error són les peces veïnes.
- `pesos_64`: pèrdua ponderada per classe, N / (12 · n_c), pel desequilibri.
- `base_96`: retalls de 96 px, per triar la resolució.

**Regla de decisió**, escrita abans de veure cap resultat: una modificació s'adopta si, comparada amb la seva referència amb la mateixa llavor, millora la macro-F1 de validació a totes dues llavors i la millora mitjana supera la dispersió de la referència entre llavors. El model final és l'execució amb la llavor 42 de la configuració guanyadora.

## 4.2 Localització i rectificació del tauler

L'objectiu és trobar el quadrilàter de la quadrícula de joc, sense el marc, i rectificar-lo a una vista de 512 × 512 on cada casella fa 64 × 64 px. Abans de provar cap mètode vam fixar una mostra de 20 imatges de validació, estratificada per grup i per nombre de peces, per a la valoració visual. Hem comparat dues configuracions que només difereixen en com es tria el quadrilàter final.

**Peces comunes.** Treballem sobre una còpia de 640 × 640 px. Els histogrames d'intensitat i color no conserven on és cada píxel i no poden donar les cantonades; per això treballem amb vores. Apliquem un suavitzat gaussià (σ = 1,5; sense, Hough troba 569 línies a V07 davant de 86), el detector de vores de Canny (llindars 50 i 150) i la transformada de Hough, i agrupem les rectes en dues famílies per orientació amb k-means. Per la perspectiva, les famílies no són paral·leles ni perpendiculars (l'angle entre elles va de 54° a 81°). Per triar les vores, aprofitem que la quadrícula té 9 línies per família igualment espaiades i el marc no segueix aquest espaiat: per a cada família busquem la sèrie de 9 línies que millor encaixa amb una progressió en perspectiva. Les cantonades són les interseccions de la primera i l'última línia de cada família, i la homografia (la transformació projectiva entre dos plans, determinada per 4 correspondències de punts) porta el quadrilàter al quadrat de 512 × 512; es calcula a l'original.

**Configuració inicial.** És exactament aquesta cadena. El problema no eren les línies trobades sinó quina sèrie de 9 es triava: quan la vora de la quadrícula queda tapada per peces o té poc contrast, una sèrie que comença a la línia del marc encaixa igual de bé i el quadrilàter queda desplaçat una fila o una columna. La periodicitat de la vista rectificada (perfils de projecció i Fourier) no ho resol: un quadrilàter desplaçat una casella continua tenint línies cada 64 px, i a la mostra el quadrilàter triat només és el més periòdic dels seus veïns desplaçats a 5 de 20 imatges.

**Variant.** Canvia una sola idea: com es tria el quadrilàter. Guardem les 5 millors sèries de cada família (25 quadrilàters), hi afegim els 8 veïns desplaçats una casella de cadascun (fins a 225 candidats), rectifiquem cada candidat a 128 × 128 px en gris i triem el de més semblança amb un damer ideal: el valor absolut de la correlació de Pearson entre la vista i un patró de +1 i −1 que alterna a cada casella. Un quadrilàter desplaçat fa entrar el marc, que no alterna, i la semblança baixa (a V03, de 0,669 el correcte a 0,554 el de la configuració inicial).

**Localitzador.** `localitzar_tauler` retorna les cantonades, la homografia i una confiança (la semblança amb el damer del quadrilàter triat), amb una marca de fallada quan és inferior a 0,30 (llindar triat amb validació, secció 5.4).

## 4.3 Detector de peces

Hem ajustat (*fine-tuning*) un YOLO11s d'Ultralytics (9,46 milions de paràmetres) preentrenat a COCO, amb una sola classe «peça» i les fotos reduïdes a 1024 × 1024. Hem comprovat que els pesos inicials tenen les 80 classes de COCO, és a dir, que no han vist mai aquest dataset. Hem triat YOLO11 i no YOLO26 perquè YOLO26 està pensat per funcionar sense NMS i l'enunciat demana triar els paràmetres de la NMS amb validació, i la variant *s* per tenir més capacitat amb peces petites i juntes. Al fitxer pujat a Colab només hi ha train i val.

L'entrenament (màxim de 50 èpoques amb parada anticipada segons el mAP50-95 de validació, lots de 16, llavor 42, augmentacions per defecte d'Ultralytics) ha durat 28,4 minuts en una GPU Tesla T4 de Colab i s'ha aturat a l'època 29; el millor model és el de l'època 19. En local desfem la reducció de cada imatge i desem totes les caixes amb confiança ≥ 0,001 per a sis valors de IoU de la NMS (0,3–0,8; la NMS és la supressió de caixes solapades), de manera que el llindar i la NMS es poden triar sense tornar a executar la xarxa. Les mètriques les calculem amb codi propi.

## 4.4 Integració

**Punt de suport.** El centre de la caixa no serveix per situar la peça: la càmera mira de biaix i la peça s'aixeca cap a la part de dalt de la foto. El que és a la casella és la base, que vista de biaix és una el·lipse; el costat de baix de la caixa en toca el punt més proper a la càmera. Definim el punt de suport com (x + w/2, y + h − f·w), amb f = 0,30 triat amb validació (secció 5.8).

**Filtratge espacial.** El detector treballa sobre la foto sencera, perquè retallar el tauler tallaria les peces altes, però a la foto també hi ha peces capturades. El filtre porta el punt de suport a la vista rectificada i conserva la detecció si cau dins del tauler ampliat un marge de 0,75 caselles. Les imatges amb el tauler marcat com a fallada no es filtren, perquè el seu quadrilàter no és fiable.

**Classificació i assignació.** Cada detecció conservada es retalla de la foto original amb el procediment de l'etapa 2 i es classifica amb la CNN (no fem servir la vista rectificada, que deforma les peces). Les files 0–7 van de dalt a baix i les columnes 0–7 d'esquerra a dreta a la vista rectificada; no identifiquem el costat de les blanques. Si dues peces cauen a la mateixa casella, una assignació òptima (algorisme hongarès) dona a cada peça una casella diferent. Marquem una casella com a dubtosa si la probabilitat del classificador és inferior a 0,8, si el punt és a menys de 0,1 caselles d'una línia interior o si la peça s'ha mogut per un conflicte; si el tauler està marcat com a fallada, o hi ha peces fora de la quadrícula o conflictes, la matriu porta un avís.

**Sortida.** Una matriu 8 × 8 d'abreviatures, amb «·» per a les caselles buides, i un diagrama amb la foto, la vista rectificada i el tauler. Per exemple, la sortida per a la imatge T04 de test, on totes les peces són correctes, és:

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

La funció `analitzar_tauler(ruta_imatge)` fa tot el procés sobre una foto qualsevol en ≈ 1,2 s per imatge en CPU.

# 5. Experiments i resultats

## 5.1 Classificador: configuració base (validació)

A 96 px, la configuració base s'ha aturat a l'època 20 i la millor època és la 15 (accuracy 0,9844, macro-F1 0,9762 a validació). L'accuracy de train arriba al 99,8 %, però la macro-F1 de validació oscil·la molt: passa de 0,962 (època 10) a 0,855 (època 11) i torna a 0,961 (època 12). La mateixa configuració a 64 px fa 0,9835, una diferència (0,007) més petita que l'oscil·lació entre èpoques. Aquesta oscil·lació és el que ens va portar a definir el protocol estable de la secció 4.1.

## 5.2 Classificador: modificacions i elecció del model (validació)

La taula 4 recull les sis configuracions del protocol estable i la taula 5, l'aplicació de la regla de decisió. La figura 3 mostra la macro-F1 de validació per època.

*Taula 4. Configuracions de la fase de modificacions (validació, model de l'última època).*

| Configuració | Macro-F1 llavor 42 | Macro-F1 llavor 43 | Macro-F1 mitjana | Accuracy mitjana | Rang de la macro-F1 a les 5 últimes èpoques | Temps per època |
|---|---|---|---|---|---|---|
| `base_64` | 0,9863 | 0,9895 | 0,9879 | 0,9923 | 0,0035 | 56 s |
| `lrconst_64` | 0,9576 | 0,9692 | 0,9634 | 0,9751 | 0,0337 | 55 s |
| `aug_64` | 0,9850 | 0,9747 | 0,9798 | 0,9884 | 0,0070 | 63 s |
| `aug_esborrat_64` | 0,9787 | 0,9814 | 0,9800 | 0,9881 | 0,0057 | 64 s |
| `pesos_64` | 0,9865 | 0,9864 | 0,9864 | 0,9904 | 0,0027 | 56 s |
| `base_96` | 0,9833 | 0,9851 | 0,9842 | 0,9905 | 0,0059 | 133 s |

*Taula 5. Comparacions aparellades i decisió.*

| Comparació (mateixa llavor) | Δ llavor 42 | Δ llavor 43 | Soroll de la referència | Decisió |
|---|---|---|---|---|
| cosinus (`base_64`) davant taxa constant (`lrconst_64`) | +0,0287 | +0,0203 | 0,0115 | s'adopta |
| `aug_64` davant `base_64` | −0,0013 | −0,0148 | 0,0032 | no |
| `aug_esborrat_64` davant `aug_64` | −0,0063 | +0,0067 | 0,0103 | no |
| `pesos_64` davant `base_64` | +0,0002 | −0,0031 | 0,0032 | no |
| `base_96` davant `base_64` | −0,0029 | −0,0044 | 0,0032 | no |

![Macro-F1 de validació a cada època per a les sis configuracions (línia contínua: llavor 42; discontínua: llavor 43). A la dreta, ampliació de les últimes èpoques.](RESULTATS/figures/cnn_2B_corbes_validacio.png)

La taxa decreixent és el canvi que més pesa: supera la taxa constant a totes dues llavors i, sobretot, és estable (rang de 0,0035 a les últimes èpoques, davant de 0,0337). El soroll d'entrenament és d'unes 3 mil·lèsimes, i totes les altres diferències són d'aquest ordre o canvien de signe segons la llavor. L'augmentació elimina el sobreajust (la distància entre train i validació passa de 0,0121 a 0,0008) però no millora la validació: la base ja generalitza bé a sessions noves del mateix entorn. La pèrdua ponderada no aporta res, perquè les classes minoritàries no són les pitjors, i 96 px no és millor que 64 px.

El model final és `base_64` amb la llavor 42: retalls de 64 px, Adam 10⁻³ amb decreixement en cosinus durant 15 èpoques, sense augmentació ni pesos de classe. La modificació que adoptem respecte a la configuració inicial és la taxa d'aprenentatge decreixent amb èpoques fixes; les altres quatre les hem comparat de manera controlada i no les adoptem.

## 5.3 Classificador: avaluació final a test

Hem avaluat una sola vegada el model final a test (taula 6, figura 4).

*Taula 6. Classificador final a validació i a test.*

| Mètrica | Validació (6.173 retalls) | Test (7.237 retalls) |
|---|---|---|
| Accuracy | 0,9913 | 0,9842 |
| Macro-F1 | 0,9863 | 0,9751 |
| Errors | 54 | 114 (1,58 %) |

La macro-F1 baixa de validació a test, com esperàvem: test és més dens i la configuració s'ha triat amb validació. La F1 per classe va de 0,935 (dama negra) a 0,998 (torre i peó blancs). Les quatre classes amb la F1 més baixa són negres (dama, cavall, rei i alfil); totes les blanques estan per sobre de 0,978. La sessió G087 és la més difícil (55 errors).

![F1 per classe a test (esquerra; barres fosques = peces negres) i matriu de confusió normalitzada per files (dreta), model final.](RESULTATS/figures/cnn_final_test_f1_confusio.png)

## 5.4 Localització del tauler: validació i elecció

Hem valorat les dues configuracions a les 20 imatges de la mostra amb una vista rectificada estesa, amb una casella de marge per veure si el marc queda fora o falta alguna fila. Una localització és correcta si inclou les 64 caselles, exclou el marc i la quadrícula coincideix amb les caselles (desajust inferior a un quart de casella); parcial, amb un error d'una fila o columna com a màxim; i incorrecta en els altres casos. La valoració la va proposar Claude, l'eina d'IA que hem fet servir de suport, i l'hem revisada i confirmada tots dos: les 70 valoracions coincideixen amb la proposta.

*Taula 7. Valoració visual de la localització.*

| Configuració | Mostra | Correcte | Parcial | Incorrecte |
|---|---|---|---|---|
| Inicial | 20 imatges de validació | 4 | 7 | 9 |
| Variant | 20 imatges de validació | 19 | 0 | 1 |
| Variant (triada) | 20 imatges de test | 18 | 1 | 1 |

![Configuració inicial a les 20 imatges de validació: vistes rectificades esteses (una casella de marge) amb la quadrícula 8 × 8.](RESULTATS/figures/tauler_valoracio_val_inicial_rectificades.png){amplada=11}

Amb la configuració inicial (figura 5), els 7 parcials són tots el mateix error: la sèrie de línies està desplaçada una posició, entra la franja del marc d'un costat i en queda fora una fila o columna. Els 9 incorrectes són salts a la taula o a la moqueta, desplaçaments de dues files i quadrícules no alineades. La variant (figura 6) corregeix tots els desplaçaments d'una fila i els salts al fons; l'únic incorrecte és V14, la posició inicial amb 32 peces. Triem la variant: la diferència (19 correctes davant de 4) és molt més gran que qualsevol dubte de la valoració visual, i el cost en temps és de l'ordre d'1 s per imatge. Aquest resultat és optimista, perquè hem dissenyat la variant mirant les mateixes 20 imatges; l'estimació honesta és la de test.

![Variant a les mateixes 20 imatges de validació: vistes rectificades esteses amb la quadrícula 8 × 8.](RESULTATS/figures/tauler_valoracio_val_variant_rectificades.png){amplada=11}

**Llindar de confiança.** Hem localitzat les 302 imatges de validació i hem valorat també les 10 de fora de la mostra amb la puntuació més baixa: 8 són correctes (taulers plens, amb puntuacions de 0,400–0,455), una és parcial i una és incorrecta (G076_IMG077, 0,128). Hem fixat el llindar a 0,30, entre la fallada grossa i els taulers plens correctes; marca 1 de les 302 imatges de validació. Les fallades per desplaçament tenen puntuacions de 0,47 o més, de manera que el llindar només avisa de les fallades grosses.

## 5.5 Localització del tauler: avaluació final a test

Només després de triar la variant i el llindar hem triat 20 imatges de test amb el mateix criteri estratificat: 18 correctes, 1 parcial i 1 incorrecta (taula 7). Les dues fallades són imatges de G099 amb 32 peces: T19 està desplaçat una fila i T20, dues files cap a la taula; cap de les dues queda marcada pel llindar (0,496 i 0,592). Les altres quatre imatges amb 32 peces són correctes. Sobre les 606 imatges de validació i test, el localitzador troba sempre un quadrilàter, i el llindar en marca 1 de validació i 4 de test, que mirades per sobre també són fallades reals.

## 5.6 Detector: tria del llindar i de la NMS (validació)

Hem comprovat que les deteccions tornen a la foto original (IoU mediana de 0,963 amb la seva anotació) i que les nostres mètriques reprodueixen les d'Ultralytics (l'AP@0,5 coincideix, 0,9999). Les peces reals se solapen: a validació, 75 parelles de peces anotades passen de IoU 0,3, i una NMS massa estricta pot esborrar la detecció d'una peça parcialment tapada. La regla de decisió, fixada abans, és la combinació de NMS i llindar amb la F1 màxima a validació (llindars de 0,01 a 0,99) i, dins de la NMS triada, el llindar central del tram més llarg amb F1 màxima (taula 8, figura 7).

*Taula 8. Tria de la IoU de la NMS i del llindar de confiança (validació, 6.173 peces).*

| IoU de NMS | F1 màxima | Llindars empatats | TP | FP | FN | AP@0,5 |
|---|---|---|---|---|---|---|
| 0,3 | 0,9955 | 0,26 | 6.120 | 2 | 53 | 0,9901 |
| 0,4 | 0,9990 | 0,26 | 6.164 | 3 | 9 | 0,9901 |
| 0,5 | 0,9996 | 0,59–0,60 | 6.169 | 1 | 4 | 0,9901 |
| 0,6 | 0,9996 | 0,33–0,40 i 0,59–0,60 | 6.171 | 3 | 2 | 0,9999 |
| 0,7 | 0,9995 | 0,61–0,64 | 6.168 | 1 | 5 | 0,9999 |
| 0,8 | 0,9993 | 0,62–0,66 | 6.168 | 4 | 5 | 0,9998 |

![P, R i F1 de validació en funció del llindar de confiança per a cada IoU de NMS (l'eix vertical comença a 0,97).](RESULTATS/figures/deteccio_val_prf_llindar.png)

Les NMS de 0,3 i 0,4 perden peces (53 i 9 FN). De 0,5 a 0,8 les diferències són de poques caixes, i les corbes de F1 són molt planes entre 0,1 i 0,75: el resultat depèn poc del llindar exacte. NMS 0,5 i 0,6 empaten en F1; desfem l'empat a favor de 0,6 perquè hi assoleix la F1 màxima en 10 llindars, davant de 2, i perquè cap parella de peces de train no passa de IoU 0,6. La configuració triada és NMS 0,6 i llindar 0,37, que a validació dona P = 0,9995, R = 0,9997 i F1 = 0,9996.

## 5.7 Detector: avaluació final a test

*Taula 9. Detector final (NMS 0,6, llindar 0,37).*

| | Imatges | TP | FP | FN | P | R | F1 | AP@0,5 |
|---|---|---|---|---|---|---|---|---|
| Validació | 302 | 6.171 | 3 | 2 | 0,9995 | 0,9997 | 0,9996 | 0,9999 |
| Test | 304 | 7.236 | 5 | 1 | 0,9993 | 0,9999 | 0,9996 | 0,9999 |

Test dona el mateix que validació (taula 9): no es veu sobreajust del llindar ni de la NMS. Amb 6 errors a test (figura 8), les mètriques són a prop del sostre; la pregunta rellevant passa a ser quines caixes arriben a l'etapa 5.

**Peces capturades.** A train, les peces capturades apareixen a moltes fotos sempre sense caixa, i és possible que la xarxa hagi après a tractar-les com a fons. Ho hem comprovat comptant a ull les capturades visibles a les mostres de 20 imatges de validació i 20 de test (recompte proposat per Claude i confirmat per tots dos): n'hi ha 128 a validació i 100 a test, i cap no té una detecció per sobre del llindar 0,37. A tot validació i test, l'únic FP de fora del tauler és una peça capturada de G091_IMG036. El detector ha après a ignorar les peces capturades, cosa que deixa el filtratge espacial amb molt pocs FP per eliminar.

![Errors del detector a test: anotacions en vermell discontinu, deteccions en verd.](RESULTATS/figures/deteccio_errors_test.png)

## 5.8 Integració: decisions preses amb validació

Tots els paràmetres de la integració s'han triat amb validació i s'han desat abans de mirar test.

**Punt de suport.** Sense anotacions de caselles, fem servir una propietat que ha de complir el punt bo: les peces es col·loquen al mig de les caselles. Amb les 6.158 caixes anotades de validació hem mesurat, per a cada candidat, la distància mitjana al centre de la seva casella i quantes peces cauen a una casella ja ocupada; el criteri, fixat abans, és la distància mínima (taula 10, figura 9).

*Taula 10. Tria del punt de suport (validació, caixes anotades).*

| Punt | Biaix vertical (caselles) | Distància mitjana al centre (caselles) | Conflictes |
|---|---|---|---|
| Centre de la caixa | −0,172 | 0,450 | 447 |
| Base, f = 0 | +0,235 | 0,325 | 37 |
| f = 0,20 | +0,085 | 0,175 | 10 |
| f = 0,30 | +0,002 | 0,143 | 9 |
| f = 0,40 | −0,081 | 0,161 | 11 |
| f = 0,50 | −0,161 | 0,220 | 22 |

![Tria del punt de suport amb validació: desviació respecte del centre de la casella i conflictes en funció de f, i on cau el punt dins de la casella per al centre de la caixa, la base i el punt triat.](RESULTATS/figures/integracio_punt_suport_validacio.png)

El centre de la caixa cau gairebé sempre en una frontera o a la casella del darrere (447 conflictes) i la base està esbiaixada cap a davant; a f = 0,30 el biaix vertical és pràcticament nul. Amb les caixes del detector les xifres són pràcticament idèntiques (0,1425 caselles i 11 conflictes).

**Filtratge espacial.** Hem comparat el mateix detector, amb les mateixes deteccions, sense filtre i amb filtre, amb diversos marges i dues polítiques per als taulers marcats com a fallada (taula 11).

*Taula 11. Filtratge espacial a validació (llindar 0,37).*

| Configuració | TP | FP | FN | F1 | Peces en joc perdudes |
|---|---|---|---|---|---|
| Sense filtre | 6.171 | 3 | 2 | 0,9996 | — |
| Marge 0 · filtrar-ho tot | 6.150 | 3 | 23 | 0,9979 | G076_IMG077 (10), V14 (9), 2 més |
| Marge 0,5 · no filtrar els taulers fallats | 6.163 | 3 | 10 | 0,9989 | V14 (8) |
| Marge 0,75 · filtrar-ho tot | 6.161 | 3 | 12 | 0,9988 | G076_IMG077 (10) |
| Marge 0,75 · no filtrar els taulers fallats | 6.171 | 3 | 2 | 0,9996 | cap |
| Marge 1 · no filtrar els taulers fallats | 6.171 | 3 | 2 | 0,9996 | cap |

Amb aquest llindar el filtre no treu cap FP a validació: només pot fer perdre peces en joc, de G076_IMG077 (l'única imatge amb el tauler marcat com a fallada) i de V14 (quadrilàter desplaçat). La regla és la F1 més alta; en cas d'empat, una configuració que filtri (l'enunciat ho demana i a llindars baixos el filtre millora la F1) i, entre aquestes, el marge més petit. El desempat el vam fixar després de veure l'empat, però abans de mirar test. Triem un marge de 0,75 caselles i no filtrar els taulers fallats. Amb llindars baixos el filtre sí que ajuda: amb un llindar de 0,001, la F1 passa de 0,9724 a 0,9871 (figura 10).

![Validació: precisió i F1 del mateix detector sense filtre i amb filtre en funció del llindar de confiança. Coincideixen a partir de ~0,3; per sota, el filtre elimina deteccions de fora del tauler.](RESULTATS/figures/integracio_filtre_validacio.png){amplada=13}

**La CNN sobre les deteccions.** Comparem la CNN sobre les caixes del detector amb les caixes anotades de les mateixes peces, de manera que només canvia la caixa. A validació, amb les caixes anotades reproduïm exactament l'etapa 2 (accuracy 0,9912, macro-F1 0,9863), i amb les del detector obtenim 0,9901 i 0,9849: la caixa del detector costa 7 errors de 6.171. Amb IoU < 0,8 (9 peces) l'accuracy baixa a 0,56, normalment perquè la caixa talla la peça o hi afegeix la veïna.

**Llindar de dubte i sistema a validació.** Hem triat el llindar de dubte amb la F1 més alta a validació tractant la marca com un detector d'errors: p < 0,8, que marca 101 de les 6.171 caselles (1,6 %) i conté el 68,9 % dels errors. Amb el criteri IoU ≥ 0,5 i classe correcta, el sistema fa a validació P 0,9896, R 0,9898 i F1 0,9897; de 63 FN, 61 són de classificació i 2 de detecció.

## 5.9 Sistema complet: avaluació final a test

Amb els paràmetres fixats (f = 0,30, marge de 0,75 caselles, taulers fallats sense filtrar, llindar de dubte 0,8) hem avaluat test una sola vegada (taula 12).

*Taula 12. Test: filtratge, CNN sobre les deteccions i sistema complet.*

| Test | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Detector sense filtre | 7.236 | 5 | 1 | 0,9993 | 0,9999 | 0,9996 |
| Detector amb filtre | 7.222 | 4 | 15 | 0,9994 | 0,9979 | 0,9987 |
| Sistema complet (classe inclosa) | 7.107 | 119 | 130 | 0,9835 | 0,9820 | 0,9828 |

A test, el filtre treu 15 deteccions: 1 FP (la peça capturada de G091_IMG036) i 14 peces en joc de 4 imatges amb el quadrilàter desplaçat i no marcat com a fallada (6 d'elles de T20). Per tant, a test el filtre empitjora la F1 del detector, de 0,9996 a 0,9987. És el risc que havíem anticipat a l'etapa 4; les decisions de validació l'han reduït (amb el punt i el marge provisionals quedaven fora 39 peces en joc), però no l'han eliminat.

La CNN sobre les deteccions conservades fa accuracy 0,9841 i macro-F1 0,9733, davant de 0,9842 i 0,9750 amb les caixes anotades de les mateixes 7.222 peces: 1 error més. El sistema complet fa F1 0,9828 a test, davant 0,9897 a validació, i la diferència ve gairebé tota de la CNN (115 errors de classe a test davant 61 a validació).

## 5.10 Resum de les comparacions obligatòries

La taula 13 recull les comparacions que demana l'enunciat. Totes les xifres de test s'han obtingut un sol cop, amb la configuració ja fixada amb validació.

*Taula 13. Comparacions obligatòries.*

| Component | Què hem comparat | Xifra principal (test) | Validació |
|---|---|---|---|
| Classificació | Configuració inicial (taxa constant) davant la modificació adoptada (taxa en cosinus); a més, augmentació, pèrdua ponderada i 96 px | Accuracy 0,9842, macro-F1 0,9751, 114 errors de 7.237 (97,4 % de tipus) | Cosinus davant taxa constant: +0,0287 i +0,0203 (llavors 42 i 43) |
| Localització | Configuració inicial (Hough + regularitat 1D) davant la variant (semblança amb un damer) | Variant: 18 correctes, 1 parcial, 1 incorrecte de 20 | Inicial 4 / 7 / 9; variant 19 / 0 / 1 |
| Detector genèric | P, R i F1 amb IoU ≥ 0,5; llindar i NMS triats amb validació | P 0,9993, R 0,9999, F1 0,9996 (5 FP, 1 FN) | P 0,9995, R 0,9997, F1 0,9996 |
| Filtratge espacial | Mateix detector sense filtre i amb filtre | F1 0,9996 → 0,9987: elimina 1 FP i perd 14 peces en joc | Sense canvis (F1 0,9996) |
| Classificador sobre deteccions | CNN sobre les deteccions davant les caixes anotades de les mateixes peces | Accuracy 0,9841, macro-F1 0,9733 (anotades: 0,9842 i 0,9750) | Accuracy 0,9901, macro-F1 0,9849 |
| Sistema complet | P, R i F1 amb IoU ≥ 0,5 i tipus + color correctes | P 0,9835, R 0,9820, F1 0,9828 | P 0,9896, R 0,9898, F1 0,9897 |
| Reconstrucció 8 × 8 | Exemples visuals i comparació amb la matriu construïda amb les anotacions | Matriu idèntica a la de referència en el 73,7 % de les imatges; 11 de 20 reconstruccions de la mostra probablement del tot correctes | 88,1 %; 17 de 20 |

La reconstrucció 8 × 8 no té una exactitud numèrica, perquè el dataset no anota les caselles: les xifres de l'última fila són estimacions (secció 6.4).

# 6. Anàlisi d'errors

## 6.1 Classificador

A test, el 97,4 % dels 114 errors són de tipus; només 3 retalls tenen el color equivocat. La confusió més freqüent és dama negra → rei negre (17 casos, el 7 % de les dames negres). Als retalls mal classificats hi veiem tres causes: peces negres amb poc contrast, on els detalls del capdamunt (la corona de la dama, la creu del rei) són pocs píxels foscos a 64 px; vistes zenitals, sobretot a la sessió G087, on un cavall negre vist des de dalt es classifica com a peó; i altres peces dins el retall. Cap de les modificacions provades no ataca directament aquestes causes, cosa que explica que no milloressin la base. La confiança separa bé encerts i errors: el 72,8 % dels errors tenen una probabilitat inferior a 0,7, davant de només l'1,2 % dels encerts.

## 6.2 Localització del tauler

Les fallades de la variant tenen tres causes. La principal són els taulers plens: les tres fallades de les mostres (V14, T19 i T20) són imatges amb 32 peces. Les peces tapen les vores i formen alineacions que Hough pren per línies, i la verificació només pot triar entre els candidats que rep. A més, les files cobertes de peces no alternen fosc i clar, de manera que un quadrilàter que deixa fora una fila de peces s'assembla gairebé igual al damer que el correcte. La segona causa és un tauler de paper doblegat, que una homografia no pot rectificar perquè només és exacta per a un pla. La tercera són fallades grosses (G076_IMG077), les úniques que la confiança detecta: els taulers plens correctes tenen 0,40–0,46 i els desplaçats no la fan baixar més (V14 0,472, T19 0,496, T20 0,592).

## 6.3 Detector

Els errors que queden al detector són d'oclusió (figura 8). Les caixes mal localitzades i el duplicat de test són en files de peces que se solapen vistes des d'un angle baix, i l'omissió és un peó gairebé tapat per una peça més alta del davant, detectat però amb confiança per sota del llindar. L'únic FP de fons és la peça capturada de G091_IMG036. Cap error no ve de la il·luminació, del fons ni de la mida. Quan el punt de suport d'una peça en joc cau fora del tauler, la causa és sempre el quadrilàter (39 peces de test en 6 imatges), no el detector.

## 6.4 Sistema complet i reconstrucció 8 × 8

La taula 14 classifica cada FN i cada FP segons l'etapa que l'ha produït: detecció, filtratge o classificació.

*Taula 14. Fonts d'error del sistema complet.*

| Font | Validació FN | Validació FP | Test FN | Test FP |
|---|---|---|---|---|
| Detecció | 2 | 3 | 1 | 4 |
| Filtratge | 0 | — | 14 | — |
| Classificació de tipus | 59 | 59 | 113 | 113 |
| Classificació de color | 2 | 2 | 2 | 2 |
| Total | 63 | 64 | 130 | 119 |

Els errors de casella no es poden comptar directament, perquè no hi ha caselles anotades. Per a cada imatge construïm una matriu de referència amb les caixes i classes anotades, el mateix tauler i les mateixes regles, i la comparem casella a casella amb la del sistema; això mesura el que hi afegeixen el detector, el filtre i la CNN, però no els errors del tauler, que totes dues comparteixen. A test, la matriu és idèntica a la de referència en 224 de 304 imatges (73,7 %) i el 99,35 % de les caselles coincideixen (88,1 % i 99,65 % a validació). Combinant-ho amb la valoració visual del tauler, estimem 11 de 20 reconstruccions de la mostra de test del tot correctes (17 de 20 a validació). La marca de dubte recull el 87,0 % dels errors de classe de test i només marca el 2,18 % dels encerts. Les figures 11 i 12 mostren exemples de test triats amb criteris fixats.

![Test. T04 (bo, 24 peces): correcte. T06 (ple): correcte excepte un peó, desplaçat per una caixa errònia del detector en resoldre un conflicte. G087_IMG011: 7 peces negres mal classificades (5 a la fila més propera a la càmera), 5 de les quals marcades com a dubtoses. Panells: foto amb el quadrilàter i les deteccions, vista rectificada i diagrama 8 × 8.](RESULTATS/figures/integracio_exemples_test.png){amplada=10}

A T04 totes les etapes funcionen. A G087_IMG011 el tauler, les caixes i les caselles són correctes, però falla la classificació de les peces negres de la fila més propera a la càmera, vistes molt des de dalt. A T06, una caixa mal ajustada del detector cau a la casella d'un peó real i l'assignació mou el peó a la casella veïna: un error de detecció que la regla dels conflictes converteix en un error de casella.

![Test. T19: quadrilàter desplaçat una fila; la fila 0 queda buida i les blanques s'apilen a les files 6–7. T20: desplaçat dues files; el filtre elimina la fila del fons de les negres (6 peces en joc, en vermell). G099_IMG041: tauler marcat com a fallada, amb avís.](RESULTATS/figures/integracio_exemples_test_tauler.png){amplada=10}

A T19 i T20 tota la matriu es desplaça, i a T20 el filtre a més elimina 6 peces en joc; la matriu de T19 només difereix de la de referència en una casella, de manera que l'error només es veu mirant la imatge. Els avisos ho assenyalen, però no ho corregeixen.

## 6.5 Propagació d'errors entre etapes

La taula 15 segueix les peces anotades a través de la cadena.

*Taula 15. Peces que queden després de cada pas.*

| Pas | Validació: peces que queden | Perdudes | Test: peces que queden | Perdudes |
|---|---|---|---|---|
| Peces anotades (en joc) | 6.173 | — | 7.237 | — |
| 1 · Detecció (IoU ≥ 0,5, llindar 0,37) | 6.171 | 2 | 7.236 | 1 |
| 2 · Filtratge espacial | 6.171 | 0 | 7.222 | 14 |
| 3 · Classificació (tipus + color correctes) | 6.110 | 61 | 7.107 | 115 |
| Recall del sistema | 0,9898 | | 0,9820 | |

A més d'aquestes pèrdues, a test el sistema afegeix 4 caixes errònies del detector i 115 peces amb la classe equivocada (119 FP en total). El quart pas, la casella, no es pot comptar, però sabem com hi arriben els errors anteriors:

- Detecció → casella: una caixa errònia ocupa una casella i, si és la d'una peça real, la regla de conflictes pot moure la peça real (T06).
- Tauler → filtratge i casella: un quadrilàter desplaçat no canvia ni la detecció ni la classe, però el filtre pot treure peces en joc (6 a T20) i totes les peces es col·loquen desplaçades (V14, T19, T20). No afecta P, R ni F1 si el filtre no treu res, però la matriu sencera està malament.
- Classificació → casella: una classe equivocada només afecta la seva casella, i és l'error que les marques de dubte detecten millor (87,0 % dels errors de classe de test).
- Punt de suport → casella: la caixa del detector gairebé mai canvia la casella (1 de 7.222 a test), de manera que la imprecisió de les caixes no es propaga.

Les oclusions i el punt de vista són la causa comuna a totes les etapes, i com que test té el doble d'imatges amb les 32 peces que validació, tots els components hi rendeixen una mica pitjor. En resum, la CNN produeix la majoria dels errors, però el tauler produeix els més greus, perquè un sol error de localització afecta totes les caselles de la imatge i les mètriques de detecció no el veuen.

# 7. Conclusions i limitacions

## 7.1 Què funciona

- El sistema complet funciona en la gran majoria de casos: a test fa P 0,9835, R 0,9820 i F1 0,9828, i estimem 11 de 20 reconstruccions 8 × 8 del tot correctes.
- La detecció està pràcticament resolta: un YOLO11s preentrenat i ajustat arriba a F1 0,9996 a test i ha après a ignorar les peces capturades (0 de 228 visibles detectades a les mostres).
- La CNN entrenada des de zero, amb 99.228 paràmetres i 64 px, fa macro-F1 0,9751 a test i rendeix gairebé igual sobre les caixes del detector (0,9733).
- La variant de localització corregeix l'error principal de la configuració inicial (de 4 correctes a 19 a validació, i 18 de 20 a test), i el punt de suport resol la perspectiva (els conflictes passen de 447 a 9).
- Les marques de dubte són útils: a test recullen el 87,0 % dels errors de classe marcant l'1,6 % de les caselles.

## 7.2 Què no funciona

- Els taulers plens: les tres fallades de localització de les mostres són taulers amb 32 peces, i quan el quadrilàter es desplaça tota la matriu es desplaça.
- El filtratge espacial amb aquest detector: com que el detector ja ignora les capturades, a test treu 1 FP però perd 14 peces en joc.
- Les peces negres: les quatre classes amb la F1 més baixa a test són negres, i els errors es concentren en vistes zenitals i en una sessió (G087).
- La confiança del tauler detecta les fallades grosses però no els desplaçaments en taulers plens, que és l'error que més pesa a la matriu.

## 7.3 Millores recolzades pels resultats

Cap d'aquestes millores no s'ha provat; totes surten de l'anàlisi d'errors:

1. Donar prioritat a la detecció més segura en els conflictes de casella (T06).
2. Fer servir els avisos de l'etapa 5 com a marca de tauler desplaçat i no filtrar aquests taulers.
3. Verificar el tauler només amb les caselles sense deteccions, que sí que han d'alternar.
4. Més dades de peces negres vistes des de dalt per al classificador.
5. No fer servir el filtre amb aquest detector, o només amb un llindar baix (no ho hem canviat perquè ho hem vist a test).

## 7.4 Limitacions

**Detectades després de mirar test i no corregides**, perquè corregir-les seria ajustar el sistema amb test:

- L'assignació de caselles no té en compte la confiança del detector: una caixa errònia pot fer que es mogui una peça real (T06 a test; G078_IMG001 i G078_IMG007 a validació, analitzats després d'avaluar test).
- El filtratge espacial empitjora la F1 a test (de 0,9996 a 0,9987), per 14 peces en joc de 4 taulers desplaçats que l'etapa 3 no havia marcat; a validació no canviava res.

**Decisions preses amb pocs casos:**

- La política de no filtrar els taulers marcats com a fallada es va decidir amb una sola imatge de validació (G076_IMG077), i el marge del filtre (0,75 caselles) és el mínim que no perd les peces de V14, l'únic tauler desplaçat de validació.
- El llindar de confiança del tauler (0,30) es va fixar amb 20 imatges de la mostra i 10 més de puntuació baixa, amb una sola fallada grossa.
- La localització s'ha valorat a ull amb 20 imatges de validació i 20 de test, i la variant es va dissenyar mirant la mateixa mostra de validació: 18 de 20 és una estimació amb molta incertesa.
- Les comparacions del classificador s'han fet amb 2 llavors i 15 èpoques fixes; el soroll entre llavors (≈ 0,003) limita les diferències que podem detectar.
- El detector s'ha entrenat una sola vegada: no hem comparat 640 i 1024 px, l'entrenament es va aturar a l'època 29 de 50 i el desempat entre NMS 0,5 i 0,6 és una decisió nostra.

**Del dataset i de l'avaluació:**

- Totes les imatges provenen del mateix entorn de captura: el test mesura la generalització a noves posicions i sessions, no a entorns nous. Les peces capturades no estan anotades, i la reconstrucció 8 × 8 només es pot valorar visualment.
- No identifiquem el costat de les blanques (no fem servir la notació a1–h8). La homografia suposa que el tauler és pla, i el punt de suport, que l'elevació de la càmera és semblant a totes les fotos.

# 8. Reproducibilitat i contribucions

## 8.1 Entorn, dades i llavors

*Taula 16. Entorn d'execució.*

| Element | Versió o valor |
|---|---|
| Sistema local | Windows 11, CPU Intel i5-9400, 16 GB de RAM, sense GPU NVIDIA |
| Python | 3.12.10, entorn virtual `.venv` |
| Biblioteques (local) | torch 2.14.1 (CPU), torchvision 0.29.1, numpy 2.5.4, pandas 3.1.0, opencv-python 5.0.0.93, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, pillow 13.0.0, ultralytics 8.4.239, python-docx 1.2.0 |
| Entrenament del detector | Google Colab, GPU Tesla T4, ultralytics 8.4.239, torch 2.14.1+cu130 |
| Llavor | 42 per a tot el que és aleatori; la llavor 43 només per mesurar el soroll de les comparacions del classificador |

La taula 16 resumeix l'entorn; les versions exactes són a `requirements.txt`. La llavor 42 fixa la inicialització dels pesos, l'ordre dels lots, les augmentacions i la selecció d'exemples, amb els algorismes deterministes de PyTorch activats. La partició és `RESULTATS/particions/manifest.csv`, i les configuracions finals de cada etapa estan desades en fitxers JSON a `RESULTATS/`.

## 8.2 Models i pesos

*Taula 17. Pesos dels models i empremtes SHA-256.*

| Model i fitxer | SHA-256 |
|---|---|
| Pesos inicials del detector: YOLO11s preentrenat a COCO (80 classes), *release* oficial d'Ultralytics v8.4.0, `yolo11s.pt` | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| Detector final: YOLO11s ajustat per nosaltres a Colab (millor època, la 19), `RESULTATS/deteccio/entrenament/best.pt` | `7609f8d385c11cb3d9db7c69a783f54cd6b416bb77b36408047a458d8aedaad5` |
| Classificador final: CNN entrenada des de zero (`base_64`, llavor 42), `RESULTATS/models/classificador_final/model.pt` | `a2758846bf406dad614475f090d63e655e14d48ff1496ad8720da9f083f49ec7` |

Els fitxers de pesos no es pugen al repositori per la seva mida; les empremtes de la taula 17 permeten comprovar que són els que han donat els resultats de l'informe.

## 8.3 Com es reprodueix cada etapa

Tot el treball experimental és en sis notebooks de Jupyter (`NOTEBOOKS/01_preparacio_dades.ipynb` a `05_integracio.ipynb`, més `04_deteccio_colab.ipynb` per a l'entrenament del detector), que criden el codi de `CODI/` i contenen les sortides de les quals surten totes les xifres d'aquest informe. Cada notebook s'executa de principi a fi amb `jupyter nbconvert --execute`; els que entrenen o calculen coses lentes llegeixen per defecte els resultats desats a `RESULTATS/`, i una variable al principi (`FORCAR_ENTRENAMENT`, `FORCAR_LOCALITZACIO`) permet tornar-los a calcular. Per al detector, `python -m CODI.deteccio.exportar_yolo` exporta train i val (sense test) en un zip que es puja a Colab, on s'entrena amb llavor 42 i es descarrega `best.pt`.

## 8.4 Contribucions

El projecte l'hem fet entre tots dos, i tots dos hem revisat i discutit totes les decisions, de manera que qualsevol de nosaltres pot explicar el sistema sencer. El repartiment principal de la feina és el de la taula 18.

*Taula 18. Repartiment de la feina.*

| Etapa | Alumne 1 | Alumne 2 |
|---|---|---|
| 1 · Preparació de dades | Lectura del COCO, mapatge d'etiquetes, exploració i particions per grups | Verificació de les dimensions i de les transformacions de coordenades, comprovacions de duplicats |
| 2 · Classificació | Experiments de la fase 2B (protocol estable, modificacions i regla de decisió) | Retalls, CNN base, entrenament i corbes (fase 2A), avaluació a test i anàlisi d'errors |
| 3 · Localització | Canny, Hough, configuració inicial i valoració visual de les mostres | Variant (semblança amb un damer), perfils i Fourier, color i localitzador |
| 4 · Detecció | Exportació YOLO i entrenament a Colab | Inferència local, mètriques pròpies, tria del llindar i de la NMS, peces capturades |
| 5 · Integració | Punt de suport, filtratge espacial i avaluació del sistema complet | Classificació de les deteccions, assignació a caselles, matriu 8 × 8 i `analitzar_tauler` |
| Informe i oral | Seccions 1–3, 6 i 7 | Seccions 4, 5 i 8, annexos i guia per a l'oral |

## 8.5 Citacions i recursos externs

- *New Dataset* (versió 2). Roboflow Universe, projecte `test-t6dds/new-dataset-lv9sg`. https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2. Llicència CC BY 4.0.
- G. Jocher i J. Qiu. *Ultralytics YOLO11* (versió 8.4.239), 2024. https://github.com/ultralytics/ultralytics. Llicència AGPL-3.0. N'hem fet servir el model YOLO11s preentrenat i la biblioteca per entrenar-lo i fer la inferència.
- T.-Y. Lin et al. «Microsoft COCO: Common Objects in Context». *ECCV*, 2014.
- A. Paszke et al. «PyTorch: An Imperative Style, High-Performance Deep Learning Library». *NeurIPS*, 2019. https://pytorch.org (llicència BSD-3-Clause).
- G. Bradski. «The OpenCV Library». *Dr. Dobb's Journal of Software Tools*, 2000. https://opencv.org (llicència Apache 2.0).
- Altres biblioteques: NumPy, pandas, scikit-learn, SciPy, Matplotlib, Pillow, python-docx i Jupyter.
- Mètodes: J. Canny, *IEEE TPAMI* 8(6), 1986; R. O. Duda i P. E. Hart, *Communications of the ACM* 15(1), 1972 (Hough); H. W. Kuhn, *Naval Research Logistics Quarterly* 2, 1955 (algorisme hongarès); D. P. Kingma i J. Ba, *ICLR*, 2015 (Adam); I. Loshchilov i F. Hutter, *ICLR*, 2017 (taxa en cosinus).

**Eina d'IA de suport.** Hem fet servir Claude (Anthropic), un assistent d'IA, a través de Claude Code, com a eina de suport durant tot el projecte: per escriure i revisar codi de `CODI/` i dels notebooks; per redactar esborranys de les explicacions dels notebooks i de l'informe; per proposar la valoració visual de la localització i el recompte de peces capturades, que després hem revisat i confirmat nosaltres; i per revisar la coherència de les xifres de l'informe amb les sortides dels notebooks. Les decisions de disseny, els criteris d'avaluació i la interpretació dels resultats els hem revisat i validat nosaltres, i tots els números de l'informe surten de sortides reals dels notebooks.
