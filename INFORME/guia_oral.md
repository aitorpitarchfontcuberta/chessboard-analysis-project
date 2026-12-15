---
titol: Guia per a la prova oral
subtitol: Anàlisi automàtica d'un tauler d'escacs
assignatura: PIV · UPC
autors: Aitor Pitarch i Miquel Navarro
format: compacte
---

<!--
Font de la guia de l'oral. Word: .venv\Scripts\python -m CODI.informe.generar_informe INFORME/guia_oral.md INFORME/guia_oral.docx
Totes les xifres surten de l'informe (secció 5.10 i seccions 5–7); si canvia un resultat, cal canviar-lo aquí també.
-->

## 1. El sistema en un minut

A partir d'una foto, el sistema fa cinc passos:

1. **Localitza la quadrícula** (etapa 3, processat clàssic). Redueix la foto a 640 px, busca vores amb Canny i línies amb Hough, i en fa dues famílies. Tria el quadrilàter que, rectificat, més s'assembla a un damer. Calcula la homografia H, que porta la foto original a una vista de 512 × 512 amb caselles de 64 px.
2. **Detecta totes les peces** (etapa 4) amb un YOLO11s d'una sola classe «peça», preentrenat a COCO i ajustat a Colab. Treballa a 1024 px i fa servir NMS 0,6 i un llindar de 0,37.
3. **Calcula el punt de suport de cada caixa**, a la seva base: (x + w/2, y + h − 0,30·w). El porta a la vista rectificada amb H i conserva la detecció si cau dins del tauler, amb un marge de 0,75 caselles.
4. **Classifica cada peça conservada** (etapa 2). Retalla la caixa de la **foto original**, amb el mateix procediment que a l'entrenament, i la passa per una CNN de 12 classes entrenada des de zero a 64 px.
5. **Construeix la matriu 8 × 8.** Assigna cada peça a la casella on cau el seu punt. Si dues peces coincideixen en una casella, ho resol amb l'algorisme hongarès. Marca com a dubtoses les caselles amb probabilitat < 0,8, a prop d'una frontera o amb una peça moguda.

Tot s'ha decidit amb validació, i test s'ha fet servir un sol cop per etapa.

## 2. Les 10 xifres que cal saber

| # | Què | Xifra |
|---|---|---|
| 1 | Dades | 2.077 imatges, 43.142 peces, 20 grups → 14 / 3 / 3 (train / val / test), separats per grup |
| 2 | Classificador a test (retalls anotats) | accuracy **0,9842**, macro-F1 **0,9751**; 97,4 % dels errors són de tipus |
| 3 | Modificació justificada de la CNN | taxa decreixent en cosinus: macro-F1 de validació +0,0287 i +0,0203 (llavors 42 i 43) |
| 4 | Localització (20 imatges) | validació: inicial 4 / 7 / 9, variant 19 / 0 / 1; test (variant): **18 / 1 / 1** |
| 5 | Detector a test | P **0,9993**, R **0,9999**, F1 **0,9996** (5 FP, 1 FN) |
| 6 | Peces capturades | 0 de 228 visibles detectades a les mostres; 1 FP de fora a tot val i test |
| 7 | Punt de suport (f = 0,30) | distància al centre de la casella: 0,450 → **0,143** caselles; conflictes: 447 → 9 |
| 8 | Filtratge a test (mateix detector) | F1 **0,9996 → 0,9987**: −1 FP, −14 peces en joc de 4 taulers desplaçats |
| 9 | CNN sobre deteccions a test | accuracy **0,9841**, macro-F1 **0,9733** (caixes anotades: 0,9842 i 0,9750) |
| 10 | Sistema complet a test | P **0,9835**, R **0,9820**, F1 **0,9828**; 115 de 130 FN són de classificació |

Una xifra més, de la reconstrucció 8 × 8 (sense exactitud numèrica): la matriu coincideix amb la de referència en el 73,7 % de les imatges de test, i estimem 11 de 20 reconstruccions de la mostra del tot correctes.

## 3. Decisions clau, en una línia

- **Partició per grups:** les fotos d'una sessió són gairebé iguals; repartir-les a l'atzar seria fuita de dades.
- **Retalls de l'original amb marges grisos:** a 640 px una peça faria ~26 px, i deformar-la canviaria la forma de cada tipus.
- **64 px i no 96:** 96 px no millora la validació (−0,0029 i −0,0044) i costa 2,4 vegades més per època.
- **Taxa en cosinus i 15 èpoques fixes:** la validació deixa d'oscil·lar (rang de 0,0337 a 0,0035) i no triem un pic.
- **Regla de decisió amb 2 llavors:** una modificació només s'adopta si millora amb totes dues i més que el soroll (0,0032).
- **Variant de localització:** el damer té fase. Un quadrilàter desplaçat una casella hi fa entrar el marc i s'hi assembla menys; Fourier no ho distingeix.
- **Detector a 1024 px:** la peça mediana passa de 26 a 42 px, i amb IoU ≥ 0,5 un error de 2 px pesa menys.
- **NMS 0,6 i no 0,3:** les peces reals se solapen (75 parelles amb IoU > 0,3); amb 0,3 es perden 53 peces.
- **Recomptes globals:** cada peça compta igual, tingui la imatge 6 peces o 32.
- **Punt de suport i no el centre:** per la perspectiva, el centre de la caixa cau a la casella del darrere.
- **Filtre amb marge de 0,75 i taulers fallats sense filtrar:** és el mínim que no perd peces a validació (V14 i G076_IMG077).
- **Confiança del detector i probabilitat del classificador separades:** responen preguntes diferents i diuen quina etapa dubta.
- **Hongarès, només cap a caselles veïnes:** cada peça va a una casella diferent amb el mínim desplaçament.
- **Llindar de dubte de 0,8:** és el de F1 màxima a validació; el 0,7 de l'etapa 2 venia de test.

## 4. Limitacions i com respondre

> **Regla general:** reconèixer la limitació, donar-ne la xifra i explicar per què no l'hem corregida, o què hauríem fet.

- **«El filtre empitjora el resultat a test.»** Sí: de 0,9996 a 0,9987, per 14 peces en joc de 4 taulers desplaçats. A validació no canviava res. No el vam treure perquè seria ajustar amb test. Lliçó: si el detector ja ignora les capturades, el filtre només afegeix risc.
- **«La regla de conflictes pot moure una peça real.»** Sí. L'hongarès no mira la confiança del detector, i una caixa errònia es pot quedar la casella (T06). Ho vam veure en analitzar els conflictes després d'avaluar test, i no ho hem canviat. Millora: donar prioritat a la detecció més segura.
- **«La política per als taulers fallats es basa en una imatge.»** Sí, a validació només n'hi ha una (G076_IMG077). Ho diem com a decisió feble.
- **«Com sabeu que la matriu és correcta?»** No ho podem mesurar: no hi ha caselles anotades. Ho valorem a ull i amb una matriu de referència construïda amb les anotacions, que no veu els errors del tauler (V14 hi coincideix i està desplaçada).
- **«Per què falla la localització?»** Per les oclusions en taulers plens: les tres fallades de les mostres són de 32 peces. La confiança no les marca (0,47–0,59), però els avisos de l'etapa 5 sí.
- **«La validació és optimista?»** Sí, sobretot a la localització: la variant es va dissenyar mirant la mateixa mostra. Per això el número que donem és el de test.
- **«Les xifres del detector són massa bones.»** Les hem comprovat de tres maneres: caixes sobre la foto, reproducció de l'avaluador d'Ultralytics i test fora de Colab. El problema és fàcil: una classe, peces grans i un fons simple.
- **«On s'equivoca més el sistema?»** La CNN, en peces negres vistes des de dalt (dama ↔ rei, cavall/alfil/torre → peó). Les modificacions provades no ataquen aquesta causa.

## 5. Què ensenyar a l'oral

1. **L'esquema del sistema** (informe, secció 1) per explicar les etapes, i la taula de comparacions (secció 5.10).
2. **Una demostració en directe:** `from CODI.integracio.integrar import analitzar_tauler` i `analitzar_tauler(ruta)` sobre una foto de test (≈ 1,2 s per foto, uns 8 s la primera vegada). Bons exemples: T04 (bo), T06 (ple, amb un conflicte), T19 (tauler desplaçat, amb avisos).
3. **Els notebooks en HTML** (`INFORME/0*.html`), si pregunten per un experiment concret. Seccions clau:
   - classificador, 02 §5–6;
   - localització, 03 §6–7;
   - detector, 04 §4–7;
   - integració, 05 §2, §4 i §7.
4. **Les figures d'errors:** `cnn_final_test_errors.png`, `integracio_exemples_test.png` i `integracio_exemples_test_tauler.png`.
