"""Demostració de línia d'ordres: foto d'un tauler → matriu 8 × 8 per pantalla i figura.

Ús (des de l'arrel del projecte):
    python -m CODI.integracio.analitzar_tauler exemples/<foto>.jpg [--sortida figura.png]

Encadena les quatre etapes del sistema amb `SistemaEscacs` (CODI/integracio/integrar.py): localització del tauler,
detector YOLO11s, punt de suport i filtratge, classificació de les peces amb la CNN i assignació a caselles.
Només necessita els pesos que hi ha al repositori (RESULTATS/deteccio/entrenament/best.pt i
RESULTATS/models/classificador_final/) i els paràmetres fixats (RESULTATS/deteccio/detector_final.json i
RESULTATS/integracio/sistema_final.json); no fa servir el dataset.

Convenció de la matriu: files 0–7 de dalt a baix i columnes 0–7 d'esquerra a dreta segons la vista rectificada
(la cantonada del tauler amb x + y més petita a la foto queda a dalt a l'esquerra). «·» és una casella buida i «?»
marca una casella dubtosa (classe poc segura, punt a prop d'una frontera o peça moguda per un conflicte).
"""
import argparse
import sys
import time
from pathlib import Path


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m CODI.integracio.analitzar_tauler",
        description="Analitza la foto d'un tauler d'escacs i en reconstrueix la posició en una matriu 8 × 8.")
    parser.add_argument("foto", type=Path, help="ruta de la foto (JPEG o PNG)")
    parser.add_argument("--sortida", type=Path, default=None,
                        help="on es desa la figura (per defecte, <nom de la foto>_analisi.png al directori actual)")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # consoles de Windows sense UTF-8
    a = parser.parse_args(arguments)
    if not a.foto.is_file():
        parser.error(f"no existeix el fitxer {a.foto}")
    sortida = a.sortida or Path(f"{a.foto.stem}_analisi.png")

    import matplotlib
    matplotlib.use("Agg")   # sense finestres: només desem la figura
    from CODI.integracio.figures import figura_resultat
    from CODI.integracio.integrar import SistemaEscacs

    t0 = time.time()
    sistema = SistemaEscacs()
    print(f"Models carregats en {time.time() - t0:.1f} s")
    r = sistema.analitzar(a.foto)
    sortida.parent.mkdir(parents=True, exist_ok=True)
    figura_resultat(r, ruta=sortida, ruta_imatge=a.foto)

    conservades = r.peces[r.peces.conservada.astype(bool)]
    print(f"\n{a.foto.name}: {len(r.peces)} deteccions, {len(conservades)} peces sobre el tauler"
          f" · temps {sum(r.temps.values()):.1f} s (" + ", ".join(f"{k} {v:.2f} s" for k, v in r.temps.items()) + ")")
    print("\n" + r.text() + "\n")
    classes = sistema.classificador.configuracio["etiquetes"]["classes"]
    print("Llegenda: " + ", ".join(f"{c['abreviatura']} {c['nom_catala']}" for c in classes)
          + "; · buida; ? dubtosa")
    for avis in r.avisos:
        print("Avís:", avis)
    print(f"Figura desada a {sortida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
